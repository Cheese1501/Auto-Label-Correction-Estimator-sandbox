"""64 per-image statistics (PROJECT_PLAN §6, §10: stats B x 64; P1-T5).

Online-safe: computed only from the YOLO boxes (both heads) and the image pixels. Never
from GT, BDD attributes or the VLM, because the Student and the A0 baseline see these
at inference time.

  * 44 box statistics: pre-label (o2o, conf >= tau_pre, mappable) confidence, class
    uncertainty, size, crowding, position, per-class counts, and o2o-vs-o2m disagreement
    (an o2m box with no matching pre-label is a candidate FN).
  * 20 pixel statistics on a 320x180 downscale: brightness, colour, sharpness, edges, noise.

Bump IMAGE_STATISTICS_VERSION whenever a definition changes.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from PIL import Image

from alce.data.bdd_labels import BDD_IMAGE_SIZE
from alce.data.class_mapping import BDD_CLASSES

IMAGE_STATISTICS_VERSION = "v1"
PIXEL_STATISTICS_SIZE = (320, 180)  # (width, height), 1/4 of the BDD image
SMALL_SHORT_SIDE_PIXELS = 32  # on the original 1280x720 image
TINY_SHORT_SIDE_PIXELS = 16
LOW_CONFIDENCE_UPPER_BOUND = 0.4  # pre-labels with tau_pre <= conf < 0.4
NEAR_THRESHOLD_LOWER_BOUND = 0.15  # o2o boxes just below tau_pre
CROWDING_IOU_THRESHOLD = 0.3
COVERAGE_GRID_SIZE = (32, 18)  # (columns, rows)

# rider has no COCO class, so it can never be a pre-label class
PRELABEL_CLASSES = tuple(class_name for class_name in BDD_CLASSES if class_name != "rider")

BOX_FEATURE_NAMES = (
    "prelabel_count",
    "prelabel_confidence_mean",
    "prelabel_confidence_minimum",
    "prelabel_confidence_standard_deviation",
    "prelabel_low_confidence_count",
    "o2o_below_threshold_count",
    "o2o_near_threshold_count",
    "o2o_below_threshold_confidence_sum",
    "unmappable_confident_count",
    "prelabel_top2_margin_mean",
    "prelabel_top2_margin_minimum",
    "prelabel_class_entropy_mean",
    "prelabel_class_entropy_maximum",
    "prelabel_area_mean",
    "prelabel_area_maximum",
    "prelabel_short_side_pixels_median",
    "prelabel_small_fraction",
    "prelabel_tiny_count",
    *(f"prelabel_count_{class_name.replace(' ', '_')}" for class_name in PRELABEL_CLASSES),
    "prelabel_pair_iou_maximum",
    "prelabel_overlapping_pair_count",
    "prelabel_crowded_fraction",
    "prelabel_center_y_mean",
    "prelabel_center_x_standard_deviation",
    "prelabel_center_y_standard_deviation",
    "prelabel_coverage_fraction",
    "o2m_confident_count",
    "o2m_count",
    "o2m_confidence_sum",
    "o2m_unmatched_confident_count",
    "o2m_unmatched_low_confidence_count",
    "o2m_unmatched_confidence_sum",
    "prelabel_without_o2m_support_count",
    "prelabel_o2m_class_disagreement_count",
    "prelabel_o2m_iou_mean",
    "o2m_unmatched_pedestrian_count",
)
PIXEL_FEATURE_NAMES = (
    "brightness_mean",
    "brightness_standard_deviation",
    "brightness_percentile_5",
    "brightness_percentile_50",
    "brightness_percentile_95",
    "dark_pixel_fraction",
    "bright_pixel_fraction",
    "brightness_entropy",
    "red_mean",
    "green_mean",
    "blue_mean",
    "saturation_mean",
    "colorfulness",
    "sharpness_laplacian_variance",
    "edge_density",
    "gradient_magnitude_mean",
    "top_third_brightness_mean",
    "bottom_third_brightness_mean",
    "middle_band_edge_density",
    "noise_level",
)
IMAGE_STATISTICS_FEATURE_NAMES = BOX_FEATURE_NAMES + PIXEL_FEATURE_NAMES
assert len(BOX_FEATURE_NAMES) == 44 and len(PIXEL_FEATURE_NAMES) == 20

IMAGE_STATISTICS_SCHEMA = pa.schema(
    [pa.field("image_id", pa.string(), nullable=False)]
    + [pa.field(name, pa.float32(), nullable=False) for name in IMAGE_STATISTICS_FEATURE_NAMES],
    metadata={"table": "image_statistics"},
)


# --- boxes ---------------------------------------------------------------------------------------


def pairwise_iou(first_boxes: np.ndarray, second_boxes: np.ndarray) -> np.ndarray:
    """IoU matrix between (N, 4) and (M, 4) boxes given as normalised (cx, cy, w, h)."""

    def to_corners(boxes: np.ndarray) -> np.ndarray:
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        half_sizes = boxes[:, 2:] / 2
        return np.concatenate([boxes[:, :2] - half_sizes, boxes[:, :2] + half_sizes], axis=1)

    first, second = to_corners(first_boxes), to_corners(second_boxes)
    top_left = np.maximum(first[:, None, :2], second[None, :, :2])
    bottom_right = np.minimum(first[:, None, 2:], second[None, :, 2:])
    intersection = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    first_area = (first[:, 2:] - first[:, :2]).prod(axis=1)
    second_area = (second[:, 2:] - second[:, :2]).prod(axis=1)
    union = first_area[:, None] + second_area[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def _safe(statistic, values: np.ndarray) -> float:
    return float(statistic(values)) if len(values) else 0.0


def _coverage_fraction(boxes: np.ndarray) -> float:
    columns, rows = COVERAGE_GRID_SIZE
    occupied = np.zeros((rows, columns), dtype=bool)
    for center_x, center_y, width, height in boxes:
        column_start = int(np.floor(np.clip(center_x - width / 2, 0, 1) * columns))
        column_end = int(np.ceil(np.clip(center_x + width / 2, 0, 1) * columns))
        row_start = int(np.floor(np.clip(center_y - height / 2, 0, 1) * rows))
        row_end = int(np.ceil(np.clip(center_y + height / 2, 0, 1) * rows))
        occupied[row_start:row_end, column_start:column_end] = True
    return float(occupied.mean())


def compute_box_statistics(
    image_boxes: pd.DataFrame, tau_pre: float, iou_match_threshold: float
) -> np.ndarray:
    """44 statistics from one image's yolo_preds rows (any order; may be empty)."""
    image_width, image_height = BDD_IMAGE_SIZE
    o2o = image_boxes[image_boxes["head"] == "o2o"]
    o2m = image_boxes[(image_boxes["head"] == "o2m") & image_boxes["bdd_cls"].notna()]
    prelabels = o2o[o2o["is_prelabel"]]
    mappable_o2o = o2o[o2o["bdd_cls"].notna()]
    below_threshold = mappable_o2o[mappable_o2o["conf"] < tau_pre]

    confidence = prelabels["conf"].to_numpy(np.float64)
    boxes = prelabels[["cx", "cy", "w", "h"]].to_numpy(np.float64)
    short_side_pixels = np.minimum(boxes[:, 2] * image_width, boxes[:, 3] * image_height)
    areas = boxes[:, 2] * boxes[:, 3]
    class_counts = prelabels["bdd_cls"].value_counts()

    pair_iou = pairwise_iou(boxes, boxes)
    np.fill_diagonal(pair_iou, 0.0)
    upper_pairs = pair_iou[np.triu_indices(len(boxes), k=1)]

    o2m_boxes = o2m[["cx", "cy", "w", "h"]].to_numpy(np.float64)
    o2m_confidence = o2m["conf"].to_numpy(np.float64)
    o2m_classes = o2m["bdd_cls"].to_numpy()
    prelabel_to_o2m_iou = pairwise_iou(boxes, o2m_boxes)
    o2m_best_prelabel_iou = (
        prelabel_to_o2m_iou.max(axis=0) if len(boxes) else np.zeros(len(o2m_boxes))
    )
    o2m_unmatched = o2m_best_prelabel_iou < iou_match_threshold
    o2m_confident = o2m_confidence >= tau_pre

    confident_support = prelabel_to_o2m_iou[:, o2m_confident]
    without_support = (
        int((confident_support.max(axis=1) < iou_match_threshold).sum())
        if confident_support.shape[1]
        else len(boxes)
    )
    if len(o2m_boxes) and len(boxes):
        best_o2m = prelabel_to_o2m_iou.argmax(axis=1)
        best_o2m_iou = prelabel_to_o2m_iou.max(axis=1)
        matched = best_o2m_iou >= iou_match_threshold
        class_disagreement = int(
            (matched & (o2m_classes[best_o2m] != prelabels["bdd_cls"].to_numpy())).sum()
        )
        best_o2m_iou_mean = float(best_o2m_iou.mean())
    else:
        class_disagreement, best_o2m_iou_mean = 0, 0.0

    values = [
        len(prelabels),
        _safe(np.mean, confidence),
        _safe(np.min, confidence),
        _safe(np.std, confidence),
        int((confidence < LOW_CONFIDENCE_UPPER_BOUND).sum()),
        len(below_threshold),
        int((below_threshold["conf"] >= NEAR_THRESHOLD_LOWER_BOUND).sum()),
        float(below_threshold["conf"].sum()),
        int(((o2o["conf"] >= tau_pre) & o2o["bdd_cls"].isna()).sum()),
        _safe(np.mean, prelabels["top2_margin"].to_numpy(np.float64)),
        _safe(np.min, prelabels["top2_margin"].to_numpy(np.float64)),
        _safe(np.mean, prelabels["cls_entropy"].to_numpy(np.float64)),
        _safe(np.max, prelabels["cls_entropy"].to_numpy(np.float64)),
        _safe(np.mean, areas),
        _safe(np.max, areas),
        _safe(np.median, short_side_pixels),
        _safe(np.mean, (short_side_pixels < SMALL_SHORT_SIDE_PIXELS).astype(float)),
        int((short_side_pixels < TINY_SHORT_SIDE_PIXELS).sum()),
        *(int(class_counts.get(class_name, 0)) for class_name in PRELABEL_CLASSES),
        _safe(np.max, upper_pairs),
        int((upper_pairs >= iou_match_threshold).sum()),
        _safe(np.mean, (pair_iou >= CROWDING_IOU_THRESHOLD).any(axis=1).astype(float)),
        _safe(np.mean, boxes[:, 1]),
        _safe(np.std, boxes[:, 0]),
        _safe(np.std, boxes[:, 1]),
        _coverage_fraction(boxes),
        int(o2m_confident.sum()),
        len(o2m_boxes),
        float(o2m_confidence.sum()),
        int((o2m_unmatched & o2m_confident).sum()),
        int((o2m_unmatched & ~o2m_confident).sum()),
        float(o2m_confidence[o2m_unmatched].sum()),
        without_support,
        class_disagreement,
        best_o2m_iou_mean,
        int((o2m_unmatched & (o2m_classes == "pedestrian")).sum()),
    ]
    return np.asarray(values, dtype=np.float64)


# --- pixels --------------------------------------------------------------------------------------


def load_image_for_statistics(path: Path) -> np.ndarray:
    """RGB float array in [0, 1] of shape (180, 320, 3); JPEG decoded at reduced scale."""
    with Image.open(path) as image:
        image.draft("RGB", PIXEL_STATISTICS_SIZE)
        image = image.convert("RGB").resize(PIXEL_STATISTICS_SIZE, Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32) / 255.0


def _box_blur_3x3(gray: np.ndarray) -> np.ndarray:
    padded = np.pad(gray, 1, mode="edge")
    height, width = gray.shape
    return (
        sum(
            padded[row : row + height, column : column + width]
            for row in range(3)
            for column in range(3)
        )
        / 9.0
    )


def compute_pixel_statistics(rgb: np.ndarray) -> np.ndarray:
    """20 statistics from an RGB float image in [0, 1] (H, W, 3)."""
    rgb = np.asarray(rgb, dtype=np.float64)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gray = 0.299 * red + 0.587 * green + 0.114 * blue
    height = gray.shape[0]

    histogram = np.histogram(gray, bins=64, range=(0, 1))[0] / gray.size
    nonzero = histogram[histogram > 0]
    brightness_entropy = float(-(nonzero * np.log(nonzero)).sum())

    maximum_channel, minimum_channel = rgb.max(axis=2), rgb.min(axis=2)
    saturation = np.divide(
        maximum_channel - minimum_channel,
        maximum_channel,
        out=np.zeros_like(maximum_channel),
        where=maximum_channel > 0,
    )
    red_green, yellow_blue = red - green, 0.5 * (red + green) - blue
    colorfulness = float(
        np.hypot(red_green.std(), yellow_blue.std())
        + 0.3 * np.hypot(red_green.mean(), yellow_blue.mean())
    )

    padded = np.pad(gray, 1, mode="edge")
    laplacian = (
        padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:] - 4 * gray
    )
    gradient_y, gradient_x = np.gradient(gray)
    gradient_magnitude = np.hypot(gradient_x, gradient_y)
    edges = gradient_magnitude > 0.05

    values = [
        gray.mean(),
        gray.std(),
        *np.percentile(gray, [5, 50, 95]),
        (gray < 0.1).mean(),
        (gray > 0.9).mean(),
        brightness_entropy,
        red.mean(),
        green.mean(),
        blue.mean(),
        saturation.mean(),
        colorfulness,
        laplacian.var(),
        edges.mean(),
        gradient_magnitude.mean(),
        gray[: height // 3].mean(),
        gray[2 * height // 3 :].mean(),
        edges[height // 3 : 2 * height // 3].mean(),
        np.abs(gray - _box_blur_3x3(gray)).mean(),
    ]
    return np.asarray(values, dtype=np.float64)


# --- table ---------------------------------------------------------------------------------------


def build_image_statistics_table(
    image_ids: Sequence[str],
    yolo_predictions: pa.Table,
    images_directory: Path,
    tau_pre: float,
    iou_match_threshold: float,
    worker_count: int = 8,
    show_progress: bool = False,
) -> pa.Table:
    """One row per image id (images without boxes get zero box statistics)."""
    predictions = yolo_predictions.to_pandas()
    empty_boxes = predictions.iloc[0:0]
    boxes_by_image = dict(tuple(predictions.groupby("image_id", sort=False)))
    image_ids = list(image_ids)

    def statistics_for(image_id: str) -> np.ndarray:
        box_statistics = compute_box_statistics(
            boxes_by_image.get(image_id, empty_boxes), tau_pre, iou_match_threshold
        )
        rgb = load_image_for_statistics(Path(images_directory) / f"{image_id}.jpg")
        return np.concatenate([box_statistics, compute_pixel_statistics(rgb)])

    rows = []
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        for index, row in enumerate(executor.map(statistics_for, image_ids), start=1):
            rows.append(row)
            if show_progress and (index % 1000 == 0 or index == len(image_ids)):
                print(f"image statistics: {index}/{len(image_ids)}", flush=True)
    matrix = np.stack(rows) if rows else np.zeros((0, len(IMAGE_STATISTICS_FEATURE_NAMES)))

    if not np.isfinite(matrix).all():
        raise ValueError("non-finite image statistics")
    columns = {"image_id": pa.array(image_ids, pa.string())}
    for index, name in enumerate(IMAGE_STATISTICS_FEATURE_NAMES):
        columns[name] = pa.array(matrix[:, index].astype(np.float32))
    return pa.table(columns, schema=IMAGE_STATISTICS_SCHEMA)
