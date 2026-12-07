"""Handcrafted image-level features (PROJECT_PLAN §6.3, MVP rows).

Inference-safe: computed only from the detector output and the image pixels, never from GT
or targets. Column names are "<group>__<name>"; groups:

  yolo_confidence   pre-label confidence statistics, boxes just below the threshold
  box_geometry      counts, class histogram, sizes, overlaps, edge-touching, layout
  image_statistics  brightness, blur, contrast, dark ratio, colour, edges, noise (320x180)
  metadata          weather / scene / time of day one-hot (ablation only, off by default)

With no pre-label box the confidence statistics are NaN (LightGBM's missing value) and the
flag `yolo_confidence__prelabel_empty` is 1: confidence is never faked as 1.
No class entropy / top-2 margin: the public detector API returns top-1 confidence only.
Bump HANDCRAFTED_FEATURE_VERSION whenever a definition changes.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from alce.data.schema import BDD_CLASSES
from alce.matching.iou import pairwise_iou

HANDCRAFTED_FEATURE_VERSION = "hand-v1"
GROUP_SEPARATOR = "__"
PIXEL_STATISTICS_SIZE = (320, 180)  # (width, height)
SMALL_SHORT_SIDE_PIXELS = 32
TINY_SHORT_SIDE_PIXELS = 16
NEAR_THRESHOLD_WIDTH = 0.1  # boxes with threshold - 0.1 <= confidence < threshold
LOW_CONFIDENCE_WIDTH = 0.15  # pre-labels with threshold <= confidence < threshold + 0.15
OVERLAP_IOU = 0.5
CROWDING_IOU = 0.3
EDGE_MARGIN_PIXELS = 2.0
COVERAGE_GRID_SIZE = (32, 18)  # (columns, rows)
METADATA_VALUES = {
    "weather": ("clear", "overcast", "partly cloudy", "rainy", "snowy", "foggy", "undefined"),
    "scene": (
        "city street",
        "highway",
        "residential",
        "parking lot",
        "tunnel",
        "gas stations",
        "undefined",
    ),
    "time_of_day": ("daytime", "night", "dawn/dusk", "undefined"),
}


def _class_slug(class_name: str) -> str:
    return class_name.replace(" ", "_")


YOLO_CONFIDENCE_NAMES = (
    "prelabel_empty",
    "confidence_mean",
    "confidence_minimum",
    "confidence_maximum",
    "confidence_standard_deviation",
    "confidence_quantile_10",
    "confidence_quantile_25",
    "confidence_quantile_50",
    "confidence_quantile_75",
    "low_confidence_prelabel_count",
    "near_threshold_count",
    "below_threshold_count",
    "below_threshold_confidence_sum",
    "near_threshold_uncovered_count",  # near-threshold box not overlapping any pre-label
)
BOX_GEOMETRY_NAMES = (
    "prelabel_count",
    *(f"class_count_{_class_slug(name)}" for name in BDD_CLASSES),
    "area_fraction_mean",
    "area_fraction_maximum",
    "area_fraction_minimum",
    "short_side_pixels_median",
    "small_fraction",
    "tiny_count",
    "aspect_ratio_mean",
    "pair_iou_maximum",
    "overlapping_pair_count",
    "same_class_overlapping_pair_count",
    "crowded_fraction",
    "edge_touch_count",
    "edge_touch_fraction",
    "center_y_mean",
    "center_x_standard_deviation",
    "center_y_standard_deviation",
    "coverage_fraction",
)
IMAGE_STATISTICS_NAMES = (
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


def column_names(group: str, names: Sequence[str]) -> list[str]:
    return [f"{group}{GROUP_SEPARATOR}{name}" for name in names]


def metadata_column_names() -> list[str]:
    return [
        f"metadata{GROUP_SEPARATOR}{attribute}_{value.replace(' ', '_').replace('/', '_')}"
        for attribute, values in METADATA_VALUES.items()
        for value in values
    ]


# --- boxes ---------------------------------------------------------------------------------------


def _statistic(function, values: np.ndarray) -> float:
    return float(function(values)) if len(values) else float("nan")


def _coverage_fraction(boxes: np.ndarray, width: int, height: int) -> float:
    columns, rows = COVERAGE_GRID_SIZE
    occupied = np.zeros((rows, columns), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        column_start = int(np.floor(np.clip(x1 / width, 0, 1) * columns))
        column_end = int(np.ceil(np.clip(x2 / width, 0, 1) * columns))
        row_start = int(np.floor(np.clip(y1 / height, 0, 1) * rows))
        row_end = int(np.ceil(np.clip(y2 / height, 0, 1) * rows))
        occupied[row_start:row_end, column_start:column_end] = True
    return float(occupied.mean())


def compute_box_features(
    image_predictions: pd.DataFrame, width: int, height: int, prelabel_threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """(yolo_confidence values, box_geometry values) for one image's stored boxes."""
    prelabels = image_predictions[image_predictions["confidence"] >= prelabel_threshold]
    below = image_predictions[image_predictions["confidence"] < prelabel_threshold]
    near = below[below["confidence"] >= prelabel_threshold - NEAR_THRESHOLD_WIDTH]
    confidence = prelabels["confidence"].to_numpy(np.float64)
    boxes = prelabels[["x1", "y1", "x2", "y2"]].to_numpy(np.float64)
    classes = prelabels["class_id"].to_numpy(int)

    near_boxes = near[["x1", "y1", "x2", "y2"]].to_numpy(np.float64)
    near_to_prelabel = pairwise_iou(near_boxes, boxes)
    near_uncovered = (
        int((near_to_prelabel.max(axis=1) < OVERLAP_IOU).sum()) if len(boxes) else len(near_boxes)
    )
    quantiles = np.quantile(confidence, [0.1, 0.25, 0.5, 0.75]) if len(confidence) else [np.nan] * 4
    confidence_values = [
        float(len(prelabels) == 0),
        _statistic(np.mean, confidence),
        _statistic(np.min, confidence),
        _statistic(np.max, confidence),
        _statistic(np.std, confidence),
        *quantiles,
        int((confidence < prelabel_threshold + LOW_CONFIDENCE_WIDTH).sum()),
        len(near),
        len(below),
        float(below["confidence"].sum()),
        near_uncovered,
    ]

    box_widths = boxes[:, 2] - boxes[:, 0]
    box_heights = boxes[:, 3] - boxes[:, 1]
    area_fraction = box_widths * box_heights / (width * height)
    short_side = np.minimum(box_widths, box_heights)
    pair_iou = pairwise_iou(boxes, boxes)
    np.fill_diagonal(pair_iou, 0.0)
    upper = np.triu_indices(len(boxes), k=1)
    same_class = classes[:, None] == classes[None, :]
    touches_edge = (
        (boxes[:, 0] <= EDGE_MARGIN_PIXELS)
        | (boxes[:, 1] <= EDGE_MARGIN_PIXELS)
        | (boxes[:, 2] >= width - EDGE_MARGIN_PIXELS)
        | (boxes[:, 3] >= height - EDGE_MARGIN_PIXELS)
    )
    centers_x = (boxes[:, 0] + boxes[:, 2]) / 2 / width
    centers_y = (boxes[:, 1] + boxes[:, 3]) / 2 / height
    class_counts = np.bincount(classes, minlength=len(BDD_CLASSES))
    count = len(boxes)
    geometry_values = [
        count,
        *class_counts.tolist(),
        _statistic(np.mean, area_fraction) if count else 0.0,
        _statistic(np.max, area_fraction) if count else 0.0,
        _statistic(np.min, area_fraction) if count else 0.0,
        _statistic(np.median, short_side) if count else 0.0,
        float((short_side < SMALL_SHORT_SIDE_PIXELS).mean()) if count else 0.0,
        int((short_side < TINY_SHORT_SIDE_PIXELS).sum()),
        float(np.mean(box_widths / np.clip(box_heights, 1e-6, None))) if count else 0.0,
        float(pair_iou[upper].max()) if count > 1 else 0.0,
        int((pair_iou[upper] >= OVERLAP_IOU).sum()),
        int(((pair_iou >= OVERLAP_IOU) & same_class)[upper].sum()),
        float((pair_iou >= CROWDING_IOU).any(axis=1).mean()) if count else 0.0,
        int(touches_edge.sum()),
        float(touches_edge.mean()) if count else 0.0,
        float(centers_y.mean()) if count else 0.0,
        float(centers_x.std()) if count else 0.0,
        float(centers_y.std()) if count else 0.0,
        _coverage_fraction(boxes, width, height),
    ]
    return np.asarray(confidence_values, np.float64), np.asarray(geometry_values, np.float64)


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


def metadata_values(weather: str, scene: str, time_of_day: str) -> np.ndarray:
    observed = {"weather": weather, "scene": scene, "time_of_day": time_of_day}
    return np.asarray(
        [
            float(observed[attribute] == value)
            for attribute, values in METADATA_VALUES.items()
            for value in values
        ]
    )


# --- table ---------------------------------------------------------------------------------------


def build_handcrafted_features(
    manifest_rows: pd.DataFrame,
    predictions: pd.DataFrame,
    prelabel_threshold: float,
    include_metadata: bool = False,
    worker_count: int = 8,
) -> pd.DataFrame:
    """One row per manifest row (columns image_id + feature columns)."""
    predictions_by_image = dict(tuple(predictions.groupby("image_id", sort=False)))
    empty = predictions.iloc[0:0]

    def features_for(row) -> np.ndarray:
        confidence_values, geometry_values = compute_box_features(
            predictions_by_image.get(row.image_id, empty), row.width, row.height, prelabel_threshold
        )
        parts = [
            confidence_values,
            geometry_values,
            compute_pixel_statistics(load_image_for_statistics(Path(row.path))),
        ]
        if include_metadata:
            parts.append(metadata_values(row.weather, row.scene, row.time_of_day))
        return np.concatenate(parts)

    rows = list(manifest_rows.itertuples())
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        matrix = list(executor.map(features_for, rows))
    names = (
        column_names("yolo_confidence", YOLO_CONFIDENCE_NAMES)
        + column_names("box_geometry", BOX_GEOMETRY_NAMES)
        + column_names("image_statistics", IMAGE_STATISTICS_NAMES)
        + (metadata_column_names() if include_metadata else [])
    )
    frame = pd.DataFrame(
        np.vstack(matrix) if matrix else np.zeros((0, len(names))), columns=names
    ).astype(np.float32)
    frame.insert(0, "image_id", [row.image_id for row in rows])
    return frame
