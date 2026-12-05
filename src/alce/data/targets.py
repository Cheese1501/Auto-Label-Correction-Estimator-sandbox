"""Per-image targets from matching pre-label boxes to GT (PROJECT_PLAN §8, P1-T3).

Counting convention (decision 2026-12-06): `tp` includes loc and cls pairs, `fp` includes
dup; n_loc / n_cls / n_dup are flags within them.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from alce.configuration import load_configuration
from alce.data.bdd_labels import BDDImage
from alce.data.class_mapping import BDD_CLASSES
from alce.data.matching import MatchingParameters, match_boxes
from alce.data.schemas import TARGETS_SCHEMA


@dataclass(frozen=True)
class TimeCostCoefficients:
    """Linear correction-time model T_proxy (§8); the prior is replaced by the pilot fit."""

    fixed_seconds: float
    seconds_per_false_positive: float
    seconds_per_localization_error: float
    seconds_per_class_error: float
    seconds_per_false_negative: float
    seconds_per_true_positive: float
    version: str

    @classmethod
    def from_configuration(cls) -> TimeCostCoefficients:
        data = load_configuration("data")
        prior = data["t_proxy_prior"]
        return cls(
            **{name: float(value) for name, value in prior.items()},
            version=data["t_proxy_version"],
        )


def compute_q_proxy(tp: int, fp: int, fn: int, n_loc: int, n_cls: int) -> float:
    denominator = 2 * tp + fp + fn + 0.5 * n_loc + 0.5 * n_cls
    return 1.0 if denominator == 0 else 2 * tp / denominator


def compute_t_proxy(
    tp: int, fp: int, fn: int, n_loc: int, n_cls: int, coefficients: TimeCostCoefficients
) -> float:
    return (
        coefficients.fixed_seconds
        + coefficients.seconds_per_false_positive * fp
        + coefficients.seconds_per_localization_error * n_loc
        + coefficients.seconds_per_class_error * n_cls
        + coefficients.seconds_per_false_negative * fn
        + coefficients.seconds_per_true_positive * tp
    )


def normalized_center_to_corner_pixels(
    boxes_normalized_center: np.ndarray, image_width: int, image_height: int
) -> np.ndarray:
    boxes = np.asarray(boxes_normalized_center, dtype=np.float64).reshape(-1, 4)
    center_x = boxes[:, 0] * image_width
    center_y = boxes[:, 1] * image_height
    width = boxes[:, 2] * image_width
    height = boxes[:, 3] * image_height
    return np.stack(
        [center_x - width / 2, center_y - height / 2, center_x + width / 2, center_y + height / 2],
        axis=1,
    )


def compute_image_targets(
    image: BDDImage,
    box_ids: np.ndarray,
    boxes_normalized_center: np.ndarray,
    box_classes: Sequence[str],
    parameters: MatchingParameters,
    coefficients: TimeCostCoefficients,
) -> dict:
    """Targets for one image. Boxes are the pre-label (normalised cx, cy, w, h)."""
    ground_truth_boxes = np.array(
        [[box.x1, box.y1, box.x2, box.y2] for box in image.boxes], dtype=np.float64
    ).reshape(-1, 4)
    ground_truth_classes = [box.category for box in image.boxes]
    predicted_boxes = normalized_center_to_corner_pixels(
        boxes_normalized_center, image.width, image.height
    )
    result = match_boxes(
        predicted_boxes, list(box_classes), ground_truth_boxes, ground_truth_classes, parameters
    )
    counts = result.counts

    false_negative_boxes = []
    for ground_truth_index in result.false_negative_indices:
        x1, y1, x2, y2 = ground_truth_boxes[ground_truth_index]
        false_negative_boxes.append(
            [
                round((x1 + x2) / 2 / image.width, 6),
                round((y1 + y2) / 2 / image.height, 6),
                round((x2 - x1) / image.width, 6),
                round((y2 - y1) / image.height, 6),
                ground_truth_classes[ground_truth_index],
            ]
        )
    box_labels = {
        str(int(box_id)): [label, round(float(iou), 4)]
        for box_id, label, iou in zip(box_ids, result.box_labels, result.box_ious, strict=True)
    }
    error_counts = dict(
        tp=counts.tp, fp=counts.fp, fn=counts.fn, n_loc=counts.n_loc, n_cls=counts.n_cls
    )
    return {
        "image_id": image.image_id,
        **error_counts,
        "n_dup": counts.n_dup,
        "n_ignored": counts.n_ignored,
        "n_gt": counts.n_gt,
        "q_proxy": compute_q_proxy(**error_counts),
        "t_proxy": compute_t_proxy(**error_counts, coefficients=coefficients),
        "t_proxy_version": coefficients.version,
        "fn_boxes": json.dumps(false_negative_boxes),
        "box_labels": json.dumps(box_labels),
    }


def build_targets_table(
    images: Sequence[BDDImage],
    yolo_predictions: pa.Table,
    parameters: MatchingParameters,
    coefficients: TimeCostCoefficients,
) -> pa.Table:
    """One row per image in `images`; only `is_prelabel` rows of yolo_preds are used."""
    predictions = yolo_predictions.to_pandas()
    prelabels = predictions[predictions["is_prelabel"]]
    known_image_ids = {image.image_id for image in images}
    unknown_image_ids = set(prelabels["image_id"]) - known_image_ids
    if unknown_image_ids:
        raise ValueError(f"yolo_preds has images without GT: {sorted(unknown_image_ids)[:5]}")
    prelabels_by_image = {
        image_id: group for image_id, group in prelabels.groupby("image_id", sort=False)
    }
    rows = []
    for image in images:
        image_prelabels = prelabels_by_image.get(image.image_id)
        if image_prelabels is None:
            box_ids, boxes, box_classes = np.zeros(0, int), np.zeros((0, 4)), []
        else:
            image_prelabels = image_prelabels.sort_values("box_id")
            box_ids = image_prelabels["box_id"].to_numpy()
            boxes = image_prelabels[["cx", "cy", "w", "h"]].to_numpy(dtype=np.float64)
            box_classes = image_prelabels["bdd_cls"].tolist()
        rows.append(
            compute_image_targets(image, box_ids, boxes, box_classes, parameters, coefficients)
        )
    return pa.Table.from_pylist(rows, schema=TARGETS_SCHEMA)


def summarize_targets(table: pa.Table, images: Sequence[BDDImage]) -> str:
    """Distribution of q_proxy / t_proxy and FN by class (P1-T3 'done' check)."""
    targets = table.to_pandas()
    q_proxy = targets["q_proxy"]
    t_proxy = targets["t_proxy"]
    quantiles = " / ".join(
        f"{value:.3f}" for value in q_proxy.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    )
    histogram = np.histogram(q_proxy, bins=np.linspace(0, 1, 11))[0]
    lines = [
        f"images: {len(targets)}",
        f"totals: tp {targets['tp'].sum()} (loc {targets['n_loc'].sum()}, "
        f"cls {targets['n_cls'].sum()})  fp {targets['fp'].sum()} "
        f"(dup {targets['n_dup'].sum()})  fn {targets['fn'].sum()}  "
        f"n_gt {targets['n_gt'].sum()}  ignored boxes {targets['n_ignored'].sum()}",
        f"q_proxy: mean {q_proxy.mean():.3f}  quantiles 10/25/50/75/90 = {quantiles}",
        "q_proxy histogram (0.1 bins): " + " ".join(str(int(count)) for count in histogram),
        f"t_proxy ({targets['t_proxy_version'].iloc[0]}): median {t_proxy.median():.0f} s  "
        f"p90 {t_proxy.quantile(0.9):.0f} s  max {t_proxy.max():.0f} s",
    ]
    false_negatives_per_class = Counter(
        box[4] for boxes_json in targets["fn_boxes"] for box in json.loads(boxes_json)
    )
    valid_ground_truth_per_class: Counter[str] = Counter()
    minimum_side_pixels = MatchingParameters.from_configuration().minimum_side_pixels
    for image in images:
        for box in image.boxes:
            if min(box.x2 - box.x1, box.y2 - box.y1) >= minimum_side_pixels:
                valid_ground_truth_per_class[box.category] += 1
    lines.append(f"FN by class (GT >= {minimum_side_pixels:g} px):")
    lines.append(f"  {'class':<14}{'GT':>8}{'FN':>8}{'FN rate':>9}")
    for class_name in BDD_CLASSES:
        ground_truth_count = valid_ground_truth_per_class[class_name]
        false_negative_count = false_negatives_per_class[class_name]
        rate = false_negative_count / ground_truth_count if ground_truth_count else float("nan")
        lines.append(
            f"  {class_name:<14}{ground_truth_count:>8}{false_negative_count:>8}{rate:>9.1%}"
        )
    images_with_person_false_negative = sum(
        1
        for boxes_json in targets["fn_boxes"]
        if any(box[4] in ("pedestrian", "rider") for box in json.loads(boxes_json))
    )
    lines.append(
        f"images with >= 1 pedestrian/rider FN: {images_with_person_false_negative} "
        f"({images_with_person_false_negative / len(targets):.1%})"
    )
    # COCO has no rider: every matched rider is a cls error (relevant for pi_max, §14).
    riders_matched = valid_ground_truth_per_class["rider"] - false_negatives_per_class["rider"]
    images_with_rider = sum(
        1 for image in images if any(box.category == "rider" for box in image.boxes)
    )
    lines.append(
        f"rider: GT {valid_ground_truth_per_class['rider']}, matched (always cls) "
        f"{riders_matched}, images containing a rider {images_with_rider}"
    )
    return "\n".join(lines)
