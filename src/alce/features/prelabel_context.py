"""Per-class and candidate context features from stored detector outputs.

Inference-safe: computed only from the stored YOLO detections of one image (pre-labels with
confidence >= threshold and low-confidence candidates below the threshold) and the image size,
never from ground truth, targets or manifest metadata.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alce.data.schema import CLASS_ID_BY_NAME
from alce.features.handcrafted import (
    LOW_CONFIDENCE_WIDTH,
    OVERLAP_IOU,
    SMALL_SHORT_SIDE_PIXELS,
    TINY_SHORT_SIDE_PIXELS,
    column_names,
)
from alce.matching.iou import pairwise_iou

PRELABEL_CONTEXT_VERSION = "context-v2"
PRELABEL_CONTEXT_GROUP = "prelabel_context"

CLASS_GROUPS: dict[str, tuple[str, ...]] = {
    "person": ("pedestrian", "rider"),
    "vehicle": ("car", "truck", "bus", "train"),
    "two_wheeler": ("motorcycle", "bicycle"),
    "traffic_control": ("traffic light", "traffic sign"),
}
CLASS_GROUP_IDS: dict[str, tuple[int, ...]] = {
    group_name: tuple(CLASS_ID_BY_NAME[class_name] for class_name in class_names)
    for group_name, class_names in CLASS_GROUPS.items()
}
DEFAULT_SIMILAR_CLASS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("car", "truck", "bus"),
    ("bicycle", "motorcycle"),
)

DUPLICATE_PAIR_IOU = 0.8
RELABEL_HINT_CONFIDENCE_RATIO = 0.5
LOCALIZATION_HINT_MINIMUM_IOU = 0.3
LOCALIZATION_HINT_MAXIMUM_IOU = 0.7
NEIGHBOUR_IOU = 0.1
LOWEST_CONFIDENCE_COUNT = 5
CRITICAL_PERSON_SHORT_SIDE_PIXELS = TINY_SHORT_SIDE_PIXELS
SEVERE_SHORT_SIDE_PIXELS = SMALL_SHORT_SIDE_PIXELS
LOOSE_UNCOVERED_IOU = 0.3
POOR_LOCALIZATION_MINIMUM_IOU = 0.3
UNCOVERED_CLUSTER_IOU = 0.3
CANDIDATE_CONFIDENCE_THRESHOLD_10 = 0.10
CANDIDATE_CONFIDENCE_THRESHOLD_15 = 0.15
TOP_CONFIDENCE_COUNT = 3

GROUP_FEATURE_SUFFIXES = (
    "prelabel_count",
    "low_confidence_count",
    "confidence_minimum",
    "small_count",
    "uncovered_candidate_count",
    "uncovered_candidate_confidence_maximum",
    "uncovered_candidate_confidence_sum",
    "uncovered_candidate_small_count",
)
GLOBAL_FEATURE_NAMES = (
    "duplicate_pair_count",
    "similar_class_overlap_pair_count",
    "cross_class_overlap_pair_count",
    "relabel_hint_count",
    "relabel_hint_confidence_maximum",
    "localization_hint_count",
    "confidence_bin_25_35_count",
    "confidence_bin_35_50_count",
    "confidence_bin_50_70_count",
    "confidence_bin_70_100_count",
    *(f"lowest_confidence_{rank}" for rank in range(1, LOWEST_CONFIDENCE_COUNT + 1)),
    "uncovered_candidate_area_fraction_sum",
    "uncovered_candidate_bottom_half_fraction",
    "neighbour_count_maximum",
)
CRITICAL_CONTEXT_FEATURE_NAMES = (
    "person_uncovered_candidate_critical_size_count",
    "person_uncovered_candidate_critical_size_confidence_sum",
    "person_uncovered_candidate_top_2_confidence",
    "person_uncovered_candidate_top_3_confidence",
    "person_uncovered_candidate_confidence_10_count",
    "person_uncovered_candidate_confidence_15_count",
    "person_candidate_boxed_as_other_count",
    "person_candidate_boxed_as_other_confidence_maximum",
    "person_candidate_poor_localization_count",
    "person_prelabel_tiny_count",
    "person_prelabel_critical_size_low_confidence_count",
    "person_prelabel_overlapping_other_class_count",
    "uncovered_candidate_severe_size_count",
    "uncovered_candidate_severe_size_confidence_sum",
    "uncovered_candidate_loose_count",
    "uncovered_candidate_loose_confidence_sum",
    "uncovered_candidate_confidence_maximum",
    "uncovered_candidate_count_confidence_15",
    "prelabel_severe_size_low_confidence_count",
    "uncovered_candidate_cluster_maximum",
)
PRELABEL_CONTEXT_NAMES: tuple[str, ...] = (
    *(f"{group}_{suffix}" for group in CLASS_GROUPS for suffix in GROUP_FEATURE_SUFFIXES),
    *GLOBAL_FEATURE_NAMES,
    *CRITICAL_CONTEXT_FEATURE_NAMES,
)


def _optional_statistic(function, values: np.ndarray) -> float:
    return float(function(values)) if len(values) else float("nan")


def _class_id(item: str | int) -> int:
    return CLASS_ID_BY_NAME[item] if isinstance(item, str) else int(item)


def _similar_class_id_groups(
    similar_class_groups: Sequence[Sequence[str | int]],
) -> tuple[frozenset[int], ...]:
    resolved = []
    for group in similar_class_groups:
        resolved.append(frozenset(_class_id(item) for item in group))
    return tuple(resolved)


def _box_short_side(boxes: np.ndarray) -> np.ndarray:
    box_widths = np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None)
    box_heights = np.clip(boxes[:, 3] - boxes[:, 1], 0.0, None)
    return np.minimum(box_widths, box_heights)


def _count_half_open(values: np.ndarray, lower: float, upper: float) -> int:
    return int(((values >= lower) & (values < upper)).sum())


def _is_severe_size(classes: np.ndarray, short_side: np.ndarray) -> np.ndarray:
    is_person = np.isin(classes, CLASS_GROUP_IDS["person"])
    is_severe_general = short_side >= SEVERE_SHORT_SIDE_PIXELS
    is_severe_person = is_person & (short_side >= CRITICAL_PERSON_SHORT_SIDE_PIXELS)
    return is_severe_general | is_severe_person


def compute_prelabel_context(
    image_predictions: pd.DataFrame,
    width: int,
    height: int,
    prelabel_threshold: float,
    similar_class_groups: Sequence[Sequence[str | int]] = DEFAULT_SIMILAR_CLASS_GROUPS,
) -> np.ndarray:
    """Context feature vector for one image's stored detections (pre-labels + candidates)."""
    prelabels = image_predictions[image_predictions["confidence"] >= prelabel_threshold]
    candidates = image_predictions[image_predictions["confidence"] < prelabel_threshold]

    prelabel_confidence = prelabels["confidence"].to_numpy(np.float64)
    prelabel_boxes = prelabels[["x1", "y1", "x2", "y2"]].to_numpy(np.float64)
    prelabel_classes = prelabels["class_id"].to_numpy(int)
    prelabel_short_side = _box_short_side(prelabel_boxes)

    candidate_confidence = candidates["confidence"].to_numpy(np.float64)
    candidate_boxes = candidates[["x1", "y1", "x2", "y2"]].to_numpy(np.float64)
    candidate_classes = candidates["class_id"].to_numpy(int)
    candidate_short_side = _box_short_side(candidate_boxes)

    prelabel_count = len(prelabel_boxes)
    candidate_count = len(candidate_boxes)
    person_class_ids = CLASS_GROUP_IDS["person"]
    person_prelabels = np.isin(prelabel_classes, person_class_ids)
    person_candidates = np.isin(candidate_classes, person_class_ids)

    if candidate_count and prelabel_count:
        candidate_to_prelabel = pairwise_iou(candidate_boxes, prelabel_boxes)
        best_prelabel_index = candidate_to_prelabel.argmax(axis=1)
        best_prelabel_iou = candidate_to_prelabel.max(axis=1)
        uncovered = best_prelabel_iou < OVERLAP_IOU
        uncovered_loose = best_prelabel_iou < LOOSE_UNCOVERED_IOU
        best_prelabel_classes = prelabel_classes[best_prelabel_index]
        best_prelabel_confidence = prelabel_confidence[best_prelabel_index]
        best_prelabel_is_person = np.isin(best_prelabel_classes, person_class_ids)
        relabel_hint = (
            (best_prelabel_iou >= OVERLAP_IOU)
            & (candidate_classes != best_prelabel_classes)
            & (candidate_confidence >= RELABEL_HINT_CONFIDENCE_RATIO * best_prelabel_confidence)
        )
        localization_hint = (
            (candidate_classes == best_prelabel_classes)
            & (best_prelabel_iou >= LOCALIZATION_HINT_MINIMUM_IOU)
            & (best_prelabel_iou < LOCALIZATION_HINT_MAXIMUM_IOU)
        )
        covered_by_other = (best_prelabel_iou >= OVERLAP_IOU) & ~best_prelabel_is_person
        person_boxed_as_other = person_candidates & covered_by_other
        person_poor_localization = (
            person_candidates
            & best_prelabel_is_person
            & (best_prelabel_iou >= POOR_LOCALIZATION_MINIMUM_IOU)
            & (best_prelabel_iou < OVERLAP_IOU)
        )
    else:
        uncovered = np.ones(candidate_count, dtype=bool)
        uncovered_loose = np.ones(candidate_count, dtype=bool)
        relabel_hint = np.zeros(candidate_count, dtype=bool)
        localization_hint = np.zeros(candidate_count, dtype=bool)
        person_boxed_as_other = np.zeros(candidate_count, dtype=bool)
        person_poor_localization = np.zeros(candidate_count, dtype=bool)

    values: list[float] = []
    low_confidence_limit = prelabel_threshold + LOW_CONFIDENCE_WIDTH
    for class_ids in CLASS_GROUP_IDS.values():
        group_prelabels = np.isin(prelabel_classes, class_ids)
        group_prelabel_confidence = prelabel_confidence[group_prelabels]
        group_prelabel_short_side = prelabel_short_side[group_prelabels]

        group_uncovered = uncovered & np.isin(candidate_classes, class_ids)
        group_uncovered_confidence = candidate_confidence[group_uncovered]
        group_uncovered_short_side = candidate_short_side[group_uncovered]

        values.extend(
            [
                int(group_prelabels.sum()),
                int((group_prelabel_confidence < low_confidence_limit).sum()),
                _optional_statistic(np.min, group_prelabel_confidence),
                int((group_prelabel_short_side < SMALL_SHORT_SIDE_PIXELS).sum()),
                int(group_uncovered.sum()),
                _optional_statistic(np.max, group_uncovered_confidence),
                float(group_uncovered_confidence.sum()),
                int((group_uncovered_short_side < SMALL_SHORT_SIDE_PIXELS).sum()),
            ]
        )

    prelabel_pair_iou = pairwise_iou(prelabel_boxes, prelabel_boxes)
    np.fill_diagonal(prelabel_pair_iou, 0.0)
    upper_indices = np.triu_indices(prelabel_count, k=1)
    same_class = prelabel_classes[:, None] == prelabel_classes[None, :]
    similar_class = np.zeros((prelabel_count, prelabel_count), dtype=bool)
    for group_ids in _similar_class_id_groups(similar_class_groups):
        in_group = np.isin(prelabel_classes, list(group_ids))
        similar_class |= in_group[:, None] & in_group[None, :]
    similar_class &= ~same_class

    overlap = prelabel_pair_iou >= OVERLAP_IOU
    duplicate_pair_count = int(
        ((prelabel_pair_iou >= DUPLICATE_PAIR_IOU) & same_class)[upper_indices].sum()
    )
    similar_overlap_count = int((overlap & similar_class)[upper_indices].sum())
    cross_overlap_count = int((overlap & ~same_class & ~similar_class)[upper_indices].sum())

    relabel_hint_confidence = candidate_confidence[relabel_hint]
    bin_25_35_count = _count_half_open(prelabel_confidence, prelabel_threshold, 0.35)
    bin_35_50_count = _count_half_open(prelabel_confidence, 0.35, 0.5)
    bin_50_70_count = _count_half_open(prelabel_confidence, 0.5, 0.7)
    bin_70_100_count = int(((prelabel_confidence >= 0.7) & (prelabel_confidence <= 1.0)).sum())

    lowest_confidences = np.full(LOWEST_CONFIDENCE_COUNT, np.nan, dtype=np.float64)
    sorted_confidence = np.sort(prelabel_confidence)
    available_count = min(prelabel_count, LOWEST_CONFIDENCE_COUNT)
    lowest_confidences[:available_count] = sorted_confidence[:available_count]

    uncovered_boxes = candidate_boxes[uncovered]
    uncovered_widths = np.clip(uncovered_boxes[:, 2] - uncovered_boxes[:, 0], 0.0, None)
    uncovered_heights = np.clip(uncovered_boxes[:, 3] - uncovered_boxes[:, 1], 0.0, None)
    uncovered_area = float((uncovered_widths * uncovered_heights).sum())
    uncovered_area_fraction_sum = uncovered_area / (width * height)
    uncovered_centers_y = (uncovered_boxes[:, 1] + uncovered_boxes[:, 3]) / 2.0
    in_bottom_half = uncovered_centers_y >= height / 2.0
    uncovered_bottom_half_fraction = _optional_statistic(np.mean, in_bottom_half)

    neighbour_counts = (prelabel_pair_iou >= NEIGHBOUR_IOU).sum(axis=1)
    neighbour_count_maximum = int(neighbour_counts.max()) if prelabel_count > 1 else 0

    values.extend(
        [
            duplicate_pair_count,
            similar_overlap_count,
            cross_overlap_count,
            int(relabel_hint.sum()),
            _optional_statistic(np.max, relabel_hint_confidence),
            int(localization_hint.sum()),
            bin_25_35_count,
            bin_35_50_count,
            bin_50_70_count,
            bin_70_100_count,
            *lowest_confidences.tolist(),
            uncovered_area_fraction_sum,
            uncovered_bottom_half_fraction,
            neighbour_count_maximum,
        ]
    )

    person_uncovered = uncovered & person_candidates
    person_uncovered_confidence = candidate_confidence[person_uncovered]
    person_uncovered_short_side = candidate_short_side[person_uncovered]
    person_uncovered_critical = person_uncovered_short_side >= CRITICAL_PERSON_SHORT_SIDE_PIXELS
    person_uncovered_critical_confidence = person_uncovered_confidence[person_uncovered_critical]

    top_person_confidences = np.full(TOP_CONFIDENCE_COUNT, np.nan, dtype=np.float64)
    descending_person_confidence = np.sort(person_uncovered_confidence)[::-1]
    top_count = min(len(descending_person_confidence), TOP_CONFIDENCE_COUNT)
    top_person_confidences[:top_count] = descending_person_confidence[:top_count]

    person_confidence_10_count = int(
        (person_uncovered_confidence >= CANDIDATE_CONFIDENCE_THRESHOLD_10).sum()
    )
    person_confidence_15_count = int(
        (person_uncovered_confidence >= CANDIDATE_CONFIDENCE_THRESHOLD_15).sum()
    )
    person_boxed_as_other_confidence = candidate_confidence[person_boxed_as_other]

    person_prelabel_confidence = prelabel_confidence[person_prelabels]
    person_prelabel_short_side = prelabel_short_side[person_prelabels]
    person_prelabel_tiny_count = int((person_prelabel_short_side < TINY_SHORT_SIDE_PIXELS).sum())
    person_prelabel_critical = person_prelabel_short_side >= CRITICAL_PERSON_SHORT_SIDE_PIXELS
    person_prelabel_low_confidence = person_prelabel_confidence < low_confidence_limit
    person_prelabel_critical_low_count = int(
        (person_prelabel_critical & person_prelabel_low_confidence).sum()
    )
    person_prelabel_overlapping_other = person_prelabels & (overlap & ~same_class).any(axis=1)

    uncovered_confidence = candidate_confidence[uncovered]
    uncovered_severe = uncovered & _is_severe_size(candidate_classes, candidate_short_side)
    uncovered_severe_confidence = candidate_confidence[uncovered_severe]
    uncovered_loose_confidence = candidate_confidence[uncovered_loose]
    uncovered_confidence_15_count = int(
        (uncovered_confidence >= CANDIDATE_CONFIDENCE_THRESHOLD_15).sum()
    )

    prelabel_severe = _is_severe_size(prelabel_classes, prelabel_short_side)
    prelabel_severe_low_confidence = prelabel_severe & (prelabel_confidence < low_confidence_limit)

    if len(uncovered_boxes) > 1:
        uncovered_pair_iou = pairwise_iou(uncovered_boxes, uncovered_boxes)
        np.fill_diagonal(uncovered_pair_iou, 0.0)
        uncovered_cluster_counts = (uncovered_pair_iou >= UNCOVERED_CLUSTER_IOU).sum(axis=1)
        uncovered_candidate_cluster_maximum = int(uncovered_cluster_counts.max())
    else:
        uncovered_candidate_cluster_maximum = 0

    values.extend(
        [
            int(person_uncovered_critical.sum()),
            float(person_uncovered_critical_confidence.sum()),
            float(top_person_confidences[1]),
            float(top_person_confidences[2]),
            person_confidence_10_count,
            person_confidence_15_count,
            int(person_boxed_as_other.sum()),
            _optional_statistic(np.max, person_boxed_as_other_confidence),
            int(person_poor_localization.sum()),
            person_prelabel_tiny_count,
            person_prelabel_critical_low_count,
            int(person_prelabel_overlapping_other.sum()),
            int(uncovered_severe.sum()),
            float(uncovered_severe_confidence.sum()),
            int(uncovered_loose.sum()),
            float(uncovered_loose_confidence.sum()),
            _optional_statistic(np.max, uncovered_confidence),
            uncovered_confidence_15_count,
            int(prelabel_severe_low_confidence.sum()),
            uncovered_candidate_cluster_maximum,
        ]
    )
    return np.asarray(values, dtype=np.float64)


def build_prelabel_context_frame(
    manifest_rows: pd.DataFrame,
    predictions: pd.DataFrame,
    prelabel_threshold: float,
    similar_class_groups: Sequence[Sequence[str | int]] = DEFAULT_SIMILAR_CLASS_GROUPS,
) -> pd.DataFrame:
    """One row per manifest row with `image_id` and `prelabel_context__*` float32 columns."""
    predictions_by_image = dict(tuple(predictions.groupby("image_id", sort=False)))
    empty = predictions.iloc[0:0]
    rows = list(manifest_rows.itertuples())
    matrix = [
        compute_prelabel_context(
            predictions_by_image.get(row.image_id, empty),
            row.width,
            row.height,
            prelabel_threshold,
            similar_class_groups=similar_class_groups,
        )
        for row in rows
    ]
    names = column_names(PRELABEL_CONTEXT_GROUP, PRELABEL_CONTEXT_NAMES)
    values = np.vstack(matrix) if matrix else np.zeros((0, len(names)))
    frame = pd.DataFrame(values, columns=names).astype(np.float32)
    frame.insert(0, "image_id", [row.image_id for row in rows])
    return frame
