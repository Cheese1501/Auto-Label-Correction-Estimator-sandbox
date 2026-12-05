"""Hungarian matching of pre-label boxes to GT + error classification (PROJECT_PLAN §8).

Input boxes are the pre-label the annotator sees (the caller keeps only the o2o head,
conf >= tau_pre and mappable classes), in pixel xyxy on the original image.

Rules
1. Cost = 1 - IoU, class-agnostic, `scipy.optimize.linear_sum_assignment`. Pairs with
   IoU below the match threshold get a prohibitive cost, so the solver first maximises the
   number of valid pairs and only then their IoU.
2. Valid pair: different class -> "cls"; same class and IoU below the localization
   threshold -> "loc"; else "tp". All three count in `tp`; `n_cls` / `n_loc` flag them.
3. Unmatched box: IoU >= match threshold with a matched GT -> "dup" (counted in `fp`,
   flagged in `n_dup`); else IoU >= match threshold with an ignored GT -> "ignore"; else "fp".
4. GT whose short side is below the minimum side is an ignore region (I6): never FN, never
   matched, and boxes on it are neither TP nor FP.
5. Unmatched non-ignored GT -> FN (`false_negative_indices`, original GT indices).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from alce.configuration import load_configuration

LABEL_TRUE_POSITIVE = "tp"
LABEL_LOCALIZATION_ERROR = "loc"
LABEL_CLASS_ERROR = "cls"
LABEL_FALSE_POSITIVE = "fp"
LABEL_DUPLICATE = "dup"
LABEL_IGNORED = "ignore"
MATCHED_LABELS = (LABEL_TRUE_POSITIVE, LABEL_LOCALIZATION_ERROR, LABEL_CLASS_ERROR)


@dataclass(frozen=True)
class MatchingParameters:
    iou_match_threshold: float
    iou_localization_threshold: float
    minimum_side_pixels: float

    @classmethod
    def from_configuration(cls) -> MatchingParameters:
        data = load_configuration("data")
        return cls(
            iou_match_threshold=float(data["matching"]["iou_match_threshold"]),
            iou_localization_threshold=float(data["matching"]["iou_localization_threshold"]),
            minimum_side_pixels=float(data["minimum_side_pixels"]),
        )


@dataclass(frozen=True)
class MatchingCounts:
    """Field names are the targets.parquet columns (PROJECT_PLAN §7)."""

    tp: int  # matched pairs, includes loc and cls
    fp: int  # unmatched boxes, includes dup
    fn: int
    n_loc: int
    n_cls: int
    n_dup: int
    n_ignored: int  # boxes on an ignored (small) GT
    n_gt: int  # GT outside ignore regions


@dataclass(frozen=True)
class MatchingResult:
    box_labels: list[str]  # per box: tp | loc | cls | fp | dup | ignore
    # per box: IoU with its matched / duplicated / ignored GT; fp -> best IoU with any valid GT
    box_ious: np.ndarray
    matched_ground_truth_index: list[int | None]  # per box, original GT indexing
    false_negative_indices: list[int]
    counts: MatchingCounts


def pairwise_iou(first_boxes: np.ndarray, second_boxes: np.ndarray) -> np.ndarray:
    """IoU matrix (len(first), len(second)) for xyxy boxes; zero-area boxes give 0."""
    first = np.asarray(first_boxes, dtype=float).reshape(-1, 4)
    second = np.asarray(second_boxes, dtype=float).reshape(-1, 4)
    top_left = np.maximum(first[:, None, :2], second[None, :, :2])
    bottom_right = np.minimum(first[:, None, 2:], second[None, :, 2:])
    intersection = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    first_area = np.clip(first[:, 2:] - first[:, :2], 0, None).prod(axis=1)
    second_area = np.clip(second[:, 2:] - second[:, :2], 0, None).prod(axis=1)
    union = first_area[:, None] + second_area[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def small_ground_truth_mask(
    ground_truth_boxes: np.ndarray, minimum_side_pixels: float
) -> np.ndarray:
    """True where the GT box's short side (original-image pixels) is below the minimum."""
    boxes = np.asarray(ground_truth_boxes, dtype=float).reshape(-1, 4)
    short_side = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    return short_side < minimum_side_pixels


def match_boxes_from_iou_matrix(
    iou_matrix: np.ndarray,
    predicted_classes: Sequence[str | None],
    ground_truth_classes: Sequence[str],
    parameters: MatchingParameters,
    ground_truth_ignored: Sequence[bool] | np.ndarray | None = None,
) -> MatchingResult:
    box_count, ground_truth_count = len(predicted_classes), len(ground_truth_classes)
    iou_matrix = np.asarray(iou_matrix, dtype=float)
    if iou_matrix.size == 0 and box_count * ground_truth_count == 0:
        iou_matrix = iou_matrix.reshape(box_count, ground_truth_count)  # accept [] for empty
    if iou_matrix.shape != (box_count, ground_truth_count):
        raise ValueError(f"iou shape {iou_matrix.shape} != ({box_count}, {ground_truth_count})")
    if any(class_name is None for class_name in predicted_classes):
        raise ValueError("unmappable box (bdd_cls=None) must be filtered out before matching")
    if ground_truth_ignored is None:
        ignored_mask = np.zeros(ground_truth_count, dtype=bool)
    else:
        ignored_mask = np.asarray(ground_truth_ignored, dtype=bool)
    if ignored_mask.shape != (ground_truth_count,):
        raise ValueError(
            f"ground_truth_ignored shape {ignored_mask.shape} != ({ground_truth_count},)"
        )

    valid_indices = np.flatnonzero(~ignored_mask)
    ignored_indices = np.flatnonzero(ignored_mask)
    box_labels = [LABEL_FALSE_POSITIVE] * box_count
    box_ious = np.zeros(box_count)
    matched_index: list[int | None] = [None] * box_count

    if box_count and valid_indices.size:
        valid_iou = iou_matrix[:, valid_indices]
        is_valid_pair = valid_iou >= parameters.iou_match_threshold
        # Prohibitive cost > any total valid cost, so more valid pairs always wins.
        prohibitive_cost = min(box_count, valid_indices.size) + 1.0
        cost = np.where(is_valid_pair, 1.0 - valid_iou, prohibitive_cost)
        for box_index, column in zip(*linear_sum_assignment(cost), strict=True):
            if not is_valid_pair[box_index, column]:
                continue
            ground_truth_index = int(valid_indices[column])
            matched_index[box_index] = ground_truth_index
            box_ious[box_index] = valid_iou[box_index, column]
            if predicted_classes[box_index] != ground_truth_classes[ground_truth_index]:
                box_labels[box_index] = LABEL_CLASS_ERROR
            elif valid_iou[box_index, column] < parameters.iou_localization_threshold:
                box_labels[box_index] = LABEL_LOCALIZATION_ERROR
            else:
                box_labels[box_index] = LABEL_TRUE_POSITIVE

    matched_ground_truth = np.array(
        sorted({index for index in matched_index if index is not None}), dtype=int
    )
    for box_index in range(box_count):
        if matched_index[box_index] is not None:
            continue
        best_matched_iou = (
            iou_matrix[box_index, matched_ground_truth].max() if matched_ground_truth.size else 0.0
        )
        best_ignored_iou = (
            iou_matrix[box_index, ignored_indices].max() if ignored_indices.size else 0.0
        )
        if best_matched_iou >= parameters.iou_match_threshold:
            box_labels[box_index] = LABEL_DUPLICATE
            box_ious[box_index] = best_matched_iou
        elif best_ignored_iou >= parameters.iou_match_threshold:
            box_labels[box_index] = LABEL_IGNORED
            box_ious[box_index] = best_ignored_iou
        else:
            box_ious[box_index] = (
                iou_matrix[box_index, valid_indices].max() if valid_indices.size else 0.0
            )

    matched_set = set(matched_ground_truth.tolist())
    false_negative_indices = [
        int(index) for index in valid_indices if int(index) not in matched_set
    ]
    counts = MatchingCounts(
        tp=sum(label in MATCHED_LABELS for label in box_labels),
        fp=sum(label in (LABEL_FALSE_POSITIVE, LABEL_DUPLICATE) for label in box_labels),
        fn=len(false_negative_indices),
        n_loc=box_labels.count(LABEL_LOCALIZATION_ERROR),
        n_cls=box_labels.count(LABEL_CLASS_ERROR),
        n_dup=box_labels.count(LABEL_DUPLICATE),
        n_ignored=box_labels.count(LABEL_IGNORED),
        n_gt=int(valid_indices.size),
    )
    return MatchingResult(box_labels, box_ious, matched_index, false_negative_indices, counts)


def match_boxes(
    predicted_boxes: np.ndarray,
    predicted_classes: Sequence[str | None],
    ground_truth_boxes: np.ndarray,
    ground_truth_classes: Sequence[str],
    parameters: MatchingParameters,
) -> MatchingResult:
    """Match pixel xyxy boxes on the original image; small GT become ignore regions."""
    predicted = np.asarray(predicted_boxes, dtype=float).reshape(-1, 4)
    ground_truth = np.asarray(ground_truth_boxes, dtype=float).reshape(-1, 4)
    if len(predicted) != len(predicted_classes) or len(ground_truth) != len(ground_truth_classes):
        raise ValueError("box and class lengths differ")
    return match_boxes_from_iou_matrix(
        pairwise_iou(predicted, ground_truth),
        predicted_classes,
        ground_truth_classes,
        parameters,
        ground_truth_ignored=small_ground_truth_mask(ground_truth, parameters.minimum_side_pixels),
    )
