"""Error taxonomy and quality score (PROJECT_PLAN §4.1, §4.2), inspired by TIDE.

Operation matching (class-agnostic, so a wrong class is RELABEL and not ADD + DELETE):
    GT unmatched                     -> ADD
    prediction unmatched             -> DELETE (never also RESIZE / RELABEL)
    matched, IoU < keep_iou          -> RESIZE
    matched, class differs           -> RELABEL   (can co-occur with RESIZE)
    matched, IoU >= keep_iou, same   -> KEEP
Quality matching is a separate fixed matching: same class, IoU >= 0.5, one-to-one.
Invariant: N_GT = N_pred - N_delete + N_add.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from alce.configuration import load_configuration
from alce.matching.hungarian import assign_with_dummies
from alce.matching.iou import as_boxes, pairwise_iou

OPERATION_KEEP = "keep"
OPERATION_DELETE = "delete"
OPERATION_RESIZE = "resize"
OPERATION_RELABEL = "relabel"
OPERATION_RESIZE_RELABEL = "resize+relabel"


@dataclass(frozen=True)
class MatchingParameters:
    minimum_iou: float = 0.2
    class_mismatch_penalty: float = 0.1
    unmatched_cost: float = 0.5
    keep_iou: float = 0.85
    quality_minimum_iou: float = 0.5
    small_box_short_side_pixels: float = 32.0

    @classmethod
    def from_configuration(cls) -> MatchingParameters:
        values = load_configuration("matching")
        operation = values["operation_matching"]
        return cls(
            minimum_iou=float(operation["minimum_iou"]),
            class_mismatch_penalty=float(operation["class_mismatch_penalty"]),
            unmatched_cost=float(operation["unmatched_cost"]),
            keep_iou=float(operation["keep_iou"]),
            quality_minimum_iou=float(values["quality_matching"]["minimum_iou"]),
            small_box_short_side_pixels=float(values["small_box_short_side_pixels"]),
        )


@dataclass(frozen=True)
class OperationResult:
    n_add: int
    n_delete: int
    n_resize: int
    n_relabel: int
    n_keep: int
    prediction_operations: tuple[str, ...]  # per prediction
    matched_ground_truth: tuple[int | None, ...]  # per prediction
    added_ground_truth: tuple[int, ...]  # GT indices needing ADD
    small_box_pixel_deviation_mean: float | None  # matched pairs whose GT is small

    @property
    def total_operations(self) -> int:
        return self.n_add + self.n_delete + self.n_resize + self.n_relabel

    @property
    def bad(self) -> bool:
        return self.total_operations > 0


@dataclass(frozen=True)
class QualityResult:
    quality: float
    precision_50: float
    recall_50: float
    f1_50: float
    matched_iou_mean: float | None


def classify_operations(
    predicted_boxes,
    predicted_classes: Sequence[int],
    ground_truth_boxes,
    ground_truth_classes: Sequence[int],
    parameters: MatchingParameters,
) -> OperationResult:
    predicted, ground_truth = as_boxes(predicted_boxes), as_boxes(ground_truth_boxes)
    if len(predicted) != len(predicted_classes) or len(ground_truth) != len(ground_truth_classes):
        raise ValueError("box and class lengths differ")
    iou = pairwise_iou(predicted, ground_truth)
    assignment = assign_with_dummies(
        iou,
        predicted_classes,
        ground_truth_classes,
        parameters.minimum_iou,
        parameters.class_mismatch_penalty,
        parameters.unmatched_cost,
    )
    operations = [OPERATION_DELETE] * len(predicted)
    matched: list[int | None] = [None] * len(predicted)
    n_resize = n_relabel = n_keep = 0
    small_deviations = []
    for prediction_index, ground_truth_index in assignment.pairs:
        matched[prediction_index] = ground_truth_index
        needs_resize = iou[prediction_index, ground_truth_index] < parameters.keep_iou
        needs_relabel = (
            predicted_classes[prediction_index] != ground_truth_classes[ground_truth_index]
        )
        n_resize += needs_resize
        n_relabel += needs_relabel
        if needs_resize and needs_relabel:
            operations[prediction_index] = OPERATION_RESIZE_RELABEL
        elif needs_resize:
            operations[prediction_index] = OPERATION_RESIZE
        elif needs_relabel:
            operations[prediction_index] = OPERATION_RELABEL
        else:
            operations[prediction_index] = OPERATION_KEEP
            n_keep += 1
        ground_truth_box = ground_truth[ground_truth_index]
        short_side = min(
            ground_truth_box[2] - ground_truth_box[0], ground_truth_box[3] - ground_truth_box[1]
        )
        if short_side < parameters.small_box_short_side_pixels:
            small_deviations.append(
                float(np.abs(predicted[prediction_index] - ground_truth_box).mean())
            )
    result = OperationResult(
        n_add=len(assignment.unmatched_ground_truth),
        n_delete=len(assignment.unmatched_predictions),
        n_resize=int(n_resize),
        n_relabel=int(n_relabel),
        n_keep=n_keep,
        prediction_operations=tuple(operations),
        matched_ground_truth=tuple(matched),
        added_ground_truth=assignment.unmatched_ground_truth,
        small_box_pixel_deviation_mean=(
            float(np.mean(small_deviations)) if small_deviations else None
        ),
    )
    if len(ground_truth) != len(predicted) - result.n_delete + result.n_add:
        raise AssertionError("N_GT = N_pred - N_delete + N_add violated")
    return result


def quality_score(
    predicted_boxes,
    predicted_classes: Sequence[int],
    ground_truth_boxes,
    ground_truth_classes: Sequence[int],
    parameters: MatchingParameters,
) -> QualityResult:
    """Q = 2 * sum IoU over M_correct / (|P| + |G|); Q = 1 if both empty, 0 if one is."""
    predicted, ground_truth = as_boxes(predicted_boxes), as_boxes(ground_truth_boxes)
    prediction_count, ground_truth_count = len(predicted), len(ground_truth)
    if prediction_count == 0 and ground_truth_count == 0:
        return QualityResult(1.0, 1.0, 1.0, 1.0, None)
    if prediction_count == 0 or ground_truth_count == 0:
        return QualityResult(
            0.0,
            0.0 if prediction_count else 1.0,
            0.0 if ground_truth_count else 1.0,
            0.0,
            None,
        )
    iou = pairwise_iou(predicted, ground_truth)
    assignment = assign_with_dummies(
        iou,
        predicted_classes,
        ground_truth_classes,
        parameters.quality_minimum_iou,
        class_mismatch_penalty=0.0,
        unmatched_cost=1.0,
        require_same_class=True,
    )
    matched_ious = np.array([iou[row, column] for row, column in assignment.pairs])
    correct_count = len(matched_ious)
    precision = correct_count / prediction_count
    recall = correct_count / ground_truth_count
    f1 = 2 * correct_count / (prediction_count + ground_truth_count)
    return QualityResult(
        quality=float(2 * matched_ious.sum() / (prediction_count + ground_truth_count)),
        precision_50=precision,
        recall_50=recall,
        f1_50=f1,
        matched_iou_mean=float(matched_ious.mean()) if correct_count else None,
    )
