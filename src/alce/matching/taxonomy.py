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
from alce.data.schema import CLASS_ID_BY_NAME, CRITICAL_CLASSES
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
    keep_iou: float = 0.7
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
    predicted_classes, ground_truth_classes = (
        np.asarray(predicted_classes),
        np.asarray(ground_truth_classes),
    )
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


BAD_DEFINITIONS = ("any", "severe", "severe_or_effort", "severe_or_critical")


@dataclass(frozen=True)
class SevereErrorParameters:
    """Which errors are severe (plan decision 2026-12-08, retake revision).

    An object matters when its box area is at least `minimum_area_pixels`, or, for a critical
    class (pedestrian, rider), at least `critical_minimum_area_pixels`. A non-critical object
    that is occluded or truncated in GT does not matter (retake: hidden objects are minor
    errors); pedestrians and riders matter whatever their occlusion. Severe errors:
    a missed object that matters (ADD), a false box that would matter (DELETE, judged on the
    predicted box and class), a wrong class on an object that matters (RELABEL) unless both
    classes share a `similar_class_groups` group (car -> truck), and a box that matters matched
    below `gross_localization_iou` (RESIZE). Everything else is minor.
    """

    minimum_area_pixels: float = 1024.0
    critical_minimum_area_pixels: float = 256.0
    gross_localization_iou: float = 0.5
    critical_class_ids: frozenset[int] = frozenset()
    bad_definition: str = "severe"
    similar_class_groups: tuple[frozenset[int], ...] = ()

    def __post_init__(self):
        if self.bad_definition not in BAD_DEFINITIONS:
            raise ValueError(f"bad_definition must be one of {BAD_DEFINITIONS}")
        seen: set[int] = set()
        for group in self.similar_class_groups:
            if seen & group:
                raise ValueError("a class may belong to at most one similar class group")
            if group & self.critical_class_ids:
                raise ValueError("critical classes cannot be in a similar class group")
            seen |= group

    @classmethod
    def from_configuration(cls) -> SevereErrorParameters:
        values = load_configuration("matching")
        severe = values["severe_error"]
        return cls(
            minimum_area_pixels=float(severe["minimum_area_pixels"]),
            critical_minimum_area_pixels=float(severe["critical_minimum_area_pixels"]),
            gross_localization_iou=float(severe["gross_localization_iou"]),
            critical_class_ids=frozenset(CLASS_ID_BY_NAME[name] for name in CRITICAL_CLASSES),
            bad_definition=str(values["bad_definition"]),
            similar_class_groups=tuple(
                frozenset(CLASS_ID_BY_NAME[name] for name in group)
                for group in severe.get("similar_class_groups", [])
            ),
        )

    def is_critical(self, class_ids: Sequence[int]) -> np.ndarray:
        return np.array([int(class_id) in self.critical_class_ids for class_id in class_ids])

    def similar_classes(self, first_class_id: int, second_class_id: int) -> bool:
        """True for two different classes of one group (a minor, similar-class RELABEL)."""
        if int(first_class_id) == int(second_class_id):
            return False
        return any(
            int(first_class_id) in group and int(second_class_id) in group
            for group in self.similar_class_groups
        )

    def large_enough(self, boxes: np.ndarray, class_ids: Sequence[int]) -> np.ndarray:
        boxes = as_boxes(boxes)
        if not len(boxes):
            return np.zeros(0, dtype=bool)
        area = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0)
        minimum = np.where(
            self.is_critical(class_ids), self.critical_minimum_area_pixels, self.minimum_area_pixels
        ).astype(np.float64)
        return area >= minimum

    def matters(
        self, boxes: np.ndarray, class_ids: Sequence[int], hidden: Sequence[bool] | None = None
    ) -> np.ndarray:
        """Large enough, and for non-critical classes not hidden (occluded or truncated GT)."""
        large = self.large_enough(boxes, class_ids)
        if hidden is None or not len(large):
            return large
        hidden = np.asarray(hidden, dtype=bool)
        if len(hidden) != len(large):
            raise ValueError("hidden flags and boxes differ in length")
        return large & (self.is_critical(class_ids) | ~hidden)


@dataclass(frozen=True)
class SevereErrorResult:
    n_severe: int
    # a pedestrian / rider that matters is not boxed as a person: missed (ADD), matched to a
    # box of a non-critical class, or matched below gross_localization_iou. pedestrian <-> rider
    # confusion is a severe RELABEL but not a critical miss (the person is still boxed).
    critical_miss: bool
    prediction_correct: tuple[bool, ...]  # matched, same class, IoU >= gross_localization_iou


def classify_severe_errors(
    predicted_boxes,
    predicted_classes: Sequence[int],
    ground_truth_boxes,
    ground_truth_classes: Sequence[int],
    operations: OperationResult,
    parameters: SevereErrorParameters,
    ground_truth_hidden: Sequence[bool] | None = None,
) -> SevereErrorResult:
    """Severe errors among the operations of `classify_operations` (same matching).

    `ground_truth_hidden`: per GT box, occluded or truncated (BDD attributes); None = none."""
    predicted, ground_truth = as_boxes(predicted_boxes), as_boxes(ground_truth_boxes)
    predicted_classes, ground_truth_classes = (
        np.asarray(predicted_classes),
        np.asarray(ground_truth_classes),
    )
    ground_truth_matters = parameters.matters(
        ground_truth, ground_truth_classes, ground_truth_hidden
    )
    predicted_matters = parameters.matters(predicted, predicted_classes)
    severe_count = 0
    critical_miss = False
    for ground_truth_index in operations.added_ground_truth:
        if ground_truth_matters[ground_truth_index]:
            severe_count += 1
            if int(ground_truth_classes[ground_truth_index]) in parameters.critical_class_ids:
                critical_miss = True
    correct = []
    for prediction_index, ground_truth_index in enumerate(operations.matched_ground_truth):
        if ground_truth_index is None:
            severe_count += int(predicted_matters[prediction_index])
            correct.append(False)
            continue
        iou = float(
            pairwise_iou(
                predicted[prediction_index : prediction_index + 1],
                ground_truth[ground_truth_index : ground_truth_index + 1],
            )[0, 0]
        )
        same_class = predicted_classes[prediction_index] == ground_truth_classes[ground_truth_index]
        similar_class = parameters.similar_classes(
            predicted_classes[prediction_index], ground_truth_classes[ground_truth_index]
        )
        gross = iou < parameters.gross_localization_iou
        if ground_truth_matters[ground_truth_index]:
            severe_count += int(not same_class and not similar_class) + int(gross)
            critical_ground_truth = (
                int(ground_truth_classes[ground_truth_index]) in parameters.critical_class_ids
            )
            boxed_as_person = (
                int(predicted_classes[prediction_index]) in parameters.critical_class_ids
            )
            if critical_ground_truth and (gross or not boxed_as_person):
                critical_miss = True
        correct.append(bool(same_class and not gross))
    return SevereErrorResult(severe_count, critical_miss, tuple(correct))


@dataclass(frozen=True)
class ErrorSeverityWeights:
    """Weight of one error in the effort index (configs/matching.yaml error_severity_weights).

    Design assumptions: the literature orders the errors (a missed person is worst, a
    similar-class confusion mildest) but gives no values, so sensitivity runs vary them."""

    safety: float = 1.5
    severe: float = 1.0
    minor: float = 0.3

    def __post_init__(self):
        values = (self.safety, self.severe, self.minor)
        if not all(np.isfinite(value) and value > 0 for value in values):
            raise ValueError("severity weights must be finite and positive")
        if not self.minor <= self.severe <= self.safety:
            raise ValueError("severity weights must satisfy minor <= severe <= safety")

    @classmethod
    def from_configuration(cls) -> ErrorSeverityWeights:
        values = load_configuration("matching")["error_severity_weights"]
        return cls(
            safety=float(values["safety"]),
            severe=float(values["severe"]),
            minor=float(values["minor"]),
        )

    def object_weights(
        self,
        boxes,
        class_ids: Sequence[int],
        parameters: SevereErrorParameters,
        hidden: Sequence[bool] | None = None,
    ) -> np.ndarray:
        """safety for a pedestrian / rider that matters, severe for another object that
        matters, minor for everything else (small, or a hidden non-critical object)."""
        matters = parameters.matters(boxes, class_ids, hidden)
        critical = parameters.is_critical(class_ids) if len(matters) else matters
        return np.where(matters, np.where(critical, self.safety, self.severe), self.minor).astype(
            np.float64
        )


@dataclass(frozen=True)
class WeightedErrors:
    """Severity-weighted operation counts of one image (same matching as the operations)."""

    weighted_add: float
    weighted_delete: float
    weighted_resize: float
    weighted_relabel: float
    weighted_ground_truth: float  # sum of the weights of every GT object (effort denominator)
    n_relabel_similar: int  # RELABEL inside one similar class group (car -> truck)


def weigh_errors(
    predicted_boxes,
    predicted_classes: Sequence[int],
    ground_truth_boxes,
    ground_truth_classes: Sequence[int],
    operations: OperationResult,
    parameters: SevereErrorParameters,
    weights: ErrorSeverityWeights,
    ground_truth_hidden: Sequence[bool] | None = None,
) -> WeightedErrors:
    """Weight every ADD / DELETE / RESIZE / RELABEL of `classify_operations`.

    ADD: weight of the missed GT object. DELETE: weight of the false box (judged on its own
    box and class). RELABEL: minor inside a similar class group, else the GT object weight.
    RESIZE: minor when IoU >= gross_localization_iou (a slight shift), else the GT weight."""
    predicted, ground_truth = as_boxes(predicted_boxes), as_boxes(ground_truth_boxes)
    predicted_classes = np.asarray(predicted_classes)
    ground_truth_classes = np.asarray(ground_truth_classes)
    ground_truth_weights = weights.object_weights(
        ground_truth, ground_truth_classes, parameters, ground_truth_hidden
    )
    predicted_weights = weights.object_weights(predicted, predicted_classes, parameters)
    weighted_add = float(
        sum(ground_truth_weights[index] for index in operations.added_ground_truth)
    )
    weighted_delete = weighted_resize = weighted_relabel = 0.0
    relabel_similar_count = 0
    for prediction_index, ground_truth_index in enumerate(operations.matched_ground_truth):
        if ground_truth_index is None:
            weighted_delete += predicted_weights[prediction_index]
            continue
        operation = operations.prediction_operations[prediction_index]
        object_weight = ground_truth_weights[ground_truth_index]
        if operation in (OPERATION_RESIZE, OPERATION_RESIZE_RELABEL):
            iou = float(
                pairwise_iou(
                    predicted[prediction_index : prediction_index + 1],
                    ground_truth[ground_truth_index : ground_truth_index + 1],
                )[0, 0]
            )
            gross = iou < parameters.gross_localization_iou
            weighted_resize += object_weight if gross else weights.minor
        if operation in (OPERATION_RELABEL, OPERATION_RESIZE_RELABEL):
            similar = parameters.similar_classes(
                predicted_classes[prediction_index], ground_truth_classes[ground_truth_index]
            )
            relabel_similar_count += int(similar)
            weighted_relabel += weights.minor if similar else object_weight
    return WeightedErrors(
        weighted_add=weighted_add,
        weighted_delete=float(weighted_delete),
        weighted_resize=float(weighted_resize),
        weighted_relabel=float(weighted_relabel),
        weighted_ground_truth=float(ground_truth_weights.sum()),
        n_relabel_similar=relabel_similar_count,
    )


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
