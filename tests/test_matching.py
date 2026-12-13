"""Matching, taxonomy and quality score: the edge cases listed in PROJECT_PLAN §4.5."""

import numpy as np
import pytest

from alce.matching.hungarian import assign_with_dummies
from alce.matching.iou import pairwise_iou
from alce.matching.taxonomy import (
    OPERATION_DELETE,
    OPERATION_KEEP,
    OPERATION_RELABEL,
    OPERATION_RESIZE,
    OPERATION_RESIZE_RELABEL,
    MatchingParameters,
    SevereErrorParameters,
    classify_operations,
    classify_severe_errors,
    quality_score,
)

PARAMETERS = MatchingParameters()
SEVERE = SevereErrorParameters(critical_class_ids=frozenset({0, 1}))
CAR, TRUCK, PEDESTRIAN = 2, 3, 0


def operations(predicted, predicted_classes, ground_truth, ground_truth_classes):
    return classify_operations(
        np.array(predicted, float), predicted_classes, np.array(ground_truth, float),
        ground_truth_classes, PARAMETERS,
    )  # fmt: skip


def test_iou_basic_values():
    iou = pairwise_iou([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(50 / 150)
    assert iou[0, 2] == 0.0


def test_zero_area_box_has_zero_iou():
    assert pairwise_iou([[5, 5, 5, 9]], [[0, 0, 10, 10]])[0, 0] == 0.0


def test_both_empty():
    result = operations(np.zeros((0, 4)), [], np.zeros((0, 4)), [])
    assert (result.n_add, result.n_delete, result.bad) == (0, 0, False)
    assert quality_score(np.zeros((0, 4)), [], np.zeros((0, 4)), [], PARAMETERS).quality == 1.0


def test_no_predictions_means_all_add():
    result = operations(np.zeros((0, 4)), [], [[0, 0, 10, 10], [20, 20, 40, 40]], [CAR, CAR])
    assert result.n_add == 2 and result.n_delete == 0 and result.bad
    assert quality_score(np.zeros((0, 4)), [], [[0, 0, 10, 10]], [CAR], PARAMETERS).quality == 0


def test_no_ground_truth_means_all_delete():
    result = operations([[0, 0, 10, 10]], [CAR], np.zeros((0, 4)), [])
    assert result.n_delete == 1 and result.prediction_operations == (OPERATION_DELETE,)


def test_perfect_match_is_keep_and_quality_one():
    boxes = [[0, 0, 100, 50], [200, 200, 260, 300]]
    result = operations(boxes, [CAR, PEDESTRIAN], boxes, [CAR, PEDESTRIAN])
    assert result.n_keep == 2 and not result.bad
    assert quality_score(
        boxes, [CAR, PEDESTRIAN], boxes, [CAR, PEDESTRIAN], PARAMETERS
    ).quality == (pytest.approx(1.0))


def test_duplicate_prediction_is_one_delete():
    result = operations([[0, 0, 100, 100], [2, 2, 100, 100]], [CAR, CAR], [[0, 0, 100, 100]], [CAR])
    assert result.n_delete == 1 and result.n_keep == 1 and result.n_add == 0


def test_wrong_class_is_relabel_not_add_and_delete():
    result = operations([[0, 0, 100, 100]], [TRUCK], [[0, 0, 100, 100]], [CAR])
    assert (result.n_relabel, result.n_add, result.n_delete) == (1, 0, 0)
    assert result.prediction_operations == (OPERATION_RELABEL,)


def test_shifted_box_is_resize():
    result = operations([[25, 0, 125, 100]], [CAR], [[0, 0, 100, 100]], [CAR])  # IoU 0.6
    assert result.n_resize == 1 and result.prediction_operations == (OPERATION_RESIZE,)


def test_slight_shift_within_human_agreement_is_keep():
    # IoU 0.82: inside normal disagreement between annotators (~0.88), not a RESIZE since the
    # retake lowered keep_iou from 0.85 to 0.7
    result = operations([[10, 0, 110, 100]], [CAR], [[0, 0, 100, 100]], [CAR])
    assert result.n_resize == 0 and result.prediction_operations == (OPERATION_KEEP,)


def test_shift_and_wrong_class_together():
    result = operations([[25, 0, 125, 100]], [TRUCK], [[0, 0, 100, 100]], [CAR])
    assert result.n_resize == 1 and result.n_relabel == 1
    assert result.prediction_operations == (OPERATION_RESIZE_RELABEL,)


def test_iou_below_minimum_is_add_plus_delete():
    result = operations([[85, 0, 185, 100]], [CAR], [[0, 0, 100, 100]], [CAR])  # IoU ~ 0.08
    assert (result.n_add, result.n_delete, result.n_resize) == (1, 1, 0)


def test_small_box_records_pixel_deviation():
    result = operations([[1, 1, 11, 11]], [CAR], [[0, 0, 10, 10]], [CAR])
    assert result.small_box_pixel_deviation_mean == pytest.approx(1.0)


def test_class_penalty_prefers_same_class_pair():
    # prediction 0 overlaps both GT nearly equally; the car GT should go to the car prediction
    predicted = [[0, 0, 100, 100], [0, 0, 98, 100]]
    ground_truth = [[0, 0, 99, 100], [1, 0, 100, 100]]
    result = operations(predicted, [CAR, TRUCK], ground_truth, [TRUCK, CAR])
    assert result.n_relabel == 0


def test_result_does_not_depend_on_input_order():
    random_generator = np.random.default_rng(0)
    ground_truth = random_generator.uniform(0, 500, size=(12, 2))
    ground_truth = np.hstack(
        [ground_truth, ground_truth + random_generator.uniform(10, 80, (12, 2))]
    )
    predicted = ground_truth + random_generator.normal(0, 6, size=ground_truth.shape)
    predicted = np.vstack([predicted[:9], [[600, 600, 650, 650]]])
    predicted_classes = [CAR] * 9 + [TRUCK]
    ground_truth_classes = [CAR] * 12
    first = operations(predicted, predicted_classes, ground_truth, ground_truth_classes)
    order = random_generator.permutation(len(predicted))
    ground_truth_order = random_generator.permutation(len(ground_truth))
    second = operations(
        predicted[order], [predicted_classes[index] for index in order],
        ground_truth[ground_truth_order], [ground_truth_classes[i] for i in ground_truth_order],
    )  # fmt: skip
    for name in ("n_add", "n_delete", "n_resize", "n_relabel", "n_keep"):
        assert getattr(first, name) == getattr(second, name)


@pytest.mark.parametrize("seed", range(20))
def test_ground_truth_count_identity_holds(seed):
    random_generator = np.random.default_rng(seed)
    count_ground_truth = random_generator.integers(0, 15)
    count_predicted = random_generator.integers(0, 15)
    corners = random_generator.uniform(0, 400, size=(count_ground_truth + count_predicted, 2))
    sizes = random_generator.uniform(5, 120, size=corners.shape)
    boxes = np.hstack([corners, corners + sizes])
    result = operations(
        boxes[:count_predicted], random_generator.integers(0, 10, count_predicted).tolist(),
        boxes[count_predicted:], random_generator.integers(0, 10, count_ground_truth).tolist(),
    )  # fmt: skip
    assert count_ground_truth == count_predicted - result.n_delete + result.n_add
    matched = count_predicted - result.n_delete
    assert result.n_resize <= matched and result.n_relabel <= matched  # may share one box
    assert result.n_keep <= matched


def test_dummy_assignment_never_uses_forbidden_pair():
    iou = np.array([[0.1, 0.9], [0.15, 0.0]])
    assignment = assign_with_dummies(iou, [CAR, CAR], [CAR, CAR], 0.2, 0.1, 0.5)
    assert assignment.pairs == ((0, 1),)
    assert assignment.unmatched_predictions == (1,)
    assert assignment.unmatched_ground_truth == (0,)


def test_too_small_unmatched_cost_is_rejected():
    with pytest.raises(ValueError, match="unmatched_cost"):
        assign_with_dummies(np.ones((1, 1)), [CAR], [CAR], 0.2, 0.1, 0.4)


def test_quality_score_formula():
    # one correct pair with IoU 0.5 (same class), one extra prediction, one missed GT
    predicted = [[0, 0, 100, 100], [500, 500, 520, 520]]
    ground_truth = [[0, 0, 100, 50], [300, 300, 340, 340]]
    result = quality_score(predicted, [CAR, CAR], ground_truth, [CAR, CAR], PARAMETERS)
    assert result.quality == pytest.approx(2 * 0.5 / 4)
    assert result.precision_50 == 0.5 and result.recall_50 == 0.5


def test_quality_requires_same_class():
    result = quality_score([[0, 0, 10, 10]], [TRUCK], [[0, 0, 10, 10]], [CAR], PARAMETERS)
    assert result.quality == 0.0


def test_keep_label_for_exact_box():
    result = operations([[0, 0, 50, 50]], [CAR], [[0, 0, 50, 50]], [CAR])
    assert result.prediction_operations == (OPERATION_KEEP,)


def severe(predicted, predicted_classes, ground_truth, ground_truth_classes):
    result = operations(predicted, predicted_classes, ground_truth, ground_truth_classes)
    return classify_severe_errors(
        np.array(predicted, float).reshape(-1, 4), predicted_classes,
        np.array(ground_truth, float).reshape(-1, 4), ground_truth_classes, result, SEVERE,
    )  # fmt: skip


def test_missed_objects_are_severe_only_when_they_matter():
    big_car, small_car = [0, 0, 40, 40], [100, 0, 120, 20]  # 1600 px and 400 px
    assert severe([], [], [big_car], [CAR]).n_severe == 1
    assert severe([], [], [small_car], [CAR]).n_severe == 0
    # a pedestrian matters from 256 px: 20 x 20 = 400 counts, 10 x 20 = 200 does not
    seen = severe([], [], [[0, 0, 20, 20]], [PEDESTRIAN])
    assert seen.n_severe == 1 and seen.critical_miss
    tiny = severe([], [], [[0, 0, 10, 20]], [PEDESTRIAN])
    assert tiny.n_severe == 0 and not tiny.critical_miss


def test_false_box_wrong_class_and_gross_shift():
    car = [0, 0, 40, 40]
    assert severe([car], [CAR], [], []).n_severe == 1  # false box that would matter
    relabeled = severe([car], [TRUCK], [car], [CAR])
    assert relabeled.n_severe == 1 and relabeled.prediction_correct == (False,)
    slightly_off = severe([[4, 0, 44, 40]], [CAR], [car], [CAR])  # IoU 0.82: minor RESIZE
    assert slightly_off.n_severe == 0 and slightly_off.prediction_correct == (True,)
    far_off = severe([[16, 0, 56, 40]], [CAR], [car], [CAR])  # IoU 0.43: severe
    assert far_off.n_severe == 1 and far_off.prediction_correct == (False,)


def test_bad_definition_is_checked():
    with pytest.raises(ValueError, match="bad_definition"):
        SevereErrorParameters(bad_definition="sometimes")


def test_pedestrian_boxed_as_another_class_or_far_off_is_a_critical_miss():
    person = [0, 0, 20, 40]  # 800 px: matters
    as_car = severe([person], [CAR], [person], [PEDESTRIAN])
    assert as_car.critical_miss and as_car.n_severe == 1  # RELABEL, not ADD, yet a miss
    far_off = severe([[12, 0, 32, 40]], [PEDESTRIAN], [person], [PEDESTRIAN])  # IoU 0.25
    assert far_off.critical_miss
    as_rider = severe([person], [1], [person], [PEDESTRIAN])  # rider: still boxed as a person
    assert not as_rider.critical_miss and as_rider.n_severe == 1
    slightly_off = severe([[2, 0, 22, 40]], [PEDESTRIAN], [person], [PEDESTRIAN])  # IoU 0.82
    assert not slightly_off.critical_miss and slightly_off.n_severe == 0
