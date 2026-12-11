"""Retake effort index and severity taxonomy (simulator/effort.py, matching/taxonomy.py)."""

import numpy as np
import pytest

from alce.data.schema import CLASS_ID_BY_NAME
from alce.matching.taxonomy import (
    ErrorSeverityWeights,
    MatchingParameters,
    SevereErrorParameters,
    classify_operations,
    classify_severe_errors,
    weigh_errors,
)
from alce.simulator.cost import load_cost_profile
from alce.simulator.effort import (
    EffortParameters,
    effort_index,
    effort_level,
    predicted_effort_level,
    tune_effort_level_cuts,
)
from alce.simulator.targets import build_image_targets

CAR = CLASS_ID_BY_NAME["car"]
TRUCK = CLASS_ID_BY_NAME["truck"]
BICYCLE = CLASS_ID_BY_NAME["bicycle"]
MOTORCYCLE = CLASS_ID_BY_NAME["motorcycle"]
PEDESTRIAN = CLASS_ID_BY_NAME["pedestrian"]
RIDER = CLASS_ID_BY_NAME["rider"]
BASE = load_cost_profile("base_v1")
SEVERE = SevereErrorParameters.from_configuration()
WEIGHTS = ErrorSeverityWeights.from_configuration()
EFFORT = EffortParameters.from_configuration()
LITERATURE = EFFORT.profile


def row_of_boxes(count: int, size: float = 50.0, gap: float = 60.0) -> np.ndarray:
    """`count` non-overlapping size x size boxes (2500 px^2 >= the 1024 px^2 that matters)."""
    columns = 20
    return np.array(
        [
            [
                (index % columns) * gap,
                (index // columns) * gap,
                (index % columns) * gap + size,
                (index // columns) * gap + size,
            ]
            for index in range(count)
        ],
        dtype=np.float64,
    )


def targets(predicted, predicted_classes, ground_truth, ground_truth_classes, hidden=None):
    return build_image_targets(
        predicted,
        predicted_classes,
        ground_truth,
        ground_truth_classes,
        MatchingParameters.from_configuration(),
        BASE,
        SEVERE,
        hidden,
        WEIGHTS,
        EFFORT,
    )


def test_configured_profile_matches_the_cited_constants():
    assert LITERATURE.name == "literature_v2"
    assert (LITERATURE.scan, LITERATURE.verify, LITERATURE.add) == (7.8, 1.6, 10.15)
    assert (EFFORT.low_maximum, EFFORT.medium_maximum) == (0.2, 0.5)
    assert MatchingParameters.from_configuration().keep_iou == 0.7


@pytest.mark.parametrize("object_count", [1, 4, 30])
def test_perfect_prelabel_has_zero_effort_whatever_the_object_count(object_count):
    boxes = row_of_boxes(object_count)
    classes = [CAR] * object_count
    target = targets(boxes, classes, boxes, classes)
    assert target["effort"] == 0.0 and target["effort_level"] == "Low"


@pytest.mark.parametrize(
    "ground_truth_classes", [[CAR] * 4, [PEDESTRIAN, CAR, TRUCK, BICYCLE], [RIDER] * 7]
)
def test_empty_prelabel_has_effort_one_whatever_the_weights(ground_truth_classes):
    ground_truth = row_of_boxes(len(ground_truth_classes))
    target = targets(np.zeros((0, 4)), [], ground_truth, ground_truth_classes)
    assert target["effort"] == pytest.approx(1.0) and target["effort_level"] == "High"
    assert target["recheck_seconds"] == LITERATURE.scan


def test_demo_cases_are_ordered_by_model_error_not_by_crowding():
    # A: 30 cars all correct; B: 4 objects all missed. The old C_c gave A 65 s > B 45 s.
    crowded = row_of_boxes(30)
    perfect_crowded = targets(crowded, [CAR] * 30, crowded, [CAR] * 30)
    sparse = row_of_boxes(4)
    all_missed = targets(np.zeros((0, 4)), [], sparse, [CAR] * 4)
    assert perfect_crowded["proxy_corr"] > all_missed["proxy_corr"]  # the old formula's flaw
    assert perfect_crowded["effort"] == 0.0 < all_missed["effort"] == pytest.approx(1.0)


def test_similar_class_confusion_is_minor_and_barely_moves_effort():
    # C: 30 cars, 3 boxed as truck -> E = 3 x 0.3 x 3.1 / (7.8 + 10.15 x 30)
    boxes = row_of_boxes(30)
    predicted_classes = [TRUCK] * 3 + [CAR] * 27
    target = targets(boxes, predicted_classes, boxes, [CAR] * 30)
    assert target["n_relabel"] == 3 and target["n_relabel_similar"] == 3
    assert target["n_severe"] == 0 and target["bad"] == 0 and target["bad_any"] == 1
    assert target["effort"] == pytest.approx(3 * 0.3 * 3.1 / (7.8 + 10.15 * 30))
    assert target["effort_level"] == "Low"


def test_bicycle_motorcycle_is_similar_but_pedestrian_car_is_not():
    assert SEVERE.similar_classes(BICYCLE, MOTORCYCLE)
    assert SEVERE.similar_classes(CAR, TRUCK)
    assert not SEVERE.similar_classes(CAR, CAR)
    assert not SEVERE.similar_classes(PEDESTRIAN, RIDER)
    assert not SEVERE.similar_classes(PEDESTRIAN, CAR)
    boxes = row_of_boxes(1)
    target = targets(boxes, [CAR], boxes, [PEDESTRIAN])
    assert target["n_severe"] == 1 and target["critical_miss"] == 1
    assert target["n_relabel_similar"] == 0


def test_missed_pedestrians_in_a_crowded_scene_are_at_least_medium():
    # D: 27 correct cars + 3 missed pedestrians -> E = 3 x 1.5 x 10.15 / (7.8 + 10.15 x 31.5)
    ground_truth = row_of_boxes(30)
    ground_truth_classes = [CAR] * 27 + [PEDESTRIAN] * 3
    target = targets(ground_truth[:27], [CAR] * 27, ground_truth, ground_truth_classes)
    expected = 3 * 1.5 * 10.15 / (7.8 + 10.15 * 31.5)
    assert target["effort"] == pytest.approx(expected) and expected < EFFORT.low_maximum
    assert target["critical_miss"] == 1 and target["effort_level"] == "Medium"


def test_hidden_car_miss_is_minor_but_hidden_pedestrian_miss_is_not():
    ground_truth = row_of_boxes(2)
    for classes, severe_count in (([CAR, CAR], 0), ([PEDESTRIAN, CAR], 1)):
        target = targets(ground_truth[1:], [CAR], ground_truth, classes, hidden=[True, False])
        assert target["n_add"] == 1 and target["n_severe"] == severe_count
    hidden_car = targets(ground_truth[1:], [CAR], ground_truth, [CAR, CAR], [True, False])
    visible_car = targets(ground_truth[1:], [CAR], ground_truth, [CAR, CAR], [False, False])
    assert hidden_car["effort"] < visible_car["effort"]


def test_effort_rises_monotonically_as_boxes_are_deleted():
    boxes = row_of_boxes(30)
    efforts = [
        targets(boxes[kept:], [CAR] * (30 - kept), boxes, [CAR] * 30)["effort"]
        for kept in range(0, 31, 3)
    ]
    assert all(later > earlier for earlier, later in zip(efforts, efforts[1:], strict=False))
    assert efforts[0] == 0.0 and efforts[-1] == pytest.approx(1.0)


def test_slight_resize_is_minor_and_gross_resize_is_severe():
    ground_truth = row_of_boxes(1, size=100)
    operations_parameters = MatchingParameters.from_configuration()
    for shift, expected_weight in ((25, WEIGHTS.minor), (40, WEIGHTS.severe)):  # IoU 0.6, 0.43
        predicted = ground_truth + np.array([shift, 0, shift, 0])
        operations = classify_operations(
            predicted, [CAR], ground_truth, [CAR], operations_parameters
        )
        weighted = weigh_errors(predicted, [CAR], ground_truth, [CAR], operations, SEVERE, WEIGHTS)
        severe = classify_severe_errors(predicted, [CAR], ground_truth, [CAR], operations, SEVERE)
        assert operations.n_resize == 1
        assert weighted.weighted_resize == pytest.approx(expected_weight)
        assert severe.n_severe == int(expected_weight == WEIGHTS.severe)


def test_level_thresholds_are_inclusive_upper_bounds():
    levels = effort_level([0.0, 0.2, 0.2001, 0.5, 0.5001, 1.0], [0] * 6, EFFORT)
    assert list(levels) == ["Low", "Low", "Medium", "Medium", "High", "High"]
    assert list(effort_level([0.0, 0.9], [1, 1], EFFORT)) == ["Medium", "High"]


def test_effort_index_is_capped_and_rejects_bad_input():
    assert effort_index(100.0, 10.0, 50.0) == 1.0
    with pytest.raises(ValueError):
        effort_index(1.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        effort_level([1.5], [0], EFFORT)


def test_invalid_severity_configuration_raises():
    with pytest.raises(ValueError, match="minor <= severe <= safety"):
        ErrorSeverityWeights(safety=1.0, severe=2.0, minor=0.3)
    with pytest.raises(ValueError, match="critical"):
        SevereErrorParameters(
            critical_class_ids=frozenset({PEDESTRIAN}),
            similar_class_groups=(frozenset({PEDESTRIAN, RIDER}),),
        )
    with pytest.raises(ValueError, match="thresholds"):
        EffortParameters(profile=LITERATURE, low_maximum=0.6, medium_maximum=0.5)


def test_relabel_sweep_reprices_only_relabel_and_keeps_the_reference_levels():
    import pandas as pd

    from alce.evaluation.sensitivity import relabel_effort_sweep, relabel_profiles

    boxes = row_of_boxes(10)
    all_relabeled = targets(boxes, [PEDESTRIAN] * 10, boxes, [CAR] * 10)  # cross-group, severe
    all_missed = targets(np.zeros((0, 4)), [], boxes, [CAR] * 10)
    perfect = targets(boxes, [CAR] * 10, boxes, [CAR] * 10)
    frame = pd.DataFrame([all_relabeled, all_missed, perfect])
    assert all_relabeled["weighted_relabel"] == pytest.approx(10.0)
    # every box has the wrong class: relabel seconds plus one whole-image recheck, Medium
    assert all_relabeled["effort"] == pytest.approx((31.0 + 7.8) / (7.8 + 101.5))
    assert all_relabeled["effort_level"] == "Medium"

    sweep = relabel_effort_sweep(frame, EFFORT, [2.0, LITERATURE.relabel, 5.2, 6.0])
    reference = sweep.set_index("relabel_seconds").loc[LITERATURE.relabel]
    assert reference["level_changed_share"] == 0.0
    assert reference["effort_mean"] == pytest.approx(frame["effort"].mean())
    assert sweep["effort_mean"].is_monotonic_increasing
    assert sweep["images_with_relabel"].eq(1).all()
    # only the relabeled image moves: Medium at 2.0 and 3.1 s, High from 5.2 s
    assert sweep["share_low"].tolist() == pytest.approx([1 / 3] * 4)
    assert sweep["share_high"].tolist() == pytest.approx([1 / 3, 1 / 3, 2 / 3, 2 / 3])

    profiles = relabel_profiles(BASE, [2.0, 5.2])
    assert [profile.relabel for profile in profiles] == [2.0, 5.2]
    assert profiles[1].add == BASE.add and profiles[1].verify == BASE.verify


def test_mostly_wrong_classes_trigger_a_whole_image_recheck():
    boxes = row_of_boxes(3)
    scratch = 7.8 + 10.15 * 3
    all_relabeled = targets(boxes, [PEDESTRIAN] * 3, boxes, [CAR] * 3)
    assert all_relabeled["recheck_seconds"] == pytest.approx(7.8)
    assert all_relabeled["effort"] == pytest.approx((3 * 3.1 + 7.8) / scratch)
    assert all_relabeled["effort_level"] == "Medium"
    # one wrong class in three (33 % <= 50 %): no recheck
    one_relabeled = targets(boxes, [PEDESTRIAN, CAR, CAR], boxes, [CAR] * 3)
    assert one_relabeled["recheck_seconds"] == 0.0
    # similar-class confusions (car -> truck) never trigger the recheck
    similar = targets(boxes, [TRUCK] * 3, boxes, [CAR] * 3)
    assert similar["recheck_seconds"] == 0.0
    assert similar["effort"] == pytest.approx(3 * 0.3 * 3.1 / scratch)


def test_recheck_fractions_are_validated_and_vectorised():
    from dataclasses import replace

    from alce.simulator.effort import recheck_seconds

    with pytest.raises(ValueError):
        replace(EFFORT, recheck_relabel_fraction=1.5)
    with pytest.raises(ValueError):
        replace(EFFORT, recheck_relabel_minimum_objects=0)
    seconds = recheck_seconds(EFFORT, [0, 3, 0, 0, 0], [4, 4, 4, 0, 2], [3, 0, 2, 0, 2])
    assert seconds.tolist() == pytest.approx([7.8, 7.8, 0.0, 0.0, 0.0])


def test_relabel_recheck_needs_at_least_three_objects():
    one = row_of_boxes(1)
    single = targets(one, [PEDESTRIAN], one, [CAR])
    assert single["recheck_seconds"] == 0.0
    assert single["effort"] == pytest.approx(3.1 / (7.8 + 10.15))
    assert single["effort_level"] == "Low"
    two = row_of_boxes(2)
    assert targets(two, [PEDESTRIAN] * 2, two, [CAR] * 2)["recheck_seconds"] == 0.0
    # a single missed object still triggers the missing-object recheck (E = 1)
    assert targets(np.zeros((0, 4)), [], one, [CAR])["recheck_seconds"] == pytest.approx(7.8)
    # a person boxed as a car is a critical miss: Medium even without the recheck
    assert targets(one, [CAR], one, [PEDESTRIAN])["effort_level"] == "Medium"


def test_predicted_level_lifts_on_probable_or_unknown_critical_miss():
    parameters = EffortParameters(profile=load_cost_profile("literature_v2"))
    levels = predicted_effort_level(
        [0.05, 0.05, 0.05, 0.6, 1.3], [0.05, 0.5, np.nan, 0.0, 0.0], parameters, 0.10
    )
    assert levels.tolist() == ["Low", "Medium", "Medium", "High", "High"]
    with pytest.raises(ValueError):
        predicted_effort_level([0.1], [0.0], parameters, 1.5)
    with pytest.raises(ValueError):
        predicted_effort_level([np.nan], [0.0], parameters, 0.1)


def test_effort_level_metrics_separate_under_and_over_estimates():
    from alce.evaluation.metrics import effort_level_metrics

    metrics = effort_level_metrics(
        ["Low", "Medium", "High", "High"], ["Low", "Low", "High", "Medium"]
    )
    assert metrics["accuracy"] == 0.5
    assert metrics["underestimate_rate"] == 0.5
    assert metrics["overestimate_rate"] == 0.0
    assert metrics["confusion_matrix"][2] == [0, 1, 1]
    assert metrics["quadratic_kappa"] is not None
    with pytest.raises(ValueError):
        effort_level_metrics(["Low"], ["EASY"])


def test_decision_cuts_move_shrunk_predictions_out_of_medium():
    parameters = EffortParameters(profile=load_cost_profile("literature_v2"))
    # a regression squeezed the true 0.05 / 0.35 / 0.8 into 0.24 / 0.33 / 0.45
    observed = ["Low"] * 4 + ["Medium"] * 4 + ["High"] * 4
    predicted = [0.23, 0.24, 0.25, 0.24, 0.32, 0.33, 0.34, 0.33, 0.44, 0.45, 0.46, 0.45]
    no_miss = np.zeros(len(observed))
    with_definition_cuts = predicted_effort_level(predicted, no_miss, parameters, 0.1)
    assert set(with_definition_cuts) == {"Medium"}
    best = tune_effort_level_cuts(
        observed, predicted, no_miss, parameters, 0.1, [0.2, 0.26, 0.3], [0.35, 0.4, 0.5]
    )
    assert (best["low_maximum"], best["medium_maximum"]) == (0.26, 0.35)  # ties: lowest
    assert best["quadratic_weighted_kappa"] == pytest.approx(1.0)
    tuned = predicted_effort_level(predicted, no_miss, parameters, 0.1, (0.26, 0.35))
    assert tuned.tolist() == observed
    with pytest.raises(ValueError):
        tune_effort_level_cuts(observed, predicted, no_miss, parameters, 0.1, [0.5], [0.4])
