"""Cost simulator, oracle and target table (PROJECT_PLAN §4.3-4.5)."""

import numpy as np
import pandas as pd
import pytest

from alce.data.schema import TARGETS_SCHEMA, check_table_schema
from alce.matching.taxonomy import MatchingParameters, SevereErrorParameters
from alce.simulator.cost import (
    CostProfile,
    correction_cost,
    evaluated_route_cost,
    load_cost_profile,
    manual_cost,
    oracle_route,
)
from alce.simulator.targets import build_image_targets, build_targets_table

BASE = load_cost_profile("base_v1")


def test_plan_worked_example():
    # GT 5, prediction 5, ADD = DELETE = RESIZE = RELABEL = 1 -> C_c = 33, C_m = 55
    assert correction_cost(BASE, 5, 1, 1, 1, 1) == pytest.approx(33.0)
    assert manual_cost(BASE, 5) == pytest.approx(55.0)


def test_real_valued_counts_are_not_rounded():
    assert correction_cost(BASE, 2, 0.4, 0.1, 0, 0) == pytest.approx(5 + 4 + 4 + 0.15)


def test_oracle_route_rules_and_tie():
    routes = oracle_route([False, True, True, True], [10, 5, 9, 7], [20, 9, 5, 7])
    assert routes.tolist() == ["ACCEPT", "CORRECTION", "MANUAL", "MANUAL"]  # tie -> MANUAL


def test_wrong_accept_pays_rework_unless_raw():
    routes = np.array(["ACCEPT", "ACCEPT", "CORRECTION", "MANUAL"], dtype=object)
    bad = [False, True, True, True]
    cost = evaluated_route_cost(
        routes, bad, [10, 30, 30, 30], [20, 25, 25, 25], false_acceptance_penalty=1.0
    )
    assert cost.tolist() == [0, 25, 30, 25]
    raw = evaluated_route_cost(routes, bad, [10, 30, 30, 30], [20, 25, 25, 25], with_rework=False)
    assert raw.tolist() == [0, 0, 30, 25]
    # the configured penalty (2.0) makes a wrong ACCEPT dearer than routing it right away
    penalized = evaluated_route_cost(routes, bad, [10, 30, 30, 30], [20, 25, 25, 25])
    assert penalized.tolist() == [0, 50, 30, 25]


def test_always_accept_no_longer_ties_the_oracle():
    bad = np.array([False, True, True])
    correction, manual = np.array([10.0, 30.0, 30.0]), np.array([20.0, 25.0, 40.0])
    oracle = evaluated_route_cost(oracle_route(bad, correction, manual), bad, correction, manual)
    always_accept = evaluated_route_cost(
        np.array(["ACCEPT"] * 3, dtype=object), bad, correction, manual
    )
    assert always_accept.sum() > oracle.sum()


def test_unknown_route_raises():
    with pytest.raises(ValueError):
        evaluated_route_cost(["SKIP"], [True], [1], [1])


def test_profile_requires_every_weight():
    with pytest.raises(ValueError, match="misses"):
        CostProfile.from_mapping("broken", {"scan": 1})


def test_image_targets_for_the_worked_example():
    ground_truth = np.array(
        [[0, 0, 50, 50], [100, 0, 150, 50], [200, 0, 250, 50], [300, 0, 350, 50], [0, 300, 50, 350]]
    )
    predicted = np.array(
        [
            [0, 0, 50, 50],
            [100, 0, 150, 50],
            [210, 0, 260, 50],
            [300, 0, 350, 50],
            [600, 600, 650, 650],
        ]
    )
    target = build_image_targets(
        predicted, [2, 2, 2, 3, 2], ground_truth, [2, 2, 2, 2, 0], MatchingParameters(), BASE
    )
    assert (target["n_add"], target["n_delete"], target["n_resize"], target["n_relabel"]) == (
        1, 1, 1, 1,
    )  # fmt: skip
    assert target["proxy_corr"] == pytest.approx(33.0)
    assert target["proxy_manual"] == pytest.approx(55.0)
    assert target["proxy_delta"] == pytest.approx(22.0)
    assert target["oracle_route"] == "CORRECTION" and target["bad"] == 1
    assert target["n_gt_critical"] == 1 and target["n_add_critical"] == 1
    # severe: missed pedestrian and false box (both 50 x 50); the RESIZE at IoU 0.67 is minor
    # (>= gross_localization_iou 0.5) and car -> truck is a minor similar-class RELABEL
    assert target["n_severe"] == 2 and target["critical_miss"] == 1 and target["bad_any"] == 1
    assert target["n_relabel_similar"] == 1
    # effort (literature_v2): ADD pedestrian 1.5 x 10.15 + DELETE car 1.0 x 2.6
    # + minor RESIZE 0.3 x 5.66 + minor RELABEL 0.3 x 3.1 = 20.453; no recheck (1 / 5 missed);
    # scratch = 7.8 + 10.15 x (4 x 1.0 + 1.5) = 63.625
    assert target["weighted_error_seconds"] == pytest.approx(20.453)
    assert target["recheck_seconds"] == 0.0
    assert target["scratch_seconds"] == pytest.approx(63.625)
    assert target["effort"] == pytest.approx(20.453 / 63.625)
    assert target["effort_level"] == "Medium"


def test_targets_table_includes_images_without_predictions():
    predictions = pd.DataFrame(
        {"image_id": ["a"], "x1": [0.0], "y1": [0.0], "x2": [10.0], "y2": [10.0], "class_id": [2]}
    )
    ground_truth = pd.DataFrame(
        {"image_id": ["a", "b"], "x1": [0.0, 5.0], "y1": [0.0, 5.0], "x2": [10.0, 9.0],
         "y2": [10.0, 9.0], "class_id": [2, 2]}
    )  # fmt: skip
    table = build_targets_table(
        ["a", "b", "c"], predictions, ground_truth, MatchingParameters(), BASE
    )
    check_table_schema(table, TARGETS_SCHEMA)
    frame = table.to_pandas().set_index("image_id")
    assert frame.loc["a", "oracle_route"] == "ACCEPT"
    # b misses its only object, a 4 x 4 box: neither severe nor a critical miss, so under
    # severe_or_critical it is a minor defect and not bad, although E = 1 (High)
    assert frame.loc["b", "n_add"] == 1 and frame.loc["b", "bad_any"] == 1
    assert frame.loc["b", "bad_severe"] == 0 and frame.loc["b", "effort_level"] == "High"
    assert frame.loc["b", "bad"] == 0
    effort_based = build_targets_table(
        ["b"], predictions, ground_truth, MatchingParameters(), BASE,
        SevereErrorParameters(bad_definition="severe_or_effort"),
    ).to_pandas()  # fmt: skip
    assert effort_based["bad"].iloc[0] == 1 and effort_based["oracle_route"].iloc[0] != "ACCEPT"
    assert frame.loc["c", "quality"] == 1.0 and frame.loc["c", "bad"] == 0
    strict = build_targets_table(
        ["b"], predictions, ground_truth, MatchingParameters(), BASE,
        SevereErrorParameters(bad_definition="any"),
    ).to_pandas()  # fmt: skip
    assert strict["bad"].iloc[0] == 1 and strict["oracle_route"].iloc[0] == "MANUAL"


def test_missed_objects_do_not_change_correction_versus_manual():
    # both routes draw every missed object, so ADD cancels in C_m - C_c
    def delta(n_pred, n_add, n_delete):
        n_gt = n_pred - n_delete + n_add
        return manual_cost(BASE, n_gt) - correction_cost(BASE, n_pred, n_add, n_delete, 0, 0)

    assert delta(10, 0, 3) == pytest.approx(delta(10, 7, 3))
    # break-even with the default weights: (10 - 2) * N_pred = (10 + 1.5) * N_delete
    assert delta(23, 0, 15) > 0 > delta(23, 0, 17)
    assert delta(23, 0, 16) == pytest.approx(0.0)  # tie -> MANUAL


def test_bad_definitions_differ_only_where_effort_is_above_low():
    from alce.simulator.targets import image_is_bad

    assert image_is_bad("severe", True, False, "High") is False
    assert image_is_bad("severe_or_effort", True, False, "High") is True
    assert image_is_bad("severe_or_effort", True, False, "Low") is False
    assert image_is_bad("severe_or_effort", True, True, "Low") is True
    assert image_is_bad("any", True, False, "Low") is True
    with pytest.raises(ValueError):
        image_is_bad("unknown", False, False, "Low")


def test_quick_review_cost_and_route_costs():
    from alce.simulator.cost import QuickReview, evaluated_route_cost, oracle_route

    review = QuickReview(image_seconds=3.0, box_seconds=0.5, catch_rate=0.3)
    assert review.cost(4) == pytest.approx(5.0)
    with pytest.raises(ValueError):
        QuickReview(catch_rate=1.5)
    bad = np.array([0, 0, 1])
    correction = np.array([10.0, 2.0, 20.0])
    manual = np.array([30.0, 30.0, 40.0])
    cost_accept = np.array([5.0, 5.0, 5.0])
    # a clean image is accepted only if the glance is cheaper than fixing
    assert list(oracle_route(bad, correction, manual, cost_accept)) == [
        "ACCEPT", "CORRECTION", "CORRECTION"
    ]  # fmt: skip
    routes = np.array(["ACCEPT"] * 3, dtype=object)
    costs = evaluated_route_cost(routes, bad, correction, manual, True, 2.0, cost_accept, 0.3)
    # bad image: glance + caught share fixed once + missed share fixed with penalty
    assert costs[2] == pytest.approx(5.0 + 0.3 * 20.0 + 0.7 * 2.0 * 20.0)
    assert costs[0] == pytest.approx(5.0)
    # defaults keep the old unreviewed ACCEPT
    old = evaluated_route_cost(routes, bad, correction, manual, True, 2.0)
    assert list(old) == pytest.approx([0.0, 0.0, 40.0])


def test_severe_or_critical_definition():
    from alce.simulator.targets import image_is_bad

    assert image_is_bad("severe_or_critical", True, False, "High", critical_miss=True)
    assert image_is_bad("severe_or_critical", True, True, "Low")
    assert not image_is_bad("severe_or_critical", True, False, "High")
