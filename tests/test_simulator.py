"""Cost simulator, oracle and target table (PROJECT_PLAN §4.3-4.5)."""

import numpy as np
import pandas as pd
import pytest

from alce.data.schema import TARGETS_SCHEMA, check_table_schema
from alce.matching.taxonomy import MatchingParameters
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
    cost = evaluated_route_cost(routes, bad, [10, 30, 30, 30], [20, 25, 25, 25])
    assert cost.tolist() == [0, 25, 30, 25]
    raw = evaluated_route_cost(routes, bad, [10, 30, 30, 30], [20, 25, 25, 25], with_rework=False)
    assert raw.tolist() == [0, 0, 30, 25]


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
    assert frame.loc["b", "n_add"] == 1 and frame.loc["b", "oracle_route"] == "MANUAL"
    assert frame.loc["c", "quality"] == 1.0 and frame.loc["c", "bad"] == 0
