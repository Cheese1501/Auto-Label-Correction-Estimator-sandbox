import numpy as np
import pandas as pd
import pytest

from alce.annotation.formats import map_frames_to_jobs, plan_routed_tasks
from alce.evaluation.audit_v3 import leakage
from alce.evaluation.binary_v3 import routing_metrics
from alce.routing.binary import (
    AI_ASSISTED,
    MANUAL,
    BinaryRoutingPolicy,
    cost_route,
    uncertainty_status,
)
from alce.simulator.cost import correction_cost, load_cost_profile, manual_cost


def test_cost_route_when_missing_or_excess_prelabels():
    profile = load_cost_profile()
    pred, add, delete = np.array([[10, 8, 0, 2], [30, 0, 7, 0], [0, 8, 0, 0]])
    assisted = correction_cost(profile, pred, add, delete, 0, 0)
    manual = manual_cost(profile, pred - delete + add)
    np.testing.assert_array_equal(
        cost_route(assisted, manual), [AI_ASSISTED, MANUAL, MANUAL, AI_ASSISTED]
    )
    decisions = BinaryRoutingPolicy().decide(
        pd.DataFrame(
            {
                "image_id": list("abcd"),
                "cost_correction": assisted,
                "cost_manual": manual,
            }
        )
    )
    assert decisions.reason.iloc[2] == "EQUAL_COST_MANUAL"
    with pytest.raises(ValueError):
        cost_route(-1, 0)
    with pytest.raises(ValueError):
        cost_route(np.nan, 0)


def test_interval_is_a_separate_state():
    assert uncertainty_status([1, -3, -3, 0, np.nan, 4], [4, -1, 0, 3, np.nan, 2]).tolist() == [
        "assisted_advantage",
        "manual_advantage",
        "crosses_zero",
        "crosses_zero",
        "unavailable",
        "unavailable",
    ]


def test_binary_metrics_and_regret_use_ground_truth():
    assisted, manual = np.array([1.0, 3.0, 7.0]), np.array([3.0, 3.0, 5.0])
    result = routing_metrics([AI_ASSISTED, AI_ASSISTED, AI_ASSISTED], assisted, manual)
    assert result["confusion"] == [[1, 0], [2, 0]]
    assert result["balanced_accuracy"] == 0.5
    assert result["total_regret"] == 2
    assert result["additional_savings"] == 0
    oracle = routing_metrics(cost_route(assisted, manual), assisted, manual)
    assert oracle["total_regret"] == 0
    assert oracle["additional_savings"] == pytest.approx(2 / 11)


def test_data_leakage_is_checked_by_id_filename_hash_and_group():
    table = pd.DataFrame(
        {
            "split": ["estimator_train", "final_test", "excluded"],
            "image_id": ["a", "a", "a"],
            "path": ["train/A.jpg", "test\\a.jpg", "excluded/a.jpg"],
            "sha256": ["x", "x", "x"],
            "group_id": [1, 1, 1],
        }
    )
    for check in leakage(table).values():
        assert check == {"missing": 0, "duplicate_rows": 2, "cross_split_keys": 1}


def test_cvat_payload_plans_and_pending_status():
    decisions = pd.DataFrame({"image_id": ["a", "b"], "route": [AI_ASSISTED, MANUAL]})
    manifest = pd.DataFrame({"image_id": ["a", "b"], "path": ["a.jpg", "b.jpg"]})
    plans = {plan.route: plan for plan in plan_routed_tasks(decisions, manifest, "test", "v3")}
    assert plans[AI_ASSISTED].import_prelabels
    assert not plans[MANUAL].import_prelabels
    assert plans[AI_ASSISTED].name != plans[MANUAL].name
    assert (
        map_frames_to_jobs(8, AI_ASSISTED, ["a.jpg"], {"a.jpg": "a"}, [(9, 0, 0)])[
            0
        ].business_status
        == "pending_assisted_review"
    )
    assert (
        map_frames_to_jobs(8, MANUAL, ["b.jpg"], {"b.jpg": "b"}, [(9, 0, 0)])[0].business_status
        == "pending_manual"
    )
