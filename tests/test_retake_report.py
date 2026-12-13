import numpy as np
import pandas as pd

from alce.evaluation.retake_report import (
    OLD_SECONDS,
    crowding_on_good_images,
    good_bad_separation,
    manual_rule_cost,
)
from alce.routing.policy import RoutingPolicy


def _targets():
    """Exact pre-labels of 1-30 objects (E = 0, old seconds grow with the count) and bad images
    with few objects (E high, old seconds small)."""
    exact_counts = np.arange(1, 31)
    bad_counts = np.array([2, 3, 4, 5, 6])
    n_gt = np.concatenate([exact_counts, bad_counts])
    is_bad = np.r_[np.zeros(30, bool), np.ones(5, bool)]
    return pd.DataFrame(
        {
            "image_id": [f"image-{index:02d}" for index in range(len(n_gt))],
            "n_gt": n_gt,
            "n_add": np.where(is_bad, n_gt, 0),
            "n_delete": 0,
            "n_resize": 0,
            "n_relabel": 0,
            "f1_50": np.where(is_bad, 0.0, 1.0),
            "effort": np.where(is_bad, 1.0, 0.0),
            "effort_level": np.where(is_bad, "High", "Low"),
            "proxy_corr": np.where(is_bad, 5 + 10.0 * n_gt, 5 + 2.0 * n_gt),
            "proxy_manual": 5 + 10.0 * n_gt,
            "bad": is_bad.astype(int),
            "critical_miss": 0,
            "n_gt_critical": 0,
            "n_add_critical": 0,
            "oracle_route": np.where(is_bad, "MANUAL", "ACCEPT"),
        }
    )


def test_effort_separates_good_from_bad_where_old_seconds_do_not():
    result = good_bad_separation(_targets(), good_f1=0.9, bad_f1=0.4)
    assert result["good_images"] == 30 and result["bad_images"] == 5
    assert result["auroc"]["effort"] == 1.0
    assert result["auroc"][OLD_SECONDS] < 0.9


def test_crowding_is_absent_for_effort_and_present_for_old_seconds():
    result = crowding_on_good_images(_targets(), good_f1=0.9)
    spearman = result["spearman_with_n_gt"]
    assert result["exact_images"] == 30
    assert spearman["exact/effort"]["spearman"] is None  # constant zero
    assert spearman[f"exact/{OLD_SECONDS}"]["spearman"] == 1.0
    low, high = spearman[f"good/{OLD_SECONDS}"]["interval_95"]
    assert low <= 1.0 <= high + 1e-12


def test_manual_rule_cost_counts_moved_images():
    targets = _targets()
    count = len(targets)
    estimates = pd.DataFrame(
        {
            "image_id": targets["image_id"],
            "quality": np.full(count, 0.5),
            "p_bad": np.full(count, 0.5),
            "p_critical_miss": np.zeros(count),
            "expected_operations": np.zeros(count),
            "ood_score": np.zeros(count),
            "cost_correction": np.full(count, 10.0),
            "cost_manual": np.full(count, 50.0),
            "effort": targets["effort"],
        }
    )
    policy = RoutingPolicy(effort_manual_minimum=0.7)
    result = manual_rule_cost(policy, estimates, targets)
    assert result["images_moved_to_manual"] == 5
    assert result["moved_images_observed_level_counts"] == {"High": 5}
    assert result["route_counts_with_rule"] == {"CORRECTION": 30, "MANUAL": 5}


def test_crowding_at_fixed_damage_is_flat_for_effort():
    from alce.evaluation.retake_report import crowding_at_fixed_damage

    counts = np.array([2, 4, 8, 12, 20, 40])
    rows = pd.DataFrame(
        {
            "corruption_kind": "drop",
            "corruption_level": 0.5,
            "n_gt": counts,
            "effort": 0.5,
            "proxy_corr": 5 + 2.0 * counts,
            "proxy_manual": 5 + 10.0 * counts,
        }
    )
    entry = crowding_at_fixed_damage(rows)["drop@0.5"]
    assert entry["spearman_effort_n_gt"] is None  # flat
    assert entry["spearman_old_correction_seconds_n_gt"] == 1.0
    assert set(entry["mean_effort_by_count"].values()) == {0.5}


def test_predicted_scores_are_checked_like_the_formula():
    from alce.evaluation.retake_report import predicted_score_columns, with_predicted_scores

    targets = _targets()
    is_bad = targets["bad"].to_numpy(bool)
    n_gt = targets["n_gt"].to_numpy(np.float64)
    # a model whose E tracks the errors and whose old seconds track the object count
    estimates = pd.DataFrame(
        {
            "image_id": targets["image_id"],
            "effort": np.where(is_bad, 0.7, 0.1),
            "p_bad": np.where(is_bad, 0.9, 0.2),
            "cost_correction": 5 + 2.0 * n_gt,
            "cost_manual": 5 + 10.0 * n_gt,
        }
    )
    scored = with_predicted_scores(targets, estimates)
    separation = good_bad_separation(scored, 0.9, 0.4, predicted_score_columns)
    assert separation["auroc"]["predicted_effort"] == 1.0
    assert separation["auroc"]["predicted_p_bad"] == 1.0
    assert separation["auroc"]["predicted_old_correction_seconds"] < 0.9
    crowding = crowding_on_good_images(scored, 0.9, scores=predicted_score_columns)
    spearman = crowding["spearman_with_n_gt"]
    assert spearman["exact/predicted_effort"]["spearman"] is None  # constant on exact images
    assert spearman["exact/predicted_old_correction_seconds"]["spearman"] == 1.0
    try:
        with_predicted_scores(targets, estimates.iloc[::-1].reset_index(drop=True))
    except ValueError:
        pass
    else:
        raise AssertionError("misaligned rows must be rejected")


def test_cost_profile_mismatch_message():
    from alce.simulator.cost import cost_profile_mismatch

    assert cost_profile_mismatch(["literature_v2"], "literature_v2", "targets") is None
    message = cost_profile_mismatch(["base_v1"], "literature_v2", "targets")
    assert "base_v1" in message and "build-targets" in message
    assert cost_profile_mismatch(["base_v1", "literature_v2"], "literature_v2", "x") is not None
