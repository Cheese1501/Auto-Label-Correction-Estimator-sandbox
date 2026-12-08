"""Metrics, policy replay, bootstrap and sensitivity (PROJECT_PLAN §8)."""

import numpy as np
import pandas as pd
import pytest

from alce.data.schema import ROUTE_ACCEPT, ROUTE_CORRECTION, ROUTE_MANUAL
from alce.evaluation.bootstrap import (
    holm_adjusted,
    paired_bootstrap_mean_difference,
    paired_bootstrap_saving_percent,
)
from alce.evaluation.metrics import (
    classification_metrics,
    policy_outcome,
    regression_metrics,
    saving_percent,
)
from alce.evaluation.policy_replay import (
    ClassCalibratedConfidenceBaseline,
    CountConfidenceRegression,
    add_gap_closed,
    add_savings,
    constant_routes,
    evaluate_routes,
    tune_class_calibrated_baseline,
    tune_confidence_baseline,
)
from alce.evaluation.sensitivity import (
    evaluate_profile,
    noisy_prelabel_profiles,
    sample_profiles,
    summarize_sensitivity,
)
from alce.routing.policy import RoutingPolicy
from alce.simulator.cost import load_cost_profile
from synthetic import synthetic_dataset


@pytest.fixture(scope="module")
def dataset():
    return synthetic_dataset(400, seed=3)


def test_oracle_has_zero_regret_and_lowest_cost(dataset):
    _, targets, _ = dataset
    oracle = policy_outcome(targets["oracle_route"].to_numpy(object), targets)
    manual = policy_outcome(constant_routes(ROUTE_MANUAL, len(targets)), targets)
    assert oracle["regret"] == pytest.approx(0.0)
    assert oracle["total_cost"] <= manual["total_cost"]


def test_always_accept_pays_rework_and_reports_false_acceptance(dataset):
    _, targets, _ = dataset
    outcome = policy_outcome(constant_routes(ROUTE_ACCEPT, len(targets)), targets)
    assert outcome["acceptance_coverage"] == 1.0
    assert outcome["false_acceptance_rate"] == pytest.approx(targets["bad"].mean())
    assert outcome["total_cost_before_rework"] == 0.0
    assert outcome["total_cost"] > 0


def test_saving_percent_undefined_for_zero_baseline():
    assert saving_percent(5.0, 0.0) is None
    assert saving_percent(50.0, 100.0) == 50.0


def test_regression_and_classification_metrics():
    assert regression_metrics([1, 2, 3], [1, 2, 4])["mae"] == pytest.approx(1 / 3)
    metrics = classification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert metrics["auroc"] == 1.0 and metrics["brier"] == pytest.approx(0.025)
    assert classification_metrics([1, 1], [0.5, 0.6])["auroc"] is None


def test_baselines_and_savings_table(dataset):
    features, targets, _ = dataset
    confidence = tune_confidence_baseline(features, targets, [0.4, 0.6, 0.8], 0.05, 0.95)
    regression = CountConfidenceRegression().fit(features, targets)
    rows = [
        evaluate_routes(
            "B0_always_manual", constant_routes(ROUTE_MANUAL, 400), targets, 0.05, 0.95
        ),
        evaluate_routes(
            "B1_always_correction", constant_routes(ROUTE_CORRECTION, 400), targets, 0.05, 0.95
        ),
        evaluate_routes("B2", confidence.routes(features), targets, 0.05, 0.95),
        evaluate_routes("B3", regression.routes(features), targets, 0.05, 0.95),
    ]
    table = add_savings(pd.DataFrame(rows))
    assert table.loc[0, "saving_vs_manual_percent"] == 0.0
    assert table.loc[1, "saving_vs_assisted_percent"] == 0.0
    assert table["meets_quality_constraint"].all()


def test_paired_bootstrap_contains_estimate_and_zero_for_identical():
    random_generator = np.random.default_rng(0)
    first = random_generator.normal(1.0, 1.0, 500)
    second = random_generator.normal(0.0, 1.0, 500)
    groups = np.repeat(np.arange(250), 2)
    result = paired_bootstrap_mean_difference(first, second, groups, resamples=500)
    assert result["lower"] < result["estimate"] < result["upper"]
    assert result["lower"] > 0
    same = paired_bootstrap_mean_difference(first, first, groups, resamples=200)
    assert same["lower"] == same["upper"] == 0
    saving = paired_bootstrap_saving_percent(second + 5, first + 5, groups, resamples=200)
    assert saving["lower"] < saving["estimate"] < saving["upper"]


def test_holm_adjustment():
    assert holm_adjusted([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_sensitivity_profiles_stay_within_bounds(dataset):
    fast, careful = load_cost_profile("fast"), load_cost_profile("careful")
    profiles = sample_profiles(fast, careful, 50, 0.5, seed=0)
    assert len(profiles) == 50
    for profile in profiles:
        assert fast.add <= profile.add <= careful.add
    correlated = [profile for profile in profiles if profile.name.startswith("correlated")]
    assert len(correlated) == 25


def test_sensitivity_with_perfect_estimates_matches_oracle(dataset):
    _, targets, _ = dataset
    estimates = pd.DataFrame(
        {
            "image_id": targets["image_id"],
            "n_pred": targets["n_pred"].astype(float),
            "quality": np.where(targets["bad"] == 1, 0.0, 1.0),
            "p_bad": targets["bad"].astype(float),
            "p_critical_miss": targets["critical_miss"].astype(float),
            "expected_add": targets["n_add"],
            "expected_delete": targets["n_delete"],
            "expected_resize": targets["n_resize"],
            "expected_relabel": targets["n_relabel"],
            "expected_operations": targets[["n_add", "n_delete", "n_resize", "n_relabel"]].sum(
                axis=1
            ),
            "ood_score": 0.0,
        }
    )
    profiles = sample_profiles(load_cost_profile("fast"), load_cost_profile("careful"), 10, 0, 1)
    results = pd.DataFrame(
        [evaluate_profile(profile, targets, estimates, RoutingPolicy()) for profile in profiles]
    )
    assert np.allclose(results["regret_per_image"], 0.0)
    summary = summarize_sensitivity(results)
    assert summary["win_rate_vs_manual"] > 0


def test_class_calibrated_baseline_learns_per_class_reliability():
    random = np.random.default_rng(0)
    count = 4000
    class_ids = random.integers(0, 2, count)
    confidence = random.uniform(0.3, 1.0, count)
    # class 0 boxes are reliable at any confidence, class 1 only at high confidence
    probability = np.where(class_ids == 0, 0.97, np.clip((confidence - 0.3) / 0.7, 0, 1))
    boxes = pd.DataFrame(
        {
            "class_id": class_ids,
            "confidence": confidence,
            "correct": random.uniform(0, 1, count) < probability,
        }
    )
    baseline = ClassCalibratedConfidenceBaseline.fit(boxes)
    probe = pd.DataFrame({"class_id": [0, 1], "confidence": [0.4, 0.4]})
    reliable, unreliable = baseline.box_correctness(probe)
    assert reliable > 0.9 and unreliable < 0.3
    prelabels = pd.DataFrame(
        {"image_id": ["a", "a", "b"], "class_id": [0, 0, 1], "confidence": [0.9, 0.9, 0.4]}
    )
    scores = baseline.image_scores(prelabels, ["a", "b", "empty"])
    assert scores["risk"].iloc[0] < scores["risk"].iloc[1]
    assert np.isnan(scores["risk"].iloc[2])
    tuned = ClassCalibratedConfidenceBaseline(
        baseline.calibrations, baseline.pooled_calibration, 0.2, 0.5
    )
    assert tuned.routes(scores).tolist() == [ROUTE_ACCEPT, ROUTE_MANUAL, ROUTE_MANUAL]


def test_class_calibrated_tuning_respects_the_quality_constraint(dataset):
    features, targets, _ = dataset
    boxes = pd.DataFrame({"class_id": [2] * 100, "confidence": np.linspace(0, 1, 100),
                          "correct": np.linspace(0, 1, 100) > 0.5})  # fmt: skip
    baseline = ClassCalibratedConfidenceBaseline.fit(boxes, minimum_boxes_per_class=10)
    scores = pd.DataFrame(
        {
            "image_id": targets["image_id"],
            "risk": 1 - features["yolo_confidence__confidence_mean"].fillna(0).to_numpy(),
            "mean_correct": features["yolo_confidence__confidence_mean"].to_numpy(),
        }
    )
    tuned = tune_class_calibrated_baseline(baseline, scores, targets, 0.05, 0.95)
    routes = tuned.routes(scores)
    row = evaluate_routes("B2b", routes, targets, 0.05, 0.95)
    assert row["meets_quality_constraint"]
    assert (
        row["total_cost"]
        <= evaluate_routes("B0", constant_routes(ROUTE_MANUAL, len(targets)), targets, 0.05, 0.95)[
            "total_cost"
        ]
    )


def test_gap_closed_only_for_methods_within_the_constraint():
    results = pd.DataFrame(
        {
            "method": ["B2b_class_calibrated_confidence", "B5", "reckless", "B11_oracle"],
            "total_cost": [100.0, 80.0, 60.0, 60.0],
            "meets_quality_constraint": [True, True, False, False],
        }
    )
    gap = add_gap_closed(results).set_index("method")["gap_closed"]
    assert gap["B5"] == pytest.approx(0.5) and gap["B11_oracle"] == pytest.approx(1.0)
    assert np.isnan(gap["reckless"])


def test_noisy_prelabel_profiles_raise_only_verify_and_delete(dataset):
    _, targets, _ = dataset
    base = load_cost_profile("base_v1")
    profiles = noisy_prelabel_profiles(
        base, [{"verify": 2.0, "delete": 1.5}, {"verify": 9.5, "delete": 5.0}]
    )
    assert profiles[1].verify == 9.5 and profiles[1].delete == 5.0
    assert profiles[1].add == base.add and profiles[1].scan == base.scan
    shares = [
        evaluate_profile(profile, targets, targets.assign(
            p_bad=targets["bad"].astype(float), p_critical_miss=0.0, quality=1.0,
            expected_add=targets["n_add"], expected_delete=targets["n_delete"],
            expected_resize=targets["n_resize"], expected_relabel=targets["n_relabel"],
            expected_operations=0.0, ood_score=0.0,
        ), RoutingPolicy())["oracle_manual_share"]
        for profile in profiles
    ]  # fmt: skip
    assert shares[1] > shares[0]


def test_regret_splits_into_accept_and_correction_manual_parts(dataset):
    _, targets, _ = dataset
    from alce.evaluation.metrics import policy_outcome

    for routes in (
        constant_routes(ROUTE_ACCEPT, len(targets)),
        constant_routes(ROUTE_MANUAL, len(targets)),
        targets["oracle_route"].to_numpy(object),
    ):
        outcome = policy_outcome(routes, targets)
        parts = outcome["regret_accept_decisions"] + outcome["regret_correction_manual_choice"]
        assert parts == pytest.approx(outcome["regret"])
    # always MANUAL never accepts: its accept part is only the ACCEPTs it missed
    manual = policy_outcome(constant_routes(ROUTE_MANUAL, len(targets)), targets)
    assert manual["regret_accept_decisions"] > 0


def test_near_tie_table_counts_only_non_accept_images(dataset):
    from alce.evaluation.metrics import correction_manual_regret_by_predicted_gap

    _, targets, _ = dataset
    routes = np.where(targets["proxy_delta"] > 0, ROUTE_CORRECTION, ROUTE_MANUAL).astype(object)
    table = correction_manual_regret_by_predicted_gap(
        routes, targets, targets["proxy_delta"], [0, 10, 50]
    )
    non_accept = (targets["oracle_route"] != ROUTE_ACCEPT).sum()
    assert table["image_count"].sum() == non_accept
    # with the true gap as prediction the CORRECTION / MANUAL choice is never wrong
    assert np.allclose(table["regret_mean"].dropna(), 0.0)
