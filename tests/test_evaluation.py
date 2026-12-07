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
    CountConfidenceRegression,
    add_savings,
    constant_routes,
    evaluate_routes,
    tune_confidence_baseline,
)
from alce.evaluation.sensitivity import evaluate_profile, sample_profiles, summarize_sensitivity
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
