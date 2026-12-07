"""LightGBM estimators, count consistency, CQR and probability calibration."""

import math

import numpy as np
import pytest

from alce.estimators.counts import enforce_count_consistency
from alce.estimators.estimator import ImageEstimator, out_of_fold_predictions
from alce.estimators.probability_calibration import fit_isotonic_calibration
from alce.estimators.uncertainty import (
    conformal_quantile,
    fit_conformal_interval,
    interval_coverage_and_width,
)
from alce.simulator.cost import load_cost_profile
from synthetic import small_settings, synthetic_dataset

GROUPS = ("yolo_confidence", "box_geometry", "image_statistics", "dinov3_global")
PROFILE = load_cost_profile("base_v1")


def test_count_consistency_projection():
    counts = enforce_count_consistency(
        {"add": [-1.0, 2.0], "delete": [5.0, 0.5], "resize": [3.0, 9.0], "relabel": [0.2, 0.1]},
        n_pred=[3, 2],
    )
    assert counts["add"].tolist() == [0.0, 2.0]
    assert counts["delete"].tolist() == [3.0, 0.5]  # never above N_pred
    assert counts["resize"].tolist() == [0.0, 1.5]  # never above expected matched
    assert counts["relabel"].tolist() == [0.0, 0.1]


@pytest.fixture(scope="module")
def fitted():
    features, targets, groups = synthetic_dataset(600)
    estimator = ImageEstimator("operation", GROUPS, small_settings(), PROFILE).fit(
        features.iloc[:450], targets.iloc[:450], groups[:450]
    )
    return estimator, features.iloc[450:].reset_index(drop=True), targets.iloc[450:]


def test_operation_estimator_outputs_are_consistent(fitted):
    estimator, features, _ = fitted
    output = estimator.predict(features)
    assert output["quality"].between(0, 1).all()
    assert output["p_bad"].between(0, 1).all()
    assert (output["expected_delete"] <= output["n_pred"] + 1e-9).all()
    matched = output["n_pred"] - output["expected_delete"]
    assert (output["expected_resize"] <= matched + 1e-9).all()
    np.testing.assert_allclose(
        output["estimated_gt_count"],
        output["n_pred"] - output["expected_delete"] + output["expected_add"],
    )
    np.testing.assert_allclose(output["delta"], output["cost_manual"] - output["cost_correction"])
    assert (output["delta_low_raw"] <= output["delta_high_raw"]).all()


def test_operation_estimator_learns_something(fitted):
    estimator, features, targets = fitted
    output = estimator.predict(features)
    error = np.abs(output["expected_add"] - targets["n_add"].to_numpy()).mean()
    constant = np.abs(targets["n_add"].mean() - targets["n_add"]).mean()
    assert error < constant


def test_costs_follow_any_profile_without_retraining(fitted):
    estimator, features, _ = fitted
    careful = estimator.predict(features, load_cost_profile("careful"))
    base = estimator.predict(features)
    assert (careful["cost_manual"] > base["cost_manual"]).all()
    np.testing.assert_allclose(careful["expected_add"], base["expected_add"])


def test_pca_is_fitted_on_training_rows_only(fitted):
    estimator, _, _ = fitted
    preprocessor = estimator.preprocessor
    assert any("_pca_" in name for name in preprocessor.feature_names)
    # early-stopping groups are held out before the preprocessor is fitted
    assert 300 < len(preprocessor.ood_reference_scores) < 450


def test_direct_estimator_and_profile_guard():
    features, targets, groups = synthetic_dataset(300, seed=1)
    estimator = ImageEstimator("direct", GROUPS[:3], small_settings(), PROFILE).fit(
        features, targets, groups
    )
    output = estimator.predict(features)
    assert output["expected_add"].isna().all()
    assert (output["cost_correction"] >= PROFILE.scan).all()
    with pytest.raises(ValueError, match="direct"):
        estimator.predict(features, load_cost_profile("fast"))


def test_out_of_fold_covers_each_row_once():
    features, targets, groups = synthetic_dataset(240, seed=2)
    output = out_of_fold_predictions(
        "operation", GROUPS, small_settings(), PROFILE, features, targets, groups
    )
    assert sorted(output["image_id"]) == sorted(features["image_id"])
    assert output["fold"].nunique() == 3


def test_save_and_load_roundtrip(tmp_path, fitted):
    estimator, features, _ = fitted
    estimator.save(tmp_path / "model.pkl")
    loaded = ImageEstimator.load(tmp_path / "model.pkl")
    np.testing.assert_allclose(
        loaded.predict(features)["delta"], estimator.predict(features)["delta"]
    )


def test_conformal_quantile_rank_and_infinite_bound():
    scores = np.arange(1, 20)  # n = 19, coverage 0.9 -> rank ceil(20 * 0.9) = 18
    assert conformal_quantile(scores, 0.9) == 18
    assert conformal_quantile([1.0, 2.0], 0.9) == math.inf  # too few calibration images


def test_cqr_reaches_nominal_coverage():
    random_generator = np.random.default_rng(0)
    observed = random_generator.normal(size=4000)
    lower, upper = np.full(4000, -0.5), np.full(4000, 0.5)  # too narrow before calibration
    interval = fit_conformal_interval(lower[:2000], upper[:2000], observed[:2000], 0.9)
    calibrated_lower, calibrated_upper = interval(lower[2000:], upper[2000:])
    coverage = interval_coverage_and_width(calibrated_lower, calibrated_upper, observed[2000:])
    assert 0.87 < coverage["coverage"] < 0.93


def test_isotonic_calibration_is_monotone():
    calibration = fit_isotonic_calibration([0.1, 0.2, 0.3, 0.4], [0, 1, 0, 1])
    values = calibration(np.linspace(0, 1, 11))
    assert np.all(np.diff(values) >= 0)
