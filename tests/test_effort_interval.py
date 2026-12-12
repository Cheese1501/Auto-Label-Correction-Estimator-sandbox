"""Group-conditional (Mondrian) CQR intervals for the retake effort index E."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from alce.estimators.base import LightGBMSettings
from alce.estimators.estimator import ImageEstimator
from alce.estimators.uncertainty import (
    GroupConformalInterval,
    effort_interval_configuration,
    fit_conformal_interval,
    fit_group_conformal_interval,
    grouped_interval_coverage,
    uncertainty_group_labels,
)
from alce.simulator.cost import load_cost_profile
from synthetic import small_settings, synthetic_dataset

FEATURE_GROUPS = ("yolo_confidence", "box_geometry", "image_statistics", "dinov3_global")
PROFILE = load_cost_profile("base_v1")


def _dataset_with_brightness(image_count: int = 600, seed: int = 0):
    features, targets, group_ids = synthetic_dataset(image_count, seed=seed)
    features = features.copy()
    features["image_statistics__brightness_mean"] = (
        1.0 - features["image_statistics__dark_pixel_fraction"]
    )
    return features, targets, group_ids


@pytest.fixture(scope="module")
def fitted_estimator():
    features, targets, group_ids = _dataset_with_brightness(600, seed=0)
    estimator = ImageEstimator("operation", FEATURE_GROUPS, small_settings(), PROFILE).fit(
        features.iloc[:450], targets.iloc[:450], group_ids[:450]
    )
    return (
        estimator,
        features.iloc[450:].reset_index(drop=True),
        targets.iloc[450:].reset_index(drop=True),
    )


def test_configuration_loads_effort_interval_defaults():
    settings = LightGBMSettings.from_configuration()
    assert settings.effort_quantiles == (0.05, 0.95)
    configuration = effort_interval_configuration()
    assert configuration == {
        "dark_brightness_maximum": 0.22,
        "sparse_prelabel_maximum": 5,
        "minimum_group_size": 100,
    }


def test_uncertainty_group_labels_and_missing_values():
    brightness = [0.10, 0.21, 0.22, 0.50, np.nan, 0.50, np.nan]
    prelabel_count = [5, 6, 5, 12, 10, np.nan, np.nan]
    labels = uncertainty_group_labels(
        brightness,
        prelabel_count,
        dark_brightness_maximum=0.22,
        sparse_prelabel_maximum=5,
    )
    assert labels.tolist() == [
        "dark/sparse",
        "dark/dense",
        "bright/sparse",
        "bright/dense",
        "dark/dense",
        "bright/sparse",
        "dark/sparse",
    ]
    interval = GroupConformalInterval(
        coverage=0.9,
        pooled_offset=0.1,
        group_offsets={},
        group_counts={},
        dark_brightness_maximum=0.22,
        sparse_prelabel_maximum=5,
        minimum_group_size=100,
        calibration_count=0,
    )
    frame = pd.DataFrame(
        {
            "image_statistics__brightness_mean": brightness,
            "box_geometry__prelabel_count": prelabel_count,
        }
    )
    assert interval.groups(frame).tolist() == labels.tolist()
    missing_brightness = frame.drop(columns=["image_statistics__brightness_mean"])
    assert interval.groups(missing_brightness).tolist() == [
        "dark/sparse",
        "dark/dense",
        "dark/sparse",
        "dark/dense",
        "dark/dense",
        "dark/sparse",
        "dark/sparse",
    ]


def test_group_cqr_covers_each_group_when_one_group_is_noisier():
    random_generator = np.random.default_rng(0)
    quiet_calibration_count = 2500
    noisy_calibration_count = 500
    evaluation_count = 2000

    def sample_group(count: int, noise_scale: float):
        observed = np.clip(0.5 + random_generator.normal(0.0, noise_scale, count), 0.0, 1.0)
        return np.full(count, 0.48), np.full(count, 0.52), observed

    quiet_low, quiet_high, quiet_observed = sample_group(quiet_calibration_count, 0.03)
    noisy_low, noisy_high, noisy_observed = sample_group(noisy_calibration_count, 0.20)
    calibration_low = np.concatenate([quiet_low, noisy_low])
    calibration_high = np.concatenate([quiet_high, noisy_high])
    calibration_observed = np.concatenate([quiet_observed, noisy_observed])
    calibration_groups = np.array(
        ["bright/dense"] * quiet_calibration_count + ["dark/sparse"] * noisy_calibration_count,
        dtype=object,
    )

    group_interval = fit_group_conformal_interval(
        calibration_low,
        calibration_high,
        calibration_observed,
        calibration_groups,
        coverage=0.9,
        minimum_group_size=100,
        dark_brightness_maximum=0.22,
        sparse_prelabel_maximum=5,
    )
    pooled_interval = fit_conformal_interval(
        calibration_low, calibration_high, calibration_observed, coverage=0.9
    )

    test_quiet_low, test_quiet_high, test_quiet_observed = sample_group(evaluation_count, 0.03)
    test_noisy_low, test_noisy_high, test_noisy_observed = sample_group(evaluation_count, 0.20)
    evaluation_low = np.concatenate([test_quiet_low, test_noisy_low])
    evaluation_high = np.concatenate([test_quiet_high, test_noisy_high])
    evaluation_observed = np.concatenate([test_quiet_observed, test_noisy_observed])
    evaluation_groups = np.array(
        ["bright/dense"] * evaluation_count + ["dark/sparse"] * evaluation_count,
        dtype=object,
    )

    calibrated_low, calibrated_high = group_interval(
        evaluation_low, evaluation_high, evaluation_groups
    )
    grouped_metrics = grouped_interval_coverage(
        calibrated_low, calibrated_high, evaluation_observed, evaluation_groups
    )
    assert grouped_metrics["bright/dense"]["coverage"] >= 0.85
    assert grouped_metrics["dark/sparse"]["coverage"] >= 0.85
    dark_offset = group_interval.group_offsets["dark/sparse"]
    bright_offset = group_interval.group_offsets["bright/dense"]
    assert dark_offset > bright_offset

    pooled_low, pooled_high = pooled_interval(evaluation_low, evaluation_high)
    pooled_low = np.clip(pooled_low, 0.0, 1.0)
    pooled_high = np.clip(pooled_high, 0.0, 1.0)
    pooled_metrics = grouped_interval_coverage(
        pooled_low, pooled_high, evaluation_observed, evaluation_groups
    )
    assert pooled_metrics["dark/sparse"]["coverage"] < 0.70


def test_small_group_uses_pooled_offset():
    groups = np.array(
        ["bright/dense"] * 150 + ["dark/dense"] * 150 + ["dark/sparse"] * 20,
        dtype=object,
    )
    lower = np.full(len(groups), 0.4)
    upper = np.full(len(groups), 0.5)
    errors = np.concatenate([np.full(150, 0.05), np.full(150, 0.25), np.full(20, 0.45)])
    observed = upper + errors
    interval = fit_group_conformal_interval(
        lower,
        upper,
        observed,
        groups,
        coverage=0.9,
        minimum_group_size=100,
        dark_brightness_maximum=0.22,
        sparse_prelabel_maximum=5,
    )
    assert interval.group_counts == {"bright/dense": 150, "dark/dense": 150, "dark/sparse": 20}
    assert interval.group_offsets["bright/dense"] == pytest.approx(0.05)
    assert interval.group_offsets["dark/dense"] == pytest.approx(0.25)
    assert interval.pooled_offset == pytest.approx(0.25)
    assert interval.group_offsets["dark/sparse"] == pytest.approx(interval.pooled_offset)
    resolved = interval.offsets_for(["bright/dense", "dark/sparse", "bright/sparse"])
    np.testing.assert_allclose(resolved, [0.05, interval.pooled_offset, interval.pooled_offset])


def test_group_conformal_interval_json_roundtrip_with_infinite_offset():
    tiny_interval = fit_group_conformal_interval(
        [0.2, 0.3],
        [0.4, 0.5],
        [0.3, 0.4],
        ["dark/sparse", "bright/dense"],
        coverage=0.9,
        minimum_group_size=1,
        dark_brightness_maximum=0.22,
        sparse_prelabel_maximum=5,
    )
    assert math.isinf(tiny_interval.pooled_offset)
    assert math.isinf(tiny_interval.group_offsets["dark/sparse"])
    tiny_payload = json.dumps(tiny_interval.to_dict(), allow_nan=False)
    assert GroupConformalInterval.from_dict(json.loads(tiny_payload)) == tiny_interval

    mixed_interval = GroupConformalInterval(
        coverage=0.9,
        pooled_offset=0.15,
        group_offsets={"dark/sparse": math.inf, "bright/dense": 0.10},
        group_counts={"dark/sparse": 5, "bright/dense": 200},
        dark_brightness_maximum=0.22,
        sparse_prelabel_maximum=5,
        minimum_group_size=100,
        calibration_count=205,
    )
    payload = json.dumps(mixed_interval.to_dict(), allow_nan=False)
    restored = GroupConformalInterval.from_dict(json.loads(payload))
    assert restored == mixed_interval
    assert math.isinf(restored.group_offsets["dark/sparse"])
    lower, upper = restored([0.3, 0.3], [0.6, 0.6], ["dark/sparse", "bright/dense"])
    np.testing.assert_allclose(lower, [0.0, 0.2])
    np.testing.assert_allclose(upper, [1.0, 0.7])


def test_estimator_outputs_ordered_effort_intervals_and_handles_missing_effort(fitted_estimator):
    estimator, held_features, held_targets = fitted_estimator
    assert {"effort_low", "effort_high"} <= set(estimator.models)

    raw_output = estimator.predict(held_features)
    assert raw_output["effort_low_raw"].between(0.0, 1.0).all()
    assert raw_output["effort_high_raw"].between(0.0, 1.0).all()
    assert (raw_output["effort_low_raw"] <= raw_output["effort_high_raw"]).all()
    np.testing.assert_allclose(raw_output["effort_low"], raw_output["effort_low_raw"])
    np.testing.assert_allclose(raw_output["effort_high"], raw_output["effort_high_raw"])
    assert set(raw_output["uncertainty_group"]) <= {
        "dark/sparse",
        "dark/dense",
        "bright/sparse",
        "bright/dense",
    }

    interval = fit_group_conformal_interval(
        raw_output["effort_low_raw"],
        raw_output["effort_high_raw"],
        held_targets["effort"],
        raw_output["uncertainty_group"],
        coverage=0.9,
        minimum_group_size=30,
        dark_brightness_maximum=0.22,
        sparse_prelabel_maximum=5,
    )
    try:
        estimator.effort_interval = interval
        calibrated_output = estimator.predict(held_features)
        assert calibrated_output["effort_low"].between(0.0, 1.0).all()
        assert calibrated_output["effort_high"].between(0.0, 1.0).all()
        assert (calibrated_output["effort_low"] <= calibrated_output["effort_high"]).all()
        assert (
            calibrated_output["effort_low"] <= calibrated_output["effort_low_raw"] + 1e-12
        ).all()
        assert (
            calibrated_output["effort_high"] >= calibrated_output["effort_high_raw"] - 1e-12
        ).all()

        # Simulate an estimator pickled before `effort_interval` existed.
        del estimator.__dict__["effort_interval"]
        legacy_output = estimator.predict(held_features)
        np.testing.assert_allclose(legacy_output["effort_low"], legacy_output["effort_low_raw"])
    finally:
        estimator.effort_interval = None

    features, targets, group_ids = _dataset_with_brightness(300, seed=5)
    without_effort = ImageEstimator("operation", FEATURE_GROUPS, small_settings(), PROFILE).fit(
        features, targets.drop(columns=["effort", "effort_level"]), group_ids
    )
    assert "effort_low" not in without_effort.models
    assert "effort_high" not in without_effort.models
    without_output = without_effort.predict(features)
    for column in ("effort_low_raw", "effort_high_raw", "effort_low", "effort_high"):
        assert without_output[column].isna().all()
    assert without_output["uncertainty_group"].isna().all()
    assert without_output["quality"].between(0.0, 1.0).all()


def test_grouped_interval_coverage_hand_made_example():
    lower = [0.1, 0.2, 0.4, 0.5]
    upper = [0.5, 0.6, 0.6, 0.7]
    observed = [0.3, 0.7, 0.5, 0.6]
    groups = ["dark/sparse", "dark/sparse", "bright/dense", "bright/dense"]
    summary = grouped_interval_coverage(lower, upper, observed, groups)
    assert set(summary) == {"all", "dark/sparse", "bright/dense"}
    assert summary["dark/sparse"]["count"] == 2
    assert summary["dark/sparse"]["coverage"] == pytest.approx(0.5)
    assert summary["dark/sparse"]["mean_width"] == pytest.approx(0.4)
    assert summary["bright/dense"]["count"] == 2
    assert summary["bright/dense"]["coverage"] == pytest.approx(1.0)
    assert summary["bright/dense"]["mean_width"] == pytest.approx(0.2)
    assert summary["all"]["count"] == 4
    assert summary["all"]["coverage"] == pytest.approx(0.75)
    assert summary["all"]["mean_width"] == pytest.approx(0.3)
