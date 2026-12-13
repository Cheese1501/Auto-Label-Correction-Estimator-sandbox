"""Tests for offline repeated stratified K-fold stacking evaluation of openjev decisions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from alce.evaluation.metrics import effort_level_metrics
from alce.evaluation.openjev_decision import (
    FEATURE_SET_NAMES,
    METRIC_NAMES,
    apply_effort_cut_points,
    decision_stacking,
    fit_effort_cut_points,
)
from alce.judges.decision_dataset import DECISION_HYPOTHESES, DECISION_PROBABILITY_PREFIX


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _synthetic_frames(
    image_count: int,
    seed: int,
    include_openjev_signal: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    generator = np.random.default_rng(seed)
    image_ids = [f"image_{index:04d}" for index in range(image_count)]

    base_latent = generator.normal(0.0, 1.0, size=image_count)
    openjev_latent = generator.normal(0.0, 1.0, size=image_count)
    critical_latent = generator.normal(0.0, 1.0, size=image_count)
    effort_signal = generator.uniform(0.0, 1.0, size=image_count)

    if include_openjev_signal:
        bad_logit = 0.6 * base_latent + 2.2 * openjev_latent
    else:
        bad_logit = 1.6 * base_latent
    bad_target = (generator.uniform(0.0, 1.0, size=image_count) < _sigmoid(bad_logit)).astype(
        np.int64
    )

    critical_logit = 1.2 * critical_latent - 0.8
    critical_target = (
        generator.uniform(0.0, 1.0, size=image_count) < _sigmoid(critical_logit)
    ).astype(np.int64)

    effort_target = np.clip(
        0.75 * effort_signal + 0.125 + generator.normal(0.0, 0.08, size=image_count),
        0.0,
        1.0,
    )
    effort_level_target = apply_effort_cut_points(effort_target, 0.2, 0.5)

    base_predictions = pd.DataFrame(
        {
            "image_id": image_ids,
            "p_bad": np.clip(
                _sigmoid(1.2 * base_latent + generator.normal(0.0, 0.3, size=image_count)),
                1e-3,
                1.0 - 1e-3,
            ),
            "p_critical_miss": np.clip(
                _sigmoid(critical_logit + generator.normal(0.0, 0.3, size=image_count)),
                1e-3,
                1.0 - 1e-3,
            ),
            "effort": np.clip(
                effort_signal + generator.normal(0.0, 0.1, size=image_count),
                0.0,
                1.0,
            ),
        }
    )

    openjev_data: dict[str, object] = {"image_id": image_ids}
    for hypothesis_name in DECISION_HYPOTHESES:
        column_name = f"{DECISION_PROBABILITY_PREFIX}{hypothesis_name}"
        if include_openjev_signal and hypothesis_name == "acceptable":
            probabilities = np.clip(
                _sigmoid(-2.0 * openjev_latent + generator.normal(0.0, 0.25, size=image_count)),
                1e-3,
                1.0 - 1e-3,
            )
        else:
            probabilities = generator.uniform(0.05, 0.95, size=image_count)
        openjev_data[column_name] = probabilities
    openjev_predictions = pd.DataFrame(openjev_data)

    targets = pd.DataFrame(
        {
            "image_id": image_ids,
            "bad": bad_target,
            "critical_miss": critical_target,
            "effort": effort_target,
            "effort_level": effort_level_target,
        }
    )
    return openjev_predictions, base_predictions, targets


def test_openjev_signal_improves_bad_auroc() -> None:
    openjev_predictions, base_predictions, targets = _synthetic_frames(
        image_count=300,
        seed=101,
        include_openjev_signal=True,
    )
    result = decision_stacking(
        openjev_predictions,
        base_predictions,
        targets,
        folds=5,
        repeats=3,
        seed=13,
    )
    gain_bad = result["gain_over_base"]["base_plus_openjev"]["auroc_bad"]
    assert gain_bad["mean"] > 0.05
    assert gain_bad["share_positive"] == 1.0


def test_pure_noise_openjev_has_small_auroc_gain() -> None:
    openjev_predictions, base_predictions, targets = _synthetic_frames(
        image_count=400,
        seed=202,
        include_openjev_signal=False,
    )
    result = decision_stacking(
        openjev_predictions,
        base_predictions,
        targets,
        folds=5,
        repeats=3,
        seed=13,
    )
    gain_bad = result["gain_over_base"]["base_plus_openjev"]["auroc_bad"]
    assert abs(gain_bad["mean"]) < 0.03


def test_output_keys_feature_sets_and_merged_image_count() -> None:
    openjev_predictions, base_predictions, targets = _synthetic_frames(
        image_count=150,
        seed=303,
        include_openjev_signal=True,
    )
    openjev_subset = openjev_predictions.iloc[10:].reset_index(drop=True)
    base_subset = base_predictions.iloc[:-15].reset_index(drop=True)
    expected_merged_count = 150 - 10 - 15

    result = decision_stacking(
        openjev_subset,
        base_subset,
        targets,
        folds=5,
        repeats=3,
        seed=13,
    )

    assert set(result.keys()) == {
        "images",
        "folds",
        "repeats",
        "feature_sets",
        "gain_over_base",
    }
    assert result["images"] == expected_merged_count
    assert result["folds"] == 5
    assert result["repeats"] == 3

    assert set(result["feature_sets"].keys()) == set(FEATURE_SET_NAMES)
    for feature_set_name in FEATURE_SET_NAMES:
        metrics = result["feature_sets"][feature_set_name]
        assert set(metrics.keys()) == set(METRIC_NAMES)
        for metric_name in METRIC_NAMES:
            summary = metrics[metric_name]
            assert set(summary.keys()) == {"mean", "low", "high"}
            assert summary["low"] <= summary["mean"] + 1e-12
            assert summary["mean"] <= summary["high"] + 1e-12

    assert set(result["gain_over_base"].keys()) == {"base_plus_openjev"}
    gain_metrics = result["gain_over_base"]["base_plus_openjev"]
    assert set(gain_metrics.keys()) == set(METRIC_NAMES)
    for metric_name in METRIC_NAMES:
        summary = gain_metrics[metric_name]
        assert set(summary.keys()) == {"mean", "low", "high", "share_positive"}
        assert summary["low"] <= summary["mean"] + 1e-12
        assert summary["mean"] <= summary["high"] + 1e-12
        assert 0.0 <= summary["share_positive"] <= 1.0


def test_fit_effort_cut_points_recovers_target_thresholds() -> None:
    effort_values = np.linspace(0.0, 1.0, 501)
    observed_levels = apply_effort_cut_points(effort_values, 0.2, 0.5)

    low_cut, high_cut = fit_effort_cut_points(effort_values, observed_levels)
    assert low_cut < high_cut
    assert abs(low_cut - 0.2) <= 0.01
    assert abs(high_cut - 0.5) <= 0.01

    recovered_levels = apply_effort_cut_points(effort_values, low_cut, high_cut)
    kappa = effort_level_metrics(observed_levels, recovered_levels)["quadratic_kappa"]
    assert kappa == pytest.approx(1.0)

    generator = np.random.default_rng(404)
    random_effort = generator.uniform(0.0, 1.0, size=500)
    random_levels = apply_effort_cut_points(random_effort, 0.2, 0.5)
    random_low, random_high = fit_effort_cut_points(random_effort, random_levels)
    assert random_low < random_high
    assert abs(random_low - 0.2) <= 0.02
    assert abs(random_high - 0.5) <= 0.02


def test_decision_variant_replaces_decision_columns_out_of_fold():
    from alce.evaluation.openjev_decision import (
        DECISION_VARIANT_REPLACED_COLUMNS,
        decision_variant_predictions,
    )

    generator = np.random.default_rng(3)
    frames = {}
    openjev = {}
    rows = []
    for split, count in (("estimator_val", 400), ("calibration", 200)):
        image_ids = [f"{split}_{index}" for index in range(count)]
        signal = generator.normal(size=count)
        effort = np.clip(0.3 + 0.15 * signal + generator.normal(0, 0.05, count), 0, 1)
        frames[split] = pd.DataFrame(
            {
                "image_id": image_ids,
                "p_bad": np.full(count, 0.3),
                "p_critical_miss": np.full(count, 0.1),
                "effort": np.full(count, 0.3),
                "effort_level": np.full(count, "Medium"),
                "bad": np.zeros(count, dtype=int),
                "cost_correction": np.arange(count, dtype=float),
            }
        )
        openjev[split] = pd.DataFrame(
            {
                "image_id": image_ids,
                DECISION_PROBABILITY_PREFIX + "acceptable": 1 / (1 + np.exp(signal)),
                DECISION_PROBABILITY_PREFIX + "effort_high": 1 / (1 + np.exp(-signal)),
            }
        )
        levels = np.where(effort <= 0.2, "Low", np.where(effort <= 0.5, "Medium", "High"))
        rows.append(
            pd.DataFrame(
                {
                    "image_id": image_ids,
                    "bad": (signal + generator.normal(0, 0.5, count) > 0.5).astype(int),
                    "critical_miss": (signal > 1.2).astype(int),
                    "effort": effort,
                    "effort_level": levels,
                }
            )
        )
    targets = pd.concat(rows, ignore_index=True)
    result = decision_variant_predictions(frames, openjev, targets, folds=4)
    for split, frame in result.items():
        assert len(frame) == len(frames[split])
        assert set(DECISION_VARIANT_REPLACED_COLUMNS) <= set(frame.columns)
        assert not any(c.startswith(DECISION_PROBABILITY_PREFIX) for c in frame.columns)
        assert frame["cost_correction"].tolist() == frames[split]["cost_correction"].tolist()
        assert frame["p_bad"].between(0, 1).all()
        merged = frame.merge(targets, on="image_id", suffixes=("", "_target"))
        assert roc_auc_score(merged["bad_target"], merged["p_bad"]) > 0.75
        assert set(frame["effort_level"]) <= {"Low", "Medium", "High"}


def test_decision_override_keeps_base_columns_and_order():
    from alce.pipeline import with_decision_override

    predictions = pd.DataFrame(
        {"image_id": ["a", "b", "c"], "p_bad": [0.1, 0.2, 0.3], "delta_low": [1.0, 2.0, 3.0]}
    )
    override = pd.DataFrame({"image_id": ["c", "a"], "p_bad": [0.9, 0.8]})
    result = with_decision_override(predictions, override)
    assert list(result.columns) == ["image_id", "p_bad", "delta_low"]
    assert dict(zip(result["image_id"], result["p_bad"], strict=True)) == {"a": 0.8, "c": 0.9}
    assert dict(zip(result["image_id"], result["delta_low"], strict=True)) == {"a": 1.0, "c": 3.0}


def test_decision_feature_matrix_base_control_has_no_openjev_columns():
    import pandas as pd

    from alce.evaluation.openjev_decision import _decision_feature_matrix

    frame = pd.DataFrame(
        {
            "p_bad": [0.2, 0.8],
            "p_critical_miss": [0.1, 0.4],
            "effort": [0.1, 0.6],
            "openjev_decision__p_acceptable": [0.7, 0.2],
        }
    )
    assert _decision_feature_matrix(frame, "base").shape == (2, 3)
    assert _decision_feature_matrix(frame, "base_plus_openjev").shape == (2, 4)
    assert _decision_feature_matrix(frame, "openjev").shape == (2, 1)
