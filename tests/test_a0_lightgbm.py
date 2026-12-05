"""P1-T5: A0 LightGBM baseline on synthetic data."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from alce.baseline.a0_lightgbm import (
    A0Parameters,
    evaluate_predictions,
    summarize_a0,
    train_and_evaluate_a0,
)
from alce.data.splits import LeakError, Splits
from alce.features.image_statistics import IMAGE_STATISTICS_FEATURE_NAMES

pytest.importorskip("lightgbm")

PARAMETERS = replace(
    A0Parameters.from_configuration(), maximum_boosting_rounds=300, learning_rate=0.1
)


def _synthetic_data(image_count: int = 1200):
    random_generator = np.random.default_rng(0)
    image_ids = [f"image-{index:05d}" for index in range(image_count)]
    features = pd.DataFrame(
        random_generator.random((image_count, 64)),
        index=image_ids,
        columns=list(IMAGE_STATISTICS_FEATURE_NAMES),
    )
    signal = features["prelabel_count"] - features["o2m_unmatched_confident_count"]
    targets = pd.DataFrame(
        {
            "q_proxy": 1 / (1 + np.exp(-3 * signal)),
            "t_proxy": 10 + 200 * features["o2m_unmatched_confident_count"],
        },
        index=image_ids,
    )
    boundaries = [round(image_count * fraction) for fraction in (2 / 3, 3 / 4, 0.8, 5 / 6)]
    splits = Splits.from_id_lists(
        {
            "stage1_ids": image_ids[: boundaries[0]],
            "stage1_val_ids": image_ids[boundaries[0] : boundaries[1]],
            "pilot_train_ids": image_ids[boundaries[1] : boundaries[2]],
            "pilot_test_ids": image_ids[boundaries[2] : boundaries[3]],
            "calib_ids": image_ids[boundaries[3] :],
        },
        created_at="t",
    )
    return features, targets, splits


def test_evaluate_predictions():
    metrics = evaluate_predictions(np.array([1.0, 2.0, 3.0]), np.array([1.5, 2.5, 3.5]))
    assert metrics == {"spearman": pytest.approx(1.0), "mae": pytest.approx(0.5)}


def test_a0_learns_signal_and_reports_on_stage1_val():
    features, targets, splits = _synthetic_data()
    result = train_and_evaluate_a0(features, targets, splits, PARAMETERS)
    assert result.metrics["sizes"] == {"training": 720, "early_stopping": 80, "validation": 100}
    assert sorted(result.validation_predictions["image_id"]) == sorted(splits.stage1_val_ids)
    for target_name in ("q_proxy", "t_proxy"):
        metrics = result.metrics[target_name]
        assert metrics["spearman"] > 0.8
        assert metrics["mae"] < metrics["constant_mae"]
    assert (result.validation_predictions["q_proxy_predicted"].between(0, 1)).all()
    assert "stage1_val_ids" in summarize_a0(result)


def test_a0_is_deterministic():
    features, targets, splits = _synthetic_data(600)
    first = train_and_evaluate_a0(features, targets, splits, PARAMETERS)
    second = train_and_evaluate_a0(features, targets, splits, PARAMETERS)
    pd.testing.assert_frame_equal(first.validation_predictions, second.validation_predictions)


def test_a0_refuses_leaking_splits():
    features, targets, splits = _synthetic_data(600)
    leaking = replace(splits, stage1_ids=(*splits.stage1_ids, splits.pilot_test_ids[0]))
    with pytest.raises(LeakError):
        train_and_evaluate_a0(features, targets, leaking, PARAMETERS)
