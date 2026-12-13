import numpy as np
import pandas as pd
import pytest

from alce.evaluation.workload import (
    batch_coverage_check,
    batch_total_interval,
    predicted_route_seconds,
)
from alce.simulator.cost import QuickReview


def test_predicted_route_seconds_per_route():
    estimates = pd.DataFrame(
        {
            "cost_correction": [10.0, 10.0, 10.0],
            "cost_manual": [20.0, 20.0, 20.0],
            "p_bad": [0.5, 0.5, 0.5],
            "n_pred": [2, 2, 2],
        }
    )
    review = QuickReview(image_seconds=3.0, box_seconds=0.5, catch_rate=0.5)
    seconds = predicted_route_seconds(
        estimates, ["ACCEPT", "CORRECTION", "MANUAL"], review, false_acceptance_penalty=2.0
    )
    assert seconds[0] == pytest.approx(4.0 + 0.5 * 10.0 * (0.5 + 0.5 * 2.0))
    assert list(seconds[1:]) == [10.0, 20.0]


def test_batch_interval_covers_on_exchangeable_data():
    random_generator = np.random.default_rng(0)
    predicted = random_generator.uniform(50, 150, 2000)
    actual = predicted + random_generator.normal(0, 30, 2000)
    interval = batch_total_interval(predicted[:100], actual[100:] - predicted[100:])
    assert interval["lower"] < interval["predicted_seconds"] < interval["upper"]
    check = batch_coverage_check(predicted, actual, batch_size=100, repetitions=100)
    assert 0.8 <= check["coverage"] <= 0.98
    with pytest.raises(ValueError):
        batch_coverage_check(predicted, actual, batch_size=5000)


def test_batch_interval_without_residuals():
    interval = batch_total_interval([1.0, 2.0], [])
    assert interval["predicted_seconds"] == 3.0 and np.isnan(interval["upper"])
