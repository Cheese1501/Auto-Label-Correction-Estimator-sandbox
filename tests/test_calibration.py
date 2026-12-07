"""P5-T2: isotonic calibration of q_hat and CQR bound of t90."""

import json

import numpy as np
import pytest

from alce.calibration.cqr import (
    ConformalUpperBound,
    conformal_quantile,
    fit_conformal_upper_bound,
)
from alce.calibration.isotonic import (
    IsotonicCalibration,
    fit_isotonic_calibration,
    pool_adjacent_violators,
    split_calibration_ids,
)

# ---- isotonic --------------------------------------------------------------------------------


def test_pool_adjacent_violators_hand_example():
    fitted = pool_adjacent_violators(np.array([1.0, 3.0, 2.0, 4.0, 0.0]), np.ones(5))
    np.testing.assert_allclose(fitted, [1.0, 2.25, 2.25, 2.25, 2.25])
    weighted = pool_adjacent_violators(np.array([3.0, 1.0]), np.array([1.0, 3.0]))
    np.testing.assert_allclose(weighted, [1.5, 1.5])


def test_isotonic_fit_is_monotone_and_reduces_error():
    random = np.random.default_rng(0)
    predicted = random.uniform(0, 1, 2000)
    observed = np.clip(predicted**2 + random.normal(0, 0.05, 2000), 0, 1)  # over-confident
    calibration = fit_isotonic_calibration(predicted, observed)
    grid = np.linspace(-0.5, 1.5, 401)
    calibrated = calibration(grid)
    assert (np.diff(calibrated) >= -1e-12).all()
    assert calibrated.min() >= 0 and calibrated.max() <= 1
    before = np.abs(predicted - observed).mean()
    after = np.abs(calibration(predicted) - observed).mean()
    assert after < 0.6 * before


def test_isotonic_pools_equal_predictions_and_round_trips():
    calibration = fit_isotonic_calibration([0.2, 0.2, 0.8], [0.0, 1.0, 0.9])
    np.testing.assert_allclose(calibration.input_points, [0.2, 0.8])
    np.testing.assert_allclose(calibration.output_points, [0.5, 0.9])
    assert calibration(0.5) == pytest.approx(0.7)  # linear between the points
    again = IsotonicCalibration.from_dict(json.loads(json.dumps(calibration.to_dict())))
    np.testing.assert_allclose(again([0.1, 0.5, 0.9]), calibration([0.1, 0.5, 0.9]))
    with pytest.raises(ValueError):
        fit_isotonic_calibration([], [])


def test_calibration_split_is_disjoint_and_reproducible():
    image_ids = [f"image{index:04d}" for index in range(2000)]
    isotonic_ids, conformal_ids = split_calibration_ids(image_ids, 0.5, seed=0)
    assert len(isotonic_ids) == len(conformal_ids) == 1000
    assert not set(isotonic_ids) & set(conformal_ids)
    assert set(isotonic_ids) | set(conformal_ids) == set(image_ids)
    shuffled = list(reversed(image_ids))
    assert split_calibration_ids(shuffled, 0.5, seed=0) == (isotonic_ids, conformal_ids)


# ---- CQR -------------------------------------------------------------------------------------


def test_conformal_quantile_rank():
    scores = np.arange(1.0, 20.0)  # n = 19: ceil(20 * 0.9) = 18th smallest
    assert conformal_quantile(scores, 0.9) == 18.0
    with pytest.raises(ValueError, match="at least 9"):
        conformal_quantile(np.arange(5.0), 0.9)


def test_cqr_reaches_the_coverage_on_new_images():
    def draw(count, seed):
        random = np.random.default_rng(seed)
        median = random.lognormal(5, 0.5, count)
        actual = median * random.lognormal(0, 0.6, count)
        return median * 1.2, actual  # t90 far too narrow: covers ~62%

    coverages = []
    for seed in range(50):
        predicted, actual = draw(1000, seed)
        bound = fit_conformal_upper_bound(predicted, actual, coverage=0.9)
        assert bound.log_offset > 0  # widened
        new_predicted, new_actual = draw(5000, seed + 1000)
        coverages.append((new_actual <= bound(new_predicted)).mean())
    # expected coverage ceil(1001 * 0.9) / 1001 = 0.9001; 50 draws: standard error ~0.0013
    assert 0.896 <= np.mean(coverages) <= 0.91


def test_cqr_shrinks_a_too_wide_bound_and_round_trips():
    predicted = np.full(500, 1000.0)
    actual = np.random.default_rng(0).uniform(10, 100, 500)
    bound = fit_conformal_upper_bound(predicted, actual, coverage=0.9)
    assert bound.log_offset < 0 and bound(1000.0) < 100
    again = ConformalUpperBound.from_dict(json.loads(json.dumps(bound.to_dict())))
    assert again == bound
