import numpy as np
import pytest

from alce.estimators.probability_calibration import (
    LogisticCalibration,
    fit_logistic_calibration,
    fit_probability_calibration,
)


def test_logistic_calibration_recovers_a_known_map_and_keeps_order():
    random_generator = np.random.default_rng(0)
    raw = random_generator.uniform(0.01, 0.99, 20000)
    logit = np.log(raw / (1 - raw))
    true_probability = 1 / (1 + np.exp(-(0.6 * logit + 0.4)))
    observed = (random_generator.uniform(size=raw.size) < true_probability).astype(float)

    calibration = fit_logistic_calibration(raw, observed)

    assert calibration.slope == pytest.approx(0.6, abs=0.05)
    assert calibration.intercept == pytest.approx(0.4, abs=0.05)
    calibrated = calibration(np.sort(raw))
    assert np.all(np.diff(calibrated) > 0)  # strictly increasing: no ties, ranking kept
    assert len(np.unique(calibration(raw))) == len(np.unique(raw))


def test_logistic_calibration_round_trips_and_handles_edges():
    calibration = LogisticCalibration(0.8, -0.2)
    assert LogisticCalibration.from_dict(calibration.to_dict()) == calibration
    values = calibration(np.array([0.0, 0.5, 1.0]))
    assert np.isfinite(values).all() and (values > 0).all() and (values < 1).all()


def test_fit_probability_calibration_dispatches_and_rejects_unknown_methods():
    raw = np.array([0.1, 0.2, 0.7, 0.9])
    observed = np.array([0.0, 1.0, 0.0, 1.0])
    assert isinstance(fit_probability_calibration("logistic", raw, observed), LogisticCalibration)
    assert len(fit_probability_calibration("isotonic", raw, observed).input_points) == 4
    with pytest.raises(ValueError):
        fit_probability_calibration("beta", raw, observed)
