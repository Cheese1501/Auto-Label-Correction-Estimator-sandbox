"""P5-T2: conformal risk control for τ_accept (PROJECT_PLAN §11 test_crc)."""

import json
import math

import numpy as np
import pytest

from alce.calibration.crc import (
    AcceptThreshold,
    choose_tau_accept,
    conformal_bound,
    empirical_risk,
    residual_error,
)


def synthetic_calibration(count: int, seed: int = 0):
    """Higher score -> smaller residual error, with noise."""
    random = np.random.default_rng(seed)
    scores = random.uniform(0, 1, count)
    losses = np.clip((1 - scores) ** 2 + random.normal(0, 0.05, count), 0, 1)
    return scores, losses


def test_residual_error_formula():
    errors = residual_error(
        fp=[0, 2, 1], fn=[0, 1, 0], n_loc=[0, 1, 0], n_cls=[0, 0, 0], n_gt=[5, 4, 0]
    )
    np.testing.assert_allclose(errors, [0.0, 4 / 6, 1.0])  # 3rd: 1 FP on an empty image


def test_empirical_risk_never_increases_with_tau():
    scores, losses = synthetic_calibration(500)
    thresholds = np.linspace(-0.1, 1.1, 241)
    risk = empirical_risk(scores, losses, thresholds)
    assert (np.diff(risk) <= 1e-12).all()
    assert risk[0] == pytest.approx(losses.mean()) and risk[-1] == 0.0


def test_chosen_tau_satisfies_the_bound_and_is_minimal():
    scores, losses = synthetic_calibration(2000)
    threshold = choose_tau_accept(scores, losses, alpha=0.02)
    n = len(scores)
    risk = empirical_risk(scores, losses, [threshold.tau_accept])[0]
    assert risk == pytest.approx(threshold.empirical_risk)
    assert n / (n + 1) * risk + 1 / (n + 1) <= 0.02
    assert 0 < threshold.accepted_fraction < 1
    # the next lower observed score breaks the bound
    lower = scores[scores < threshold.tau_accept].max()
    assert conformal_bound(empirical_risk(scores, losses, [lower])[0], n) > 0.02


def test_guarantee_holds_on_new_images():
    """Average over many calibration draws: E[1[accepted] ℓ] on fresh images <= α."""
    realised = []
    for seed in range(200):
        scores, losses = synthetic_calibration(300, seed)
        tau = choose_tau_accept(scores, losses, alpha=0.05).tau_accept
        new_scores, new_losses = synthetic_calibration(2000, seed + 10_000)
        realised.append(((new_scores >= tau) * new_losses).mean())
    assert np.mean(realised) <= 0.05


def test_too_few_images_accept_nothing():
    # n = 10: even R̂ = 0 gives a bound of 1/11 > 0.02
    threshold = choose_tau_accept(np.linspace(0, 1, 10), np.zeros(10), alpha=0.02)
    assert math.isinf(threshold.tau_accept) and threshold.accepted_fraction == 0.0


def test_ineligible_images_are_never_accepted():
    scores = np.array([0.95, 0.9, 0.5, 0.2] * 50)
    losses = np.array([0.0, 0.5, 0.02, 0.9] * 50)
    eligible = np.array([True, False, True, True] * 50)  # the 0.9 images: person risk
    plain = choose_tau_accept(scores, losses, alpha=0.05)
    gated = choose_tau_accept(scores, losses, alpha=0.05, eligible=eligible)
    assert plain.tau_accept == pytest.approx(0.95)  # accepting 0.9 adds its 0.5 errors
    assert plain.accepted_fraction == pytest.approx(0.25)
    # the 0.9 images can never be accepted, so the threshold can go down to 0.5
    assert gated.tau_accept == pytest.approx(0.5) and gated.accepted_fraction == pytest.approx(0.5)
    assert gated.bound <= 0.05


def test_invalid_inputs_are_refused():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        choose_tau_accept([0.5], [1.5], alpha=0.1)
    with pytest.raises(ValueError, match="alpha"):
        choose_tau_accept([0.5], [0.1], alpha=0.0)


def test_threshold_round_trip_through_json():
    scores, losses = synthetic_calibration(1000)
    for threshold in (
        choose_tau_accept(scores, losses, alpha=0.02),
        choose_tau_accept(scores[:5], losses[:5], alpha=0.02),  # +inf
    ):
        again = AcceptThreshold.from_dict(json.loads(json.dumps(threshold.to_dict())))
        assert again == threshold
