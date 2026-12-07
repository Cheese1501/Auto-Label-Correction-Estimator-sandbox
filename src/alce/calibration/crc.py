"""Conformal risk control for the Auto-Accept threshold τ_accept (PROJECT_PLAN §8, P5-T2).

Per image the residual error left if it is auto-accepted:
    ℓ_i = (FP + FN + n_loc + n_cls) / max(1, n_GT + FP)        in [0, 1]
On n calibration images (not used to fit the model nor the isotonic map):
    R̂(τ) = (1/n) Σ_i 1[q_cal_i >= τ] · ℓ_i                    non-increasing in τ
    τ_accept = min{ τ : (n/(n+1)) · R̂(τ) + 1/(n+1) <= α }
so that, for a new exchangeable image, E[1[accepted] · ℓ] <= α (Angelopoulos et al., 2022,
loss bounded by B = 1).

Images that may never be auto-accepted (p_fn_person > π_max) can be passed as not
`eligible`: they never count as accepted, which matches the routing rule and keeps the
guarantee (the accept set is still monotone in τ).

τ is searched over the observed scores: any τ between two neighbouring scores accepts the
same images as the upper one, so the smallest valid observed score is returned. When no
score is valid (too few images for α), τ_accept = +inf: nothing is auto-accepted.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


def residual_error(fp, fn, n_loc, n_cls, n_gt) -> np.ndarray:
    """ℓ_i of §8 per image (arrays of counts; n_gt after removing the ignore regions)."""
    fp, fn, n_loc, n_cls, n_gt = (
        np.asarray(value, dtype=np.float64) for value in (fp, fn, n_loc, n_cls, n_gt)
    )
    return (fp + fn + n_loc + n_cls) / np.maximum(1.0, n_gt + fp)


def _checked(scores, losses, eligible) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = np.asarray(scores, dtype=np.float64)
    losses = np.asarray(losses, dtype=np.float64)
    eligible = np.ones(scores.shape, dtype=bool) if eligible is None else np.asarray(eligible, bool)
    if not (scores.shape == losses.shape == eligible.shape) or scores.ndim != 1:
        raise ValueError("scores, losses and eligible must be 1-D arrays of the same length")
    if len(scores) == 0:
        raise ValueError("no calibration image")
    if not (np.isfinite(scores).all() and np.isfinite(losses).all()):
        raise ValueError("scores and losses must be finite")
    if (losses < 0).any() or (losses > 1).any():
        raise ValueError("losses must lie in [0, 1] (CRC bound B = 1)")
    return scores, losses, eligible


def empirical_risk(scores, losses, thresholds, eligible=None) -> np.ndarray:
    """R̂(τ) for each τ in `thresholds`."""
    scores, losses, eligible = _checked(scores, losses, eligible)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    accepted = eligible[None, :] & (scores[None, :] >= thresholds.reshape(-1, 1))
    return (accepted * losses[None, :]).sum(axis=1) / len(scores)


def conformal_bound(risk, calibration_count: int):
    """(n/(n+1)) · R̂ + 1/(n+1): the quantity compared with α."""
    n = calibration_count
    return n / (n + 1) * np.asarray(risk, dtype=np.float64) + 1.0 / (n + 1)


@dataclass(frozen=True)
class AcceptThreshold:
    tau_accept: float  # +inf: nothing is auto-accepted
    alpha: float
    calibration_count: int
    empirical_risk: float  # R̂(τ_accept)
    bound: float  # (n/(n+1)) R̂(τ_accept) + 1/(n+1) <= alpha
    accepted_fraction: float  # share of calibration images auto-accepted at τ_accept

    def to_dict(self) -> dict:
        values = dict(self.__dict__)
        values["tau_accept"] = None if math.isinf(self.tau_accept) else self.tau_accept
        return values

    @classmethod
    def from_dict(cls, values: Mapping) -> AcceptThreshold:
        values = dict(values)
        if values["tau_accept"] is None:
            values["tau_accept"] = math.inf
        return cls(**values)


def choose_tau_accept(scores, losses, alpha: float, eligible=None) -> AcceptThreshold:
    """Smallest τ (among observed eligible scores) whose conformal bound is <= α."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    scores, losses, eligible = _checked(scores, losses, eligible)
    n = len(scores)
    candidates = np.unique(scores[eligible])  # ascending
    # R̂ at each candidate via a suffix sum over the eligible images sorted by score
    order = np.argsort(scores[eligible], kind="stable")
    sorted_scores = scores[eligible][order]
    suffix_losses = np.concatenate([np.cumsum(losses[eligible][order][::-1])[::-1], [0.0]])
    first_accepted = np.searchsorted(sorted_scores, candidates, side="left")
    risks = suffix_losses[first_accepted] / n
    valid = conformal_bound(risks, n) <= alpha
    if valid.any():
        index = int(np.argmax(valid))  # R̂ non-increasing: valid is False...False True...True
        tau = float(candidates[index])
        risk = float(risks[index])
        accepted = float((eligible & (scores >= tau)).mean())
    else:
        tau, risk, accepted = math.inf, 0.0, 0.0
    return AcceptThreshold(
        tau_accept=tau,
        alpha=alpha,
        calibration_count=n,
        empirical_risk=risk,
        bound=float(conformal_bound(risk, n)),
        accepted_fraction=accepted,
    )
