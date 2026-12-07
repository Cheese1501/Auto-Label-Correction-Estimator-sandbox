"""Isotonic calibration of probabilities: p_bad of the estimator (fitted on out-of-fold
predictions of estimator_train) and Jev judgments (fitted on development data), PROJECT_PLAN
§6.4, §6.6. Vendor or model probabilities are never assumed calibrated on BDD100K.

A non-decreasing map fitted by pool-adjacent-violators (PAV), applied by linear interpolation
between the fitted points and held flat outside them. Plain numpy.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


def pool_adjacent_violators(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted least-squares non-decreasing fit of `values` (already in input order)."""
    block_means: list[float] = []
    block_weights: list[float] = []
    block_lengths: list[int] = []
    for value, weight in zip(values, weights, strict=True):
        block_means.append(float(value))
        block_weights.append(float(weight))
        block_lengths.append(1)
        # merge backwards while the last two blocks violate the order
        while len(block_means) > 1 and block_means[-2] > block_means[-1]:
            weight_sum = block_weights[-2] + block_weights[-1]
            merged = (
                block_means[-2] * block_weights[-2] + block_means[-1] * block_weights[-1]
            ) / weight_sum
            length = block_lengths[-2] + block_lengths[-1]
            del block_means[-1], block_weights[-1], block_lengths[-1]
            block_means[-1], block_weights[-1], block_lengths[-1] = merged, weight_sum, length
    return np.repeat(block_means, block_lengths)


@dataclass(frozen=True)
class IsotonicCalibration:
    input_points: np.ndarray  # strictly increasing q_hat values
    output_points: np.ndarray  # non-decreasing calibrated values

    def __call__(self, values) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        return np.interp(values, self.input_points, self.output_points)

    def to_dict(self) -> dict:
        return {
            "input_points": self.input_points.tolist(),
            "output_points": self.output_points.tolist(),
        }

    @classmethod
    def from_dict(cls, values: Mapping) -> IsotonicCalibration:
        return cls(
            np.asarray(values["input_points"], dtype=np.float64),
            np.asarray(values["output_points"], dtype=np.float64),
        )


def fit_isotonic_calibration(
    predicted,
    observed,
    weights=None,
    lower: float = 0.0,
    upper: float = 1.0,
) -> IsotonicCalibration:
    """Fit q_cal = f(q_hat), f non-decreasing, clipped to [lower, upper].

    Equal predictions are pooled first (weighted mean of their observations), so each input
    point appears once and the map is a function.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    weights = np.ones_like(predicted) if weights is None else np.asarray(weights, np.float64)
    if not (len(predicted) == len(observed) == len(weights)) or len(predicted) == 0:
        raise ValueError("predicted, observed and weights need the same, non-zero length")
    if not (np.isfinite(predicted).all() and np.isfinite(observed).all()):
        raise ValueError("predicted and observed must be finite")
    if (weights <= 0).any():
        raise ValueError("weights must be positive")
    unique_inputs, group = np.unique(predicted, return_inverse=True)
    group_weights = np.bincount(group, weights=weights)
    group_means = np.bincount(group, weights=weights * observed) / group_weights
    fitted = pool_adjacent_violators(group_means, group_weights)
    return IsotonicCalibration(unique_inputs, np.clip(fitted, lower, upper))
