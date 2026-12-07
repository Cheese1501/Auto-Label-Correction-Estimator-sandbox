"""Isotonic calibration of the Student quality score: q_hat -> q_cal (PROJECT_PLAN §7, P5-T2).

A non-decreasing map fitted by pool-adjacent-violators (PAV) on (q_hat, q_proxy) pairs,
then applied by linear interpolation between the fitted points (as scikit-learn does) and held
flat outside them. Plain numpy, so the service needs no scikit-learn; the map is saved as two
lists of numbers next to the model.

The CRC threshold (crc.py) must be chosen on images that did not fit this map, otherwise
its guarantee no longer holds: `split_calibration_ids` keeps the two apart.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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


def split_calibration_ids(
    image_ids: Sequence[str], isotonic_fraction: float, seed: int
) -> tuple[list[str], list[str]]:
    """calib_ids -> (ids fitting the isotonic map, ids choosing τ_accept by CRC), disjoint.

    Seeded and independent of the input order (ids are sorted first).
    """
    if not 0.0 < isotonic_fraction < 1.0:
        raise ValueError("isotonic_fraction must be strictly between 0 and 1")
    ordered = sorted(image_ids)
    permutation = np.random.default_rng(seed).permutation(len(ordered))
    isotonic_count = round(len(ordered) * isotonic_fraction)
    isotonic_ids = sorted(ordered[index] for index in permutation[:isotonic_count])
    conformal_ids = sorted(ordered[index] for index in permutation[isotonic_count:])
    return isotonic_ids, conformal_ids
