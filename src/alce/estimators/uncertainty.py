"""Conformalized quantile regression for the simulated benefit Delta (PROJECT_PLAN §6.5).

LightGBM predicts q_low, q_high (e.g. P05 / P95) of proxy_delta. On an independent calibration
set, score_i = max(q_low_i - y_i, y_i - q_high_i); with n scores and coverage 1 - alpha the
offset is the ceil((n + 1)(1 - alpha))-th smallest score, and the interval is
[q_low - offset, q_high + offset] (Romano et al., 2019). If that rank exceeds n, the offset is
infinite: the interval is unbounded rather than falsely narrow.

The interval covers the proxy target only, under exchangeability; never human time, and not
under domain shift (coverage is reported per domain).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


def conformal_quantile(scores, coverage: float) -> float:
    """The ceil((n + 1) * coverage)-th smallest score; +inf if that rank exceeds n."""
    scores = np.sort(np.asarray(scores, dtype=np.float64))
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be strictly between 0 and 1")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    # the tolerance stops float noise from rounding up, e.g. 20 * 0.9 = 18.000000000000004
    rank = math.ceil((len(scores) + 1) * coverage - 1e-9)
    if rank > len(scores):
        return math.inf
    return float(scores[rank - 1])


@dataclass(frozen=True)
class ConformalInterval:
    coverage: float
    offset: float
    calibration_count: int

    def __call__(self, lower, upper) -> tuple[np.ndarray, np.ndarray]:
        lower = np.asarray(lower, dtype=np.float64)
        upper = np.asarray(upper, dtype=np.float64)
        offset = max(0.0, self.offset)
        return np.minimum(lower, upper) - offset, np.maximum(lower, upper) + offset

    def to_dict(self) -> dict:
        return {
            "coverage": self.coverage,
            "offset": self.offset,
            "calibration_count": self.calibration_count,
        }

    @classmethod
    def from_dict(cls, values: Mapping) -> ConformalInterval:
        return cls(
            float(values["coverage"]), float(values["offset"]), int(values["calibration_count"])
        )


def fit_conformal_interval(lower, upper, observed, coverage: float) -> ConformalInterval:
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    if not (lower.shape == upper.shape == observed.shape):
        raise ValueError("lower, upper and observed need the same shape")
    # quantile crossing: order each pair before scoring
    lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)
    # Expansion-only CQR: an offset learned on broad intervals cannot invert narrow ones.
    scores = np.maximum(0.0, np.maximum(lower - observed, observed - upper))
    return ConformalInterval(coverage, conformal_quantile(scores, coverage), len(scores))


def interval_coverage_and_width(lower, upper, observed) -> dict[str, float]:
    lower, upper, observed = (np.asarray(value, np.float64) for value in (lower, upper, observed))
    return {
        "coverage": float(((observed >= lower) & (observed <= upper)).mean()),
        "mean_width": float((upper - lower).mean()),
    }
