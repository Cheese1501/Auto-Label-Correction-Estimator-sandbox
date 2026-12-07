"""Conformalized quantile regression for the P90 correction time: t90 -> t90_cqr (P5-T2).

The Student's t90 head is trained with a pinball loss, but nothing guarantees that 90% of
real times fall under it. CQR (Romano et al., 2019), one-sided: on held-out images the
conformity score is s_i = log1p(t_i) - log1p(t90_i) (how far the time exceeds the bound, in
log space because times are skewed and the head predicts log1p seconds); with n scores and
target coverage 1 - β, the offset is the ceil((n + 1)(1 - β))-th smallest score, and
t90_cqr = expm1(log1p(t90) + offset). For exchangeable images,
P(t <= t90_cqr) >= 1 - β. The offset can be negative (t90 too wide): the bound then shrinks.

Which images and which times this is fitted on (calib proxies vs measured pilot times) is
decided in P5-T3 (PROJECT_PLAN §14); this module only does the arithmetic.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


def conformal_quantile(scores, coverage: float) -> float:
    """The ceil((n + 1) · coverage)-th smallest score (finite-sample corrected quantile)."""
    scores = np.sort(np.asarray(scores, dtype=np.float64))
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be strictly between 0 and 1")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    # the tolerance stops float noise from rounding up, e.g. 20 * 0.9 = 18.000000000000004
    rank = math.ceil((len(scores) + 1) * coverage - 1e-9)
    if rank > len(scores):
        minimum = math.ceil(coverage / (1.0 - coverage) - 1e-9)
        raise ValueError(f"coverage {coverage} needs at least {minimum} images, got {len(scores)}")
    return float(scores[rank - 1])


@dataclass(frozen=True)
class ConformalUpperBound:
    coverage: float
    log_offset: float  # added to log1p(t90)
    calibration_count: int

    def __call__(self, upper_quantile_seconds) -> np.ndarray:
        bound = np.log1p(np.asarray(upper_quantile_seconds, dtype=np.float64)) + self.log_offset
        return np.maximum(np.expm1(bound), 0.0)

    def to_dict(self) -> dict:
        return {
            "coverage": self.coverage,
            "log_offset": self.log_offset,
            "calibration_count": self.calibration_count,
        }

    @classmethod
    def from_dict(cls, values: Mapping) -> ConformalUpperBound:
        return cls(
            float(values["coverage"]),
            float(values["log_offset"]),
            int(values["calibration_count"]),
        )


def fit_conformal_upper_bound(
    predicted_upper_seconds, observed_seconds, coverage: float
) -> ConformalUpperBound:
    predicted = np.asarray(predicted_upper_seconds, dtype=np.float64)
    observed = np.asarray(observed_seconds, dtype=np.float64)
    if predicted.shape != observed.shape:
        raise ValueError("predicted and observed times need the same shape")
    if (predicted < 0).any() or (observed < 0).any():
        raise ValueError("times must be non-negative seconds")
    scores = np.log1p(observed) - np.log1p(predicted)
    return ConformalUpperBound(coverage, conformal_quantile(scores, coverage), len(scores))
