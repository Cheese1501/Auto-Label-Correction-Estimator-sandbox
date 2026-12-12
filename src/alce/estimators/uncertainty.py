"""Conformalized quantile regression for Delta and effort E (PROJECT_PLAN §6.5).

LightGBM predicts q_low, q_high (e.g. P05 / P95). On an independent calibration set,
score_i = max(0, q_low_i - y_i, y_i - q_high_i); with n scores and coverage 1 - alpha the
offset is the ceil((n + 1)(1 - alpha))-th smallest score, and the interval is
[q_low - offset, q_high + offset] (Romano et al., 2019). If that rank exceeds n, the offset is
infinite: the interval is unbounded rather than falsely narrow.

For the effort index E in [0, 1], `GroupConformalInterval` computes a separate offset per
inference-safe image group (Mondrian / group-conditional CQR: dark vs bright x sparse vs dense)
so coverage holds for night and sparse images as well as on average. Small calibration groups
fall back to the pooled offset.

The intervals cover the proxy target only, under exchangeability; never human time, and not
under domain shift (coverage is reported per domain).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

BRIGHTNESS_COLUMN = "image_statistics__brightness_mean"
PRELABEL_COUNT_COLUMN = "box_geometry__prelabel_count"
UNCERTAINTY_GROUPS = ("dark/sparse", "dark/dense", "bright/sparse", "bright/dense")
DEFAULT_DARK_BRIGHTNESS_MAXIMUM = 0.22
DEFAULT_SPARSE_PRELABEL_MAXIMUM = 5
DEFAULT_MINIMUM_GROUP_SIZE = 100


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


def _as_float_array(values) -> np.ndarray:
    if isinstance(values, pd.Series):
        return values.to_numpy(dtype=np.float64, na_value=np.nan)
    return np.asarray(values, dtype=np.float64)


def _serialize_offset(value: float) -> float | str:
    return "inf" if math.isinf(value) else float(value)


def _deserialize_offset(value: float | str | None) -> float:
    if value is None or value == "inf":
        return math.inf
    return float(value)


def effort_interval_configuration() -> dict[str, float | int]:
    """Thresholds and minimum group size from configs/estimator.yaml (`effort_interval`)."""
    from alce.configuration import load_configuration

    values = load_configuration("estimator").get("effort_interval", {})
    return {
        "dark_brightness_maximum": float(
            values.get("dark_brightness_maximum", DEFAULT_DARK_BRIGHTNESS_MAXIMUM)
        ),
        "sparse_prelabel_maximum": int(
            values.get("sparse_prelabel_maximum", DEFAULT_SPARSE_PRELABEL_MAXIMUM)
        ),
        "minimum_group_size": int(values.get("minimum_group_size", DEFAULT_MINIMUM_GROUP_SIZE)),
    }


def uncertainty_group_labels(
    brightness_mean,
    prelabel_count,
    dark_brightness_maximum: float,
    sparse_prelabel_maximum: int,
) -> np.ndarray:
    """Group each image into dark/bright x sparse/dense without GT or metadata.

    brightness_mean < dark_brightness_maximum -> "dark" (missing counts as dark);
    prelabel_count <= sparse_prelabel_maximum -> "sparse" (missing counts as sparse).
    """
    brightness = _as_float_array(brightness_mean)
    count = _as_float_array(prelabel_count)
    if brightness.shape != count.shape:
        raise ValueError("brightness_mean and prelabel_count need the same shape")
    is_bright = brightness >= dark_brightness_maximum  # NaN -> False (dark)
    is_dense = count > sparse_prelabel_maximum  # NaN -> False (sparse)
    labels = np.asarray(UNCERTAINTY_GROUPS, dtype=object)
    return labels[2 * is_bright.astype(int) + is_dense.astype(int)]


def groups_from_features(
    features: pd.DataFrame,
    dark_brightness_maximum: float,
    sparse_prelabel_maximum: int,
) -> np.ndarray:
    """Uncertainty group labels from a feature frame; missing columns fall back to NaN."""
    brightness = (
        features[BRIGHTNESS_COLUMN]
        if BRIGHTNESS_COLUMN in features
        else np.full(len(features), np.nan)
    )
    count = (
        features[PRELABEL_COUNT_COLUMN]
        if PRELABEL_COUNT_COLUMN in features
        else np.full(len(features), np.nan)
    )
    return uncertainty_group_labels(
        brightness, count, dark_brightness_maximum, sparse_prelabel_maximum
    )


@dataclass(frozen=True)
class GroupConformalInterval:
    coverage: float
    pooled_offset: float
    group_offsets: dict[str, float]
    group_counts: dict[str, int]
    dark_brightness_maximum: float
    sparse_prelabel_maximum: int
    minimum_group_size: int
    calibration_count: int

    def groups(self, features: pd.DataFrame) -> np.ndarray:
        return groups_from_features(
            features, self.dark_brightness_maximum, self.sparse_prelabel_maximum
        )

    def offsets_for(self, groups) -> np.ndarray:
        group_array = np.asarray(groups, dtype=object)
        return np.asarray(
            [
                float(self.group_offsets.get(str(group), self.pooled_offset))
                for group in group_array.ravel()
            ],
            dtype=np.float64,
        ).reshape(group_array.shape)

    def __call__(
        self,
        lower,
        upper,
        groups,
        clip: tuple[float, float] | None = (0.0, 1.0),
    ) -> tuple[np.ndarray, np.ndarray]:
        lower = np.asarray(lower, dtype=np.float64)
        upper = np.asarray(upper, dtype=np.float64)
        offsets = np.maximum(0.0, self.offsets_for(groups))
        if not (lower.shape == upper.shape == offsets.shape):
            raise ValueError("lower, upper and groups need the same shape")
        ordered_lower = np.minimum(lower, upper) - offsets
        ordered_upper = np.maximum(lower, upper) + offsets
        if clip is not None:
            clip_low, clip_high = clip
            ordered_lower = np.clip(ordered_lower, clip_low, clip_high)
            ordered_upper = np.clip(ordered_upper, clip_low, clip_high)
        return ordered_lower, ordered_upper

    def to_dict(self) -> dict:
        return {
            "coverage": self.coverage,
            "pooled_offset": _serialize_offset(self.pooled_offset),
            "group_offsets": {
                group: _serialize_offset(offset) for group, offset in self.group_offsets.items()
            },
            "group_counts": {group: int(count) for group, count in self.group_counts.items()},
            "dark_brightness_maximum": self.dark_brightness_maximum,
            "sparse_prelabel_maximum": self.sparse_prelabel_maximum,
            "minimum_group_size": self.minimum_group_size,
            "calibration_count": self.calibration_count,
        }

    @classmethod
    def from_dict(cls, values: Mapping) -> GroupConformalInterval:
        return cls(
            coverage=float(values["coverage"]),
            pooled_offset=_deserialize_offset(values["pooled_offset"]),
            group_offsets={
                str(group): _deserialize_offset(offset)
                for group, offset in values["group_offsets"].items()
            },
            group_counts={
                str(group): int(count) for group, count in values["group_counts"].items()
            },
            dark_brightness_maximum=float(values["dark_brightness_maximum"]),
            sparse_prelabel_maximum=int(values["sparse_prelabel_maximum"]),
            minimum_group_size=int(values["minimum_group_size"]),
            calibration_count=int(values["calibration_count"]),
        )


def fit_group_conformal_interval(
    lower,
    upper,
    observed,
    groups,
    coverage: float,
    minimum_group_size: int,
    dark_brightness_maximum: float,
    sparse_prelabel_maximum: int,
) -> GroupConformalInterval:
    """Fit group-conditional (Mondrian) expansion-only CQR offsets.

    The pooled offset is computed from all calibration rows. Each group with at least
    `minimum_group_size` rows receives its own offset from its rows only; smaller groups
    (and groups unseen at calibration) use the pooled offset.
    """
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    group_array = np.asarray(groups, dtype=object)
    if not (lower.shape == upper.shape == observed.shape == group_array.shape):
        raise ValueError("lower, upper, observed and groups need the same shape")
    if minimum_group_size < 1:
        raise ValueError("minimum_group_size must be at least 1")
    # quantile crossing: order each pair before scoring
    lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)
    scores = np.maximum(0.0, np.maximum(lower - observed, observed - upper))
    pooled_offset = conformal_quantile(scores, coverage)
    group_strings = np.asarray([str(value) for value in group_array], dtype=object)
    group_offsets: dict[str, float] = {}
    group_counts: dict[str, int] = {}
    for group in sorted(set(group_strings)):
        mask = group_strings == group
        count = int(mask.sum())
        group_counts[group] = count
        group_offsets[group] = (
            conformal_quantile(scores[mask], coverage)
            if count >= minimum_group_size
            else pooled_offset
        )
    return GroupConformalInterval(
        coverage=coverage,
        pooled_offset=pooled_offset,
        group_offsets=group_offsets,
        group_counts=group_counts,
        dark_brightness_maximum=dark_brightness_maximum,
        sparse_prelabel_maximum=sparse_prelabel_maximum,
        minimum_group_size=minimum_group_size,
        calibration_count=len(scores),
    )


def grouped_interval_coverage(lower, upper, observed, groups) -> dict[str, dict[str, float | int]]:
    """Count, empirical coverage and mean width per group and across all rows ("all")."""
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    group_array = np.asarray(groups, dtype=object)
    if not (lower.shape == upper.shape == observed.shape == group_array.shape):
        raise ValueError("lower, upper, observed and groups need the same shape")
    group_strings = np.asarray([str(value) for value in group_array], dtype=object)

    def summarize(mask: np.ndarray) -> dict[str, float | int]:
        count = int(mask.sum())
        if count == 0:
            return {"count": 0, "coverage": math.nan, "mean_width": math.nan}
        metrics = interval_coverage_and_width(lower[mask], upper[mask], observed[mask])
        return {"count": count, **metrics}

    result = {"all": summarize(np.ones(len(observed), dtype=bool))}
    for group in sorted(set(group_strings)):
        result[group] = summarize(group_strings == group)
    return result
