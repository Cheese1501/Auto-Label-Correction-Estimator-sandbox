"""Paired bootstrap over images or groups (PROJECT_PLAN §8.5).

Resamples whole groups with replacement (2,000 resamples by default) and reports the 95%
percentile interval of the difference between two policies on the same images. It measures
image-sampling uncertainty only, not uncertainty of the human cost weights.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _group_sums(values: np.ndarray, group_ids) -> tuple[np.ndarray, np.ndarray]:
    _, inverse = np.unique(np.asarray(group_ids), return_inverse=True)
    return np.bincount(inverse, weights=values), np.bincount(inverse)


def _bootstrap_totals(
    per_group: list[np.ndarray], resamples: int, seed: int, chunk: int = 100
) -> list[np.ndarray]:
    """For each array of per-group values, its total in every resample (groups drawn with
    replacement). Chunked so memory stays at chunk x group count."""
    group_count = len(per_group[0])
    random_generator = np.random.default_rng(seed)
    totals = [np.empty(resamples) for _ in per_group]
    for start in range(0, resamples, chunk):
        size = min(chunk, resamples - start)
        draws = random_generator.integers(0, group_count, size=(size, group_count))
        weights = np.stack([np.bincount(row, minlength=group_count) for row in draws])
        for values, total in zip(per_group, totals, strict=True):
            total[start : start + size] = weights @ values
    return totals


def paired_bootstrap_mean_difference(
    first_values,
    second_values,
    group_ids,
    resamples: int = 2000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Mean per image of (first - second), with a group bootstrap interval."""
    difference = np.asarray(first_values, np.float64) - np.asarray(second_values, np.float64)
    sums, counts = _group_sums(difference, group_ids)
    difference_totals, count_totals = _bootstrap_totals([sums, counts], resamples, seed)
    estimates = difference_totals / count_totals
    tail = (1 - confidence) / 2
    return {
        "estimate": float(difference.mean()),
        "lower": float(np.quantile(estimates, tail)),
        "upper": float(np.quantile(estimates, 1 - tail)),
    }


def paired_bootstrap_saving_percent(
    policy_costs,
    baseline_costs,
    group_ids,
    resamples: int = 2000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, float | None]:
    """100 * (sum baseline - sum policy) / sum baseline, with a group bootstrap interval."""
    policy_sums, _ = _group_sums(np.asarray(policy_costs, np.float64), group_ids)
    baseline_sums, _ = _group_sums(np.asarray(baseline_costs, np.float64), group_ids)
    if baseline_sums.sum() == 0:
        return {"estimate": None, "lower": None, "upper": None}
    policy_totals, baseline_totals = _bootstrap_totals(
        [policy_sums, baseline_sums], resamples, seed
    )
    estimates = (
        100
        * (baseline_totals - policy_totals)
        / np.where(baseline_totals == 0, np.nan, baseline_totals)
    )
    tail = (1 - confidence) / 2
    return {
        "estimate": float(100 * (baseline_sums.sum() - policy_sums.sum()) / baseline_sums.sum()),
        "lower": float(np.nanquantile(estimates, tail)),
        "upper": float(np.nanquantile(estimates, 1 - tail)),
    }


def holm_adjusted(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values for exploratory comparisons."""
    p_values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


def bootstrap_p_value(
    first_values, second_values, group_ids, resamples: int = 2000, seed: int = 42
) -> float:
    """Two-sided p-value for mean(first - second) = 0, by centring the bootstrap estimates."""
    difference = np.asarray(first_values, np.float64) - np.asarray(second_values, np.float64)
    sums, counts = _group_sums(difference, group_ids)
    difference_totals, count_totals = _bootstrap_totals([sums, counts], resamples, seed)
    estimates = difference_totals / count_totals
    centred = estimates - estimates.mean()
    observed = abs(difference.mean())
    return float((np.abs(centred) >= observed).mean())
