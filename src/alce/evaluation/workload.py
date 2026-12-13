"""Workload of a batch: predicted annotation seconds for the routed images, with an interval.

Per image, the predicted seconds of its route: CORRECTION and MANUAL use the estimator's
C_c and C_m; ACCEPT (quick review) uses the glance cost plus the expected fix of a bad image,
p_bad x min(C_c, C_m) x (catch rate + (1 - catch rate) x penalty), as the evaluation charges it.

The interval comes from residuals (simulated seconds - predicted seconds) on the calibration
split: the batch total plus the sum of as many residuals drawn with replacement as the batch
has images. It assumes the batch looks like the calibration images (same detector, same
kind of scenes); `batch_coverage_check` measures how often it holds on held-out batches.
Seconds are simulated from GT operations, not measured human time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alce.data.schema import ROUTE_ACCEPT, ROUTE_CORRECTION
from alce.simulator.cost import QuickReview


def predicted_route_seconds(
    estimates: pd.DataFrame,
    routes,
    quick_review: QuickReview,
    false_acceptance_penalty: float,
) -> np.ndarray:
    routes = np.asarray(routes, dtype=object)
    correction = estimates["cost_correction"].to_numpy(np.float64)
    manual = estimates["cost_manual"].to_numpy(np.float64)
    p_bad = np.clip(estimates["p_bad"].to_numpy(np.float64), 0.0, 1.0)
    catch_rate = quick_review.catch_rate
    accept = quick_review.cost(estimates["n_pred"].to_numpy(np.float64)) + p_bad * np.minimum(
        correction, manual
    ) * (catch_rate + (1 - catch_rate) * false_acceptance_penalty)
    return np.where(
        routes == ROUTE_ACCEPT, accept, np.where(routes == ROUTE_CORRECTION, correction, manual)
    ).astype(np.float64)


def batch_total_interval(
    predicted_seconds,
    residuals,
    confidence: float = 0.9,
    resamples: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Predicted total seconds of a batch and a `confidence` interval from residuals."""
    predicted_seconds = np.asarray(predicted_seconds, dtype=np.float64)
    residuals = np.asarray(residuals, dtype=np.float64)
    residuals = residuals[np.isfinite(residuals)]
    total = float(predicted_seconds.sum())
    count = len(predicted_seconds)
    if count == 0 or len(residuals) == 0:
        return {"images": count, "predicted_seconds": total, "lower": np.nan, "upper": np.nan}
    random_generator = np.random.default_rng(seed)
    draws = np.empty(resamples)
    for start in range(0, resamples, 200):
        size = min(200, resamples - start)
        picks = random_generator.integers(0, len(residuals), size=(size, count))
        draws[start : start + size] = residuals[picks].sum(axis=1)
    tail = (1 - confidence) / 2
    return {
        "images": count,
        "predicted_seconds": total,
        "lower": max(0.0, total + float(np.quantile(draws, tail))),
        "upper": total + float(np.quantile(draws, 1 - tail)),
        "confidence": confidence,
    }


def batch_coverage_check(
    predicted_seconds,
    actual_seconds,
    batch_size: int,
    confidence: float = 0.9,
    repetitions: int = 200,
    resamples: int = 500,
    seed: int = 0,
) -> dict[str, float]:
    """Draw random batches; build each interval from the residuals of the other images and
    count how often it contains the batch's simulated total."""
    predicted_seconds = np.asarray(predicted_seconds, dtype=np.float64)
    actual_seconds = np.asarray(actual_seconds, dtype=np.float64)
    count = len(predicted_seconds)
    if batch_size >= count:
        raise ValueError(f"batch size {batch_size} must be below the {count} images")
    residuals = actual_seconds - predicted_seconds
    random_generator = np.random.default_rng(seed)
    covered, relative_widths, relative_errors = [], [], []
    for repetition in range(repetitions):
        batch = random_generator.choice(count, size=batch_size, replace=False)
        others = np.ones(count, dtype=bool)
        others[batch] = False
        interval = batch_total_interval(
            predicted_seconds[batch], residuals[others], confidence, resamples, seed + repetition
        )
        actual_total = actual_seconds[batch].sum()
        covered.append(interval["lower"] <= actual_total <= interval["upper"])
        relative_widths.append((interval["upper"] - interval["lower"]) / actual_total)
        relative_errors.append(abs(interval["predicted_seconds"] - actual_total) / actual_total)
    return {
        "batch_size": batch_size,
        "repetitions": repetitions,
        "confidence": confidence,
        "coverage": float(np.mean(covered)),
        "median_relative_width": float(np.median(relative_widths)),
        "median_relative_error": float(np.median(relative_errors)),
    }
