"""Paired comparison of two estimator variants on the same images (retake feature decisions).

Default rows: the out-of-fold predictions on estimator_train (each image predicted by a model
that never saw its session group, and no early stopping on these rows), so the comparison is not
optimistic. Whole groups (sessions) are resampled with replacement and every metric is computed
for both variants on the same resample; the interval is the percentile interval of the
difference candidate - baseline.

Decision rule, fixed before looking at results: keep the candidate when at least one primary
metric improves with an interval that excludes 0, and no primary metric gets worse with an
interval that excludes 0. Otherwise keep the baseline (cheaper).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# name -> (target column, prediction column, kind, higher is better)
PRIMARY_METRICS = {
    "missed_objects_spearman": ("n_add", "expected_add", "spearman", True),
    "bad_auroc": ("bad", "p_bad", "auroc", True),
    "critical_miss_auroc": ("critical_miss", "p_critical_miss", "auroc", True),
    "effort_spearman": ("effort", "effort", "spearman", True),
}
SECONDARY_METRICS = {
    "effort_mae": ("effort", "effort", "mae", False),
}
SAFE_SET_SIZES = (50, 100, 200)


def _metric(kind: str, observed: np.ndarray, predicted: np.ndarray) -> float:
    if kind == "mae":
        return float(np.abs(predicted - observed).mean())
    if np.ptp(observed) == 0 or np.ptp(predicted) == 0:
        return float("nan")
    if kind == "spearman":
        return float(spearmanr(observed, predicted).statistic)
    if kind == "auroc":
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(observed.astype(int), predicted))
    raise ValueError(f"unknown metric kind {kind}")


def safe_set_bounds(
    observed_bad, p_bad, sizes=SAFE_SET_SIZES, confidence_level: float = 0.95
) -> dict:
    """For the k images with the lowest p_bad: observed bad rate and the one-sided
    Clopper-Pearson upper bound (what an ACCEPT of exactly those images could promise)."""
    from alce.routing.policy import false_acceptance_upper_bound

    observed_bad = np.asarray(observed_bad, int)
    order = np.argsort(np.asarray(p_bad, np.float64), kind="stable")
    result = {}
    for size in sizes:
        if size > len(order):
            continue
        chosen = observed_bad[order[:size]]
        result[str(size)] = {
            "bad_rate": float(chosen.mean()),
            "upper_bound": false_acceptance_upper_bound(int(chosen.sum()), size, confidence_level),
        }
    return result


def compare_variants(
    targets: pd.DataFrame,
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    group_ids,
    resamples: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict:
    """targets, baseline and candidate predictions and group ids aligned row by row."""
    for frame in (baseline, candidate):
        if not (frame["image_id"].to_numpy() == targets["image_id"].to_numpy()).all():
            raise ValueError("predictions and targets must be aligned row by row")
    metrics = {**PRIMARY_METRICS, **SECONDARY_METRICS}
    available = {
        name: specification
        for name, specification in metrics.items()
        if specification[0] in targets
        and specification[1] in baseline
        and specification[1] in candidate
        and baseline[specification[1]].notna().all()
        and candidate[specification[1]].notna().all()
    }
    columns = {
        name: (
            targets[target].to_numpy(np.float64),
            baseline[prediction].to_numpy(np.float64),
            candidate[prediction].to_numpy(np.float64),
        )
        for name, (target, prediction, _, _) in available.items()
    }
    group_ids = np.asarray(group_ids)
    unique_groups, inverse = np.unique(group_ids, return_inverse=True)
    rows_by_group = [np.flatnonzero(inverse == index) for index in range(len(unique_groups))]
    random_generator = np.random.default_rng(seed)
    differences = {name: [] for name in available}
    for _ in range(resamples):
        drawn = random_generator.integers(0, len(unique_groups), len(unique_groups))
        rows = np.concatenate([rows_by_group[index] for index in drawn])
        for name, (_, _, kind, _) in available.items():
            observed, first, second = (values[rows] for values in columns[name])
            differences[name].append(
                _metric(kind, observed, second) - _metric(kind, observed, first)
            )
    tail = (1 - confidence) / 2
    result = {"images": len(targets), "groups": len(unique_groups), "metrics": {}}
    for name, (_, _, kind, higher_is_better) in available.items():
        observed, first, second = columns[name]
        values = np.asarray(differences[name], np.float64)
        values = values[np.isfinite(values)]
        low, high = (
            (float(np.quantile(values, tail)), float(np.quantile(values, 1 - tail)))
            if len(values)
            else (float("nan"), float("nan"))
        )
        better = low > 0 if higher_is_better else high < 0
        worse = high < 0 if higher_is_better else low > 0
        result["metrics"][name] = {
            "primary": name in PRIMARY_METRICS,
            "baseline": _metric(kind, observed, first),
            "candidate": _metric(kind, observed, second),
            "difference": _metric(kind, observed, second) - _metric(kind, observed, first),
            "interval": [low, high],
            "verdict": "better" if better else ("worse" if worse else "no difference"),
        }
    if "bad" in targets and "p_bad" in baseline and "p_bad" in candidate:
        result["safe_set"] = {
            "baseline": safe_set_bounds(targets["bad"], baseline["p_bad"]),
            "candidate": safe_set_bounds(targets["bad"], candidate["p_bad"]),
        }
    primary = [entry for entry in result["metrics"].values() if entry["primary"]]
    keep = any(entry["verdict"] == "better" for entry in primary) and not any(
        entry["verdict"] == "worse" for entry in primary
    )
    result["decision"] = "keep candidate" if keep else "keep baseline"
    return result
