"""Retake checks of the effort index (offline, GT targets only for scoring).

1. Good / bad separation across images: AUROC of each score for telling images with a good
   pre-label (F1 >= good_f1) from bad ones (F1 <= bad_f1). The old absolute seconds reward empty
   scenes and penalise crowded ones; E should not.
2. Crowding: Spearman correlation of each score with the GT object count on good images only.
   A non-significant correlation does not prove there is none; the bootstrap interval is given.
3. Predicted effort: E regression and Low / Medium / High agreement on the split.
4. tau_manual: what the declared MANUAL rule costs in simulated seconds against the same policy
   without it (routes scored on GT targets).
5. Predicted scores: checks 1-2 repeated on what the estimator outputs (predicted E, p_bad and
   the old correction seconds / ratio it predicts), so the report shows the model, not only the
   formula. Checks 1-2 on targets validate the formula: both sides come from GT there.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OLD_SECONDS = "old_correction_seconds"
OLD_RATIO = "old_correction_ratio"


def score_columns(targets: pd.DataFrame) -> dict[str, np.ndarray]:
    """The new effort index and the two forms of the old correction cost."""
    correction = targets["proxy_corr"].to_numpy(np.float64)
    manual = targets["proxy_manual"].to_numpy(np.float64)
    return {
        "effort": targets["effort"].to_numpy(np.float64),
        OLD_SECONDS: correction,
        OLD_RATIO: np.divide(correction, manual, out=np.ones_like(correction), where=manual > 0),
    }


PREDICTED_COLUMNS = {
    "predicted_effort": "effort",
    "predicted_p_bad": "p_bad",
    "predicted_old_correction_seconds": "cost_correction",
    "predicted_cost_manual": "cost_manual",
}


def with_predicted_scores(targets: pd.DataFrame, estimates: pd.DataFrame) -> pd.DataFrame:
    """Targets (rows aligned with the estimates) plus the predicted score columns."""
    if not (targets["image_id"].to_numpy() == estimates["image_id"].to_numpy()).all():
        raise ValueError("targets and estimates must be aligned row by row")
    frame = targets.copy()
    for column, source in PREDICTED_COLUMNS.items():
        frame[column] = estimates[source].to_numpy(np.float64)
    return frame


def predicted_score_columns(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """What the estimator outputs: E, p_bad, and the old correction cost in seconds and as a
    share of the predicted from-scratch cost (the score the mentor criticised)."""
    correction = frame["predicted_old_correction_seconds"].to_numpy(np.float64)
    manual = frame["predicted_cost_manual"].to_numpy(np.float64)
    return {
        "predicted_effort": frame["predicted_effort"].to_numpy(np.float64),
        "predicted_p_bad": frame["predicted_p_bad"].to_numpy(np.float64),
        "predicted_old_correction_seconds": correction,
        "predicted_old_correction_ratio": np.divide(
            correction, manual, out=np.ones_like(correction), where=manual > 0
        ),
    }


def good_bad_separation(
    targets: pd.DataFrame, good_f1: float, bad_f1: float, scores=score_columns
) -> dict:
    from sklearn.metrics import roc_auc_score

    if not bad_f1 < good_f1:
        raise ValueError("bad_f1 must be below good_f1")
    f1 = targets["f1_50"].to_numpy(np.float64)
    good, bad = f1 >= good_f1, f1 <= bad_f1
    kept = good | bad
    result = {"good_images": int(good.sum()), "bad_images": int(bad.sum()), "auroc": {}}
    for name, score in scores(targets).items():
        result["auroc"][name] = (
            float(roc_auc_score(bad[kept], score[kept])) if good.any() and bad.any() else None
        )
    return result


def bootstrap_spearman_interval(
    first, second, resample_count: int = 1000, seed: int = 0, level: float = 0.95
) -> tuple[float | None, float | None]:
    first, second = np.asarray(first, np.float64), np.asarray(second, np.float64)
    if len(first) < 3:
        return None, None
    random_generator = np.random.default_rng(seed)
    statistics = []
    for _ in range(resample_count):
        rows = random_generator.integers(0, len(first), len(first))
        if np.ptp(first[rows]) == 0 or np.ptp(second[rows]) == 0:
            continue
        statistics.append(spearmanr(first[rows], second[rows]).statistic)
    if not statistics:
        return None, None
    tail = (1 - level) / 2
    low, high = np.quantile(statistics, [tail, 1 - tail])
    return float(low), float(high)


def crowding_on_good_images(
    targets: pd.DataFrame, good_f1: float, seed: int = 0, scores=score_columns
) -> dict:
    """Spearman(score, n_gt) on good images, overall and on images whose pre-label is exactly
    right (every error count zero: E = 0 there by construction, the old seconds are not)."""
    good = targets[targets["f1_50"] >= good_f1]
    exact = good[
        (good[["n_add", "n_delete", "n_resize", "n_relabel"]].sum(axis=1) == 0) & (good["n_gt"] > 0)
    ]
    result = {"good_images": len(good), "exact_images": len(exact), "spearman_with_n_gt": {}}
    for subset_name, subset in (("good", good), ("exact", exact)):
        counts = subset["n_gt"].to_numpy(np.float64)
        for name, score in scores(subset).items():
            constant = len(subset) < 3 or np.ptp(score) == 0 or np.ptp(counts) == 0
            value = None if constant else float(spearmanr(score, counts).statistic)
            interval = (None, None) if constant else bootstrap_spearman_interval(
                score, counts, seed=seed
            )  # fmt: skip
            result["spearman_with_n_gt"][f"{subset_name}/{name}"] = {
                "spearman": value,
                "interval_95": list(interval),
            }
    return result


def manual_rule_cost(policy, estimates: pd.DataFrame, targets: pd.DataFrame) -> dict:
    """Routes with and without the tau_manual rule, scored on GT targets (rows aligned)."""
    from alce.evaluation.metrics import policy_outcome

    with_rule = policy.decide(estimates)["route"].to_numpy(object)
    without_rule = (
        policy.with_changes(effort_manual_minimum=float("inf"))
        .decide(estimates)["route"]
        .to_numpy(object)
    )
    outcome_with = policy_outcome(with_rule, targets)
    outcome_without = policy_outcome(without_rule, targets)
    moved = with_rule != without_rule
    return {
        "effort_manual_minimum": policy.effort_manual_minimum,
        "images_moved_to_manual": int(moved.sum()),
        "total_cost_with_rule": outcome_with["total_cost"],
        "total_cost_without_rule": outcome_without["total_cost"],
        "extra_seconds": outcome_with["total_cost"] - outcome_without["total_cost"],
        "moved_images_observed_level_counts": targets.loc[moved, "effort_level"]
        .value_counts()
        .to_dict(),
        "route_counts_with_rule": pd.Series(with_rule).value_counts().to_dict(),
    }


def crowding_at_fixed_damage(
    corrupted_targets: pd.DataFrame, count_bin_edges=(0, 6, 10, 15, 1000)
) -> dict:
    """Controlled test of crowding: the same share of objects damaged on perfect pre-labels
    (source = GT boxes). For each kind and level, Spearman(score, n_gt) and the mean E per object
    count bin. A crowding-free index stays flat across bins; the old seconds grow with n_gt."""
    result = {}
    labels = [
        f"{low + 1}-{high}" if high < 1000 else f">{low}"
        for low, high in zip(count_bin_edges[:-1], count_bin_edges[1:], strict=True)
    ]
    for (kind, level), rows in corrupted_targets.groupby(["corruption_kind", "corruption_level"]):
        counts = rows["n_gt"].to_numpy(np.float64)
        entry = {"images": len(rows)}
        for name, score in score_columns(rows).items():
            constant = len(rows) < 3 or np.ptp(score) == 0 or np.ptp(counts) == 0
            entry[f"spearman_{name}_n_gt"] = (
                None if constant else float(spearmanr(score, counts).statistic)
            )
        bins = pd.cut(rows["n_gt"], list(count_bin_edges), labels=labels)
        entry["mean_effort_by_count"] = {
            str(label): float(value)
            for label, value in rows.groupby(bins, observed=True)["effort"].mean().items()
        }
        result[f"{kind}@{level:g}"] = entry
    return result
