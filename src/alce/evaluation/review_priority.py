"""Review-priority queue: how many problem images a reviewer finds by checking the riskiest
k% first (recall at an inspection budget).

The queue ranks images by a risk score (highest first). For each budget (fraction of the batch
a reviewer can check) it reports recall (share of the problem images found), precision and lift
over a random queue, whose expected recall equals the budget. A missing score (an image with no
pre-label for a box-based baseline) ranks as highest risk. Ties are broken by a fixed random
order so a coarse score gains nothing from the image order.

The difference in recall to a reference queue has a paired group bootstrap interval: the
images each queue picks are fixed on the full split, and only the evaluation is resampled.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from alce.evaluation.bootstrap import _bootstrap_totals, _group_sums


def priority_order(scores, seed: int = 0) -> np.ndarray:
    """Image positions from the highest risk to the lowest (missing scores first)."""
    values = np.asarray(scores, dtype=np.float64)
    values = np.where(np.isnan(values), np.inf, values)
    tie_breaker = np.random.default_rng(seed).random(len(values))
    return np.lexsort((tie_breaker, -values))


def inspected_mask(scores, fraction: float, seed: int = 0) -> np.ndarray:
    """True for the images a reviewer checks with a budget of `fraction` of the batch."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"budget fraction must be in [0, 1], got {fraction}")
    order = priority_order(scores, seed)
    mask = np.zeros(len(order), dtype=bool)
    mask[order[: int(round(fraction * len(order)))]] = True
    return mask


def recall_at_budget(scores, positives, fraction: float, seed: int = 0) -> float:
    positives = np.asarray(positives, dtype=bool)
    if not positives.any():
        return float("nan")
    return float((inspected_mask(scores, fraction, seed) & positives).sum() / positives.sum())


def _recall_difference_interval(
    first_mask: np.ndarray,
    second_mask: np.ndarray,
    positives: np.ndarray,
    group_ids,
    resamples: int,
    seed: int,
    confidence: float,
) -> tuple[float, float]:
    first, _ = _group_sums((first_mask & positives).astype(np.float64), group_ids)
    second, _ = _group_sums((second_mask & positives).astype(np.float64), group_ids)
    total, _ = _group_sums(positives.astype(np.float64), group_ids)
    first_totals, second_totals, positive_totals = _bootstrap_totals(
        [first, second, total], resamples, seed
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        differences = (first_totals - second_totals) / positive_totals
    differences = differences[np.isfinite(differences)]
    if not len(differences):
        return float("nan"), float("nan")
    tail = (1 - confidence) / 2
    return float(np.quantile(differences, tail)), float(np.quantile(differences, 1 - tail))


def review_priority_table(
    scores_by_queue: Mapping[str, np.ndarray],
    problems: Mapping[str, np.ndarray],
    group_ids,
    budgets: Sequence[float],
    reference: str | None = None,
    resamples: int = 2000,
    seed: int = 42,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """One row per (queue, problem, budget): recall, precision, lift over a random queue and,
    when `reference` is given, the recall difference to that queue with a bootstrap interval.

    `problems` maps a name (bad, critical_miss, ...) to a boolean array over the same images.
    """
    rows = []
    masks = {
        (queue, budget): inspected_mask(scores, budget)
        for queue, scores in scores_by_queue.items()
        for budget in budgets
    }
    for problem, positives in problems.items():
        positives = np.asarray(positives, dtype=bool)
        positive_count = int(positives.sum())
        for queue in scores_by_queue:
            for budget in budgets:
                mask = masks[(queue, budget)]
                found = int((mask & positives).sum())
                inspected = int(mask.sum())
                recall = found / positive_count if positive_count else float("nan")
                row = {
                    "queue": queue,
                    "problem": problem,
                    "budget": budget,
                    "images_inspected": inspected,
                    "problem_images": positive_count,
                    "problems_found": found,
                    "recall": recall,
                    "precision": found / inspected if inspected else float("nan"),
                    "random_recall": budget,
                    "lift_over_random": recall / budget if budget else float("nan"),
                }
                if reference is not None and reference in scores_by_queue and queue != reference:
                    reference_mask = masks[(reference, budget)]
                    reference_recall = (
                        (reference_mask & positives).sum() / positive_count
                        if positive_count
                        else float("nan")
                    )
                    low, high = _recall_difference_interval(
                        mask, reference_mask, positives, group_ids, resamples, seed, confidence
                    )
                    row |= {
                        "reference": reference,
                        "recall_difference": recall - reference_recall,
                        "recall_difference_lower": low,
                        "recall_difference_upper": high,
                    }
                rows.append(row)
    return pd.DataFrame(rows)


def review_queue(decisions: pd.DataFrame, critical_flag_threshold: float) -> pd.DataFrame:
    """The review queue for a batch (no GT): rank 1 = check first, by p_bad; images whose
    p_critical_miss is above the threshold (or missing) carry the missed-person warning and go
    to the front, as the policy never accepts them."""
    frame = decisions.copy()
    critical = frame["p_critical_miss"].to_numpy(np.float64)
    frame["missed_person_warning"] = ~(
        np.nan_to_num(critical, nan=np.inf) <= critical_flag_threshold
    )
    score = frame["p_bad"].to_numpy(np.float64) + frame["missed_person_warning"].to_numpy(float)
    order = priority_order(score)
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(1, len(order) + 1)
    frame["review_rank"] = rank
    return frame.sort_values("review_rank").reset_index(drop=True)
