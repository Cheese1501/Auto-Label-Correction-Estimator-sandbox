"""Risk-coverage analysis of the ACCEPT branch (PROJECT_PLAN §8.4, §13.1).

Every method gives each image a risk score (higher = more likely to need a fix). Accepting the
images with the lowest scores first traces a curve:
    coverage = share of images accepted, risk = share of accepted images that are bad
(the false acceptance rate). AURC, the mean risk over all coverages, summarizes a curve
(Geifman & El-Yaniv 2017; lower is better).

`coverage_at_risk_levels` turns each tolerated risk level alpha into a deployable threshold:
on the calibration split a binary search over thresholds keeps the largest one whose one-sided
Clopper-Pearson bound stays within alpha, every test run at a Bonferroni-corrected confidence
(selection with guaranteed risk, SGR, Geifman & El-Yaniv 2017). Testing from the strictest
threshold upwards instead would stop at once: a few dozen images never give a tight bound.
The test split only reports the coverage and risk that threshold actually reaches.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alce.routing.policy import false_acceptance_upper_bound


def _ordered(risk_score, bad) -> tuple[np.ndarray, np.ndarray]:
    score = np.asarray(risk_score, dtype=np.float64)
    bad = np.asarray(bad, dtype=bool)
    if score.shape != bad.shape:
        raise ValueError("risk scores and bad flags differ in length")
    score = np.where(np.isnan(score), np.inf, score)  # no score: accepted last
    order = np.argsort(score, kind="stable")
    return score[order], bad[order]


def risk_coverage_curve(risk_score, bad, maximum_points: int = 200) -> pd.DataFrame:
    """Points (threshold, accepted_count, coverage, risk) for accepting score <= threshold.

    Tied scores are accepted together, so every point is reachable by a threshold."""
    score, bad = _ordered(risk_score, bad)
    if len(score) == 0:
        return pd.DataFrame(columns=["threshold", "accepted_count", "coverage", "risk"])
    last_of_tie = np.r_[score[1:] != score[:-1], True]
    accepted = np.arange(1, len(score) + 1)[last_of_tie]
    bad_accepted = np.cumsum(bad)[last_of_tie]
    curve = pd.DataFrame(
        {
            "threshold": score[last_of_tie],
            "accepted_count": accepted,
            "coverage": accepted / len(score),
            "risk": bad_accepted / accepted,
        }
    )
    if len(curve) > maximum_points:
        keep = np.unique(np.linspace(0, len(curve) - 1, maximum_points).round().astype(int))
        curve = curve.iloc[keep]
    return curve.reset_index(drop=True)


def area_under_risk_coverage(risk_score, bad) -> float:
    """Mean of the risk after accepting 1, 2, ..., n images (ties accepted together)."""
    score, bad = _ordered(risk_score, bad)
    if len(score) == 0:
        return float("nan")
    count = np.arange(1, len(score) + 1)
    risk = np.cumsum(bad) / count
    # within a tie the reachable risk is the one after the whole tie
    last_of_tie = np.r_[score[1:] != score[:-1], True]
    tie_end = np.flatnonzero(last_of_tie)
    reachable = risk[tie_end][np.searchsorted(tie_end, np.arange(len(score)))]
    return float(reachable.mean())


def calibrated_threshold(
    risk_score,
    bad,
    alpha: float,
    confidence_level: float,
    minimum_accepted: int,
) -> float | None:
    """Largest threshold whose upper bound of the false acceptance rate is <= alpha (SGR).

    Candidates are the thresholds accepting at least `minimum_accepted` scored images. A binary
    search tests at most ceil(log2(candidates + 1)) of them, each at confidence
    1 - (1 - confidence_level) / that count, so all tests hold together at confidence_level.
    None: no candidate passes."""
    score, bad = _ordered(risk_score, bad)
    if len(score) == 0:
        return None
    last_of_tie = np.r_[score[1:] != score[:-1], True]
    thresholds = score[last_of_tie]
    accepted_counts = np.arange(1, len(score) + 1)[last_of_tie]
    bad_counts = np.cumsum(bad)[last_of_tie]
    usable = np.isfinite(thresholds) & (accepted_counts >= minimum_accepted)
    thresholds = thresholds[usable]
    accepted_counts, bad_counts = accepted_counts[usable], bad_counts[usable]
    if len(thresholds) == 0:
        return None
    test_count = int(np.ceil(np.log2(len(thresholds) + 1)))
    corrected_level = 1.0 - (1.0 - confidence_level) / test_count
    low, high, kept = 0, len(thresholds) - 1, None
    while low <= high:
        middle = (low + high) // 2
        bound = false_acceptance_upper_bound(
            int(bad_counts[middle]), int(accepted_counts[middle]), corrected_level
        )
        if bound <= alpha:
            kept, low = float(thresholds[middle]), middle + 1
        else:
            high = middle - 1
    return kept


def coverage_at_risk_levels(
    calibration_score,
    calibration_bad,
    test_score,
    test_bad,
    alphas: Sequence[float],
    confidence_level: float,
    minimum_accepted: int,
) -> pd.DataFrame:
    """Per alpha: threshold chosen on calibration, then coverage and risk reached on test."""
    test_score = np.asarray(test_score, dtype=np.float64)
    test_bad = np.asarray(test_bad, dtype=bool)
    rows = []
    for alpha in alphas:
        threshold = calibrated_threshold(
            calibration_score, calibration_bad, alpha, confidence_level, minimum_accepted
        )
        accepted = (
            np.zeros(len(test_score), dtype=bool)
            if threshold is None
            else np.nan_to_num(test_score, nan=np.inf) <= threshold
        )
        accepted_count = int(accepted.sum())
        accepted_bad = int((accepted & test_bad).sum())
        rows.append(
            {
                "alpha": float(alpha),
                "threshold": threshold,
                "test_coverage": accepted_count / len(test_score) if len(test_score) else 0.0,
                "test_risk": accepted_bad / accepted_count if accepted_count else None,
                "test_accepted_count": accepted_count,
                "test_risk_within_alpha": (
                    accepted_bad / accepted_count <= alpha if accepted_count else True
                ),
            }
        )
    return pd.DataFrame(rows)
