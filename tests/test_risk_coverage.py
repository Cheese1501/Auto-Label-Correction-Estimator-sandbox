"""Risk-coverage curve, AURC and calibrated thresholds per risk level."""

import numpy as np
import pytest

from alce.evaluation.risk_coverage import (
    area_under_risk_coverage,
    calibrated_threshold,
    coverage_at_risk_levels,
    risk_coverage_curve,
)


def test_curve_accepts_lowest_scores_first_and_keeps_ties_together():
    score = [0.1, 0.1, 0.2, 0.9]
    bad = [False, True, False, True]
    curve = risk_coverage_curve(score, bad)
    assert curve["accepted_count"].tolist() == [2, 3, 4]  # the tie at 0.1 is one step
    assert curve["coverage"].tolist() == [0.5, 0.75, 1.0]
    assert curve["risk"].tolist() == pytest.approx([0.5, 1 / 3, 0.5])


def test_curve_puts_missing_scores_last_and_downsamples():
    curve = risk_coverage_curve([np.nan, 0.5], [True, False])
    assert curve["risk"].tolist() == [0.0, 0.5]
    many = risk_coverage_curve(np.arange(1000), np.zeros(1000, bool), maximum_points=50)
    assert len(many) == 50 and many["coverage"].iloc[-1] == 1.0


def test_aurc_of_perfect_and_reversed_rankings():
    bad = np.array([False] * 8 + [True] * 2)
    distinct = np.arange(10) * 1e-3
    perfect = area_under_risk_coverage(bad + distinct, bad)
    reversed_ranking = area_under_risk_coverage(-(bad + distinct), bad)
    assert perfect < reversed_ranking
    # perfect: risk 0 for the first 8 steps, then 1/9 and 2/10
    assert perfect == pytest.approx((1 / 9 + 2 / 10) / 10)
    # tied scores are accepted together: the 8 clean images, then both bad ones at once
    assert area_under_risk_coverage(bad.astype(float), bad) == pytest.approx(2 * 0.2 / 10)


def test_calibrated_threshold_finds_the_safe_prefix():
    score = np.arange(3000, dtype=float)
    bad = np.zeros(3000, dtype=bool)
    bad[np.arange(0, 1000, 100)] = True  # 1% errors among the 1000 safest images
    bad[1000:] = True  # then nothing but errors
    threshold = calibrated_threshold(score, bad, alpha=0.05, confidence_level=0.95,
                                     minimum_accepted=30)  # fmt: skip
    assert threshold is not None and threshold >= 999
    assert bad[score <= threshold].mean() <= 0.05
    # too few images can never support a bound
    assert calibrated_threshold(score[:20], bad[:20], 0.05, 0.95, minimum_accepted=30) is None
    # 1 error in 150 images is too little evidence at a Bonferroni-corrected 95%: no ACCEPT
    small = np.zeros(400, dtype=bool)
    small[100] = True
    small[150:] = True
    assert calibrated_threshold(np.arange(400.0), small, 0.05, 0.95, minimum_accepted=30) is None
    # a strict level with errors early keeps nothing
    early = np.zeros(3000, dtype=bool)
    early[:3] = True
    early[1000:] = True
    assert calibrated_threshold(score, early, 0.001, 0.95, minimum_accepted=30) is None


def test_coverage_at_risk_levels_is_monotone_in_alpha():
    random = np.random.default_rng(0)

    def sample(count):
        score = random.uniform(0, 1, count)
        bad = random.uniform(0, 1, count) < score * 0.4  # riskier scores fail more often
        return score, bad

    calibration_score, calibration_bad = sample(3000)
    test_score, test_bad = sample(3000)
    levels = coverage_at_risk_levels(
        calibration_score, calibration_bad, test_score, test_bad,
        [0.01, 0.05, 0.10], confidence_level=0.95, minimum_accepted=30,
    )  # fmt: skip
    coverages = levels["test_coverage"].tolist()
    assert coverages == sorted(coverages) and coverages[-1] > 0
    assert levels["test_risk_within_alpha"].all()
