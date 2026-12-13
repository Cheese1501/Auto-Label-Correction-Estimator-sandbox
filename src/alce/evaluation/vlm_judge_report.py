"""Offline comparison of vision-language judge runs (retake proposal 2(c), criterion 4).

For each run (zero-shot base model or fine-tuned adapter) on one split:
- raw metrics of its own scores, no fitting: AUROC / average precision of p_significant_error
  for `bad` and of p_person_missed for `critical_miss`, Spearman and quadratic kappa of the
  effort score against the target effort;
- repeated K-fold stacking with the base estimator (`decision_stacking`): base / judge /
  base + judge, and the paired gain of base + judge over base.
Targets are read for scoring only.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from alce.evaluation.openjev_decision import decision_stacking
from alce.judges.decision_dataset import DECISION_PROBABILITY_PREFIX

JUDGE_STACKING_COLUMNS = (
    "p_significant_error",
    "p_person_missed",
    "p_effort_low",
    "p_effort_high",
)


def _binary_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | None]:
    labels = np.asarray(labels, dtype=int)
    if labels.min() == labels.max():
        return {"auroc": None, "average_precision": None, "positive_rate": float(labels.mean())}
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "positive_rate": float(labels.mean()),
    }


def judge_raw_metrics(scores: pd.DataFrame, targets: pd.DataFrame) -> dict:
    """Metrics of the judge's own scores (no fitting)."""
    merged = scores.merge(
        targets[["image_id", "bad", "critical_miss", "effort", "effort_level"]],
        on="image_id",
        how="inner",
    )
    effort_level_code = merged["effort_level"].map({"Low": 0, "Medium": 1, "High": 2})
    predicted_level_code = np.argmax(
        merged[["p_effort_low", "p_effort_medium", "p_effort_high"]].to_numpy(), axis=1
    )
    from sklearn.metrics import cohen_kappa_score

    return {
        "images": int(len(merged)),
        "bad": _binary_metrics(merged["bad"], merged["p_significant_error"]),
        "critical_miss": _binary_metrics(merged["critical_miss"], merged["p_person_missed"]),
        "effort_spearman": float(spearmanr(merged["effort_score"], merged["effort"]).statistic),
        "effort_level_quadratic_kappa_argmax": float(
            cohen_kappa_score(effort_level_code, predicted_level_code, weights="quadratic")
        ),
        "mean_p_significant_error": float(merged["p_significant_error"].mean()),
        "predicted_level_shares": {
            level: float(np.mean(predicted_level_code == code))
            for code, level in enumerate(("Low", "Medium", "High"))
        },
    }


def judge_as_decision_columns(scores: pd.DataFrame) -> pd.DataFrame:
    """Judge scores renamed so `decision_stacking` reads them as the second feature set."""
    renamed = {column: DECISION_PROBABILITY_PREFIX + column for column in JUDGE_STACKING_COLUMNS}
    return scores.loc[:, ["image_id", *JUDGE_STACKING_COLUMNS]].rename(columns=renamed)


def vlm_judge_report(
    run_scores: Mapping[str, pd.DataFrame],
    base_predictions: pd.DataFrame,
    targets: pd.DataFrame,
    folds: int = 5,
    repeats: int = 20,
) -> dict:
    """Raw metrics and stacking with the base model for every run, on the images every run
    scored (so the runs are compared on the same images)."""
    common = set(base_predictions["image_id"])
    for scores in run_scores.values():
        common &= set(scores["image_id"])
    common_ids = sorted(common)
    report: dict = {"images": len(common_ids), "runs": {}}
    for run_name, scores in run_scores.items():
        kept = scores[scores["image_id"].isin(common)].drop_duplicates("image_id")
        stacking = decision_stacking(
            judge_as_decision_columns(kept),
            base_predictions[base_predictions["image_id"].isin(common)],
            targets,
            folds=folds,
            repeats=repeats,
        )
        report["runs"][run_name] = {
            "raw": judge_raw_metrics(kept, targets),
            "stacking": stacking,
        }
    return report
