"""Offline scoring of the openjev zero-shot pilot (GT targets only for scoring).

The question is whether openjev features carry signal the base model lacks:
1. AUROC of each feature for `bad` images, next to the base model's `p_bad` on the same images.
2. Spearman correlation of each feature with the effort index E and with `n_add` (missed objects,
   the base model's blind spot).
3. Spearman correlation with the base model's residual on E: signal there is what fusion could add.
Higher-is-worse orientation is not assumed: an AUROC far below 0.5 is signal with the wrong sign.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

FEATURE_PREFIX = "openjev__"
COUNT_FEATURES = ("openjev__box_count_scored", "openjev__box_count_skipped")


def pilot_image_selection(image_ids, count: int, seed: int) -> list[str]:
    """A fixed random subset, chosen without reading targets, sorted for stable resumption."""
    image_ids = sorted(image_ids)
    if count >= len(image_ids):
        return image_ids
    random_generator = np.random.default_rng(seed)
    chosen = random_generator.choice(len(image_ids), size=count, replace=False)
    return sorted(image_ids[index] for index in chosen)


def _auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score

    kept = np.isfinite(scores)
    labels, scores = labels[kept], scores[kept]
    if len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def _spearman(first: np.ndarray, second: np.ndarray) -> float | None:
    kept = np.isfinite(first) & np.isfinite(second)
    if kept.sum() < 3 or np.ptp(first[kept]) == 0 or np.ptp(second[kept]) == 0:
        return None
    return float(spearmanr(first[kept], second[kept]).statistic)


def openjev_signal(
    judgments: pd.DataFrame, targets: pd.DataFrame, base_predictions: pd.DataFrame | None = None
) -> dict:
    """judgments: image_id + openjev__* columns; targets: image_id, bad, effort, n_add."""
    frame = judgments.merge(targets[["image_id", "bad", "effort", "n_add"]], on="image_id")
    if base_predictions is not None:
        base = base_predictions[["image_id", "p_bad", "effort"]].rename(
            columns={"p_bad": "base_p_bad", "effort": "base_effort"}
        )
        frame = frame.merge(base, on="image_id")
    labels = frame["bad"].to_numpy(bool)
    effort = frame["effort"].to_numpy(np.float64)
    missed = frame["n_add"].to_numpy(np.float64)
    residual = (
        effort - frame["base_effort"].to_numpy(np.float64) if base_predictions is not None else None
    )
    feature_names = [
        name
        for name in judgments.columns
        if name.startswith(FEATURE_PREFIX) and name not in COUNT_FEATURES
    ]
    result: dict = {
        "images": int(len(frame)),
        "bad_share": float(labels.mean()) if len(frame) else None,
        "features": {},
    }
    for name in feature_names:
        scores = frame[name].to_numpy(np.float64)
        entry = {
            "available_share": float(np.isfinite(scores).mean()) if len(frame) else None,
            "auroc_bad": _auroc(labels, scores),
            "spearman_effort": _spearman(scores, effort),
            "spearman_n_add": _spearman(scores, missed),
        }
        if residual is not None:
            entry["spearman_base_effort_residual"] = _spearman(scores, residual)
        result["features"][name] = entry
    if base_predictions is not None:
        result["base"] = {
            "auroc_bad": _auroc(labels, frame["base_p_bad"].to_numpy(np.float64)),
            "spearman_effort": _spearman(frame["base_effort"].to_numpy(np.float64), effort),
        }
    return result
