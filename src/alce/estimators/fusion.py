"""Fusion of base estimates with Jev judgments (PROJECT_PLAN §6.6 "Fusion").

The fusion model is an operation-aware ImageEstimator whose inputs are the image features x,
the base model's out-of-fold outputs (group "base") and the Jev judgments (group "jev"). It
predicts Q, p_bad and the four counts again, so both costs are recomputed from one count
identity; no ad-hoc risk penalty is added. Trained only on rows whose Jev call succeeded;
at inference it is applied only when the call succeeded, otherwise the base estimate stands.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alce.data.schema import OPERATION_NAMES
from alce.judges.questions import JUDGMENT_FIELDS

BASE_OUTPUT_COLUMNS = (
    "quality",
    "p_bad",
    "p_critical_miss",
    *(f"expected_{name}" for name in OPERATION_NAMES),
    "delta",
    "ood_score",
)


def base_feature_columns(base_predictions: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame({"image_id": base_predictions["image_id"].to_numpy()})
    for name in BASE_OUTPUT_COLUMNS:
        frame[f"base__{name}"] = base_predictions[name].to_numpy(np.float64)
    return frame


def jev_feature_columns(judgments: pd.DataFrame) -> pd.DataFrame:
    """judgments: image_id, status, and the normalized judgment fields."""
    frame = pd.DataFrame({"image_id": judgments["image_id"].to_numpy()})
    for name in JUDGMENT_FIELDS:
        frame[f"jev__{name}"] = pd.to_numeric(judgments[name], errors="coerce").to_numpy(np.float64)
    return frame


def fusion_input(
    features: pd.DataFrame, base_predictions: pd.DataFrame, judgments: pd.DataFrame
) -> pd.DataFrame:
    """Rows of `features` whose judgment status is ok, joined 1:1 with base and Jev columns."""
    successful = judgments[judgments["status"] == "ok"]
    frame = features.merge(base_feature_columns(base_predictions), on="image_id", validate="1:1")
    return frame.merge(jev_feature_columns(successful), on="image_id", validate="1:1")


def apply_fusion(base_predictions: pd.DataFrame, fused_predictions: pd.DataFrame) -> pd.DataFrame:
    """Replace base rows by fused rows where a fused prediction exists."""
    fused = fused_predictions.set_index("image_id")
    output = base_predictions.set_index("image_id").copy()
    output["fused"] = False
    shared_columns = [name for name in output.columns if name in fused.columns]
    output.loc[fused.index, shared_columns] = fused[shared_columns]
    if {"cost_manual", "cost_correction", "delta"} <= set(output.columns):
        output.loc[fused.index, "delta"] = (
            output.loc[fused.index, "cost_manual"] - output.loc[fused.index, "cost_correction"]
        )
    output.loc[fused.index, "fused"] = True
    return output.reset_index()
