"""Inference-time decision assembly (PROJECT_PLAN §5.2, §6.7 pseudocode); no GT anywhere.

base estimates -> gate picks images -> Jev (done by the caller, results passed in) ->
fusion replaces the estimate where the call succeeded -> policy -> decisions.parquet rows.
A failed or skipped Jev call leaves the base estimate (fallback).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa

from alce.data.schema import DECISIONS_SCHEMA
from alce.estimators.fusion import apply_fusion
from alce.routing.binary import BinaryRoutingPolicy
from alce.routing.policy import RoutingPolicy

NOT_CALLED = "not_called"


def final_estimates(
    base_estimates: pd.DataFrame,
    called_mask: np.ndarray,
    judgment_status: pd.Series | None = None,
    fused_estimates: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Base estimates, replaced by fused ones only where the gate called Jev and it succeeded."""
    output = base_estimates.copy()
    output["called_jev"] = np.asarray(called_mask, dtype=bool)
    status = np.full(len(output), NOT_CALLED, dtype=object)
    if judgment_status is not None:
        by_image = judgment_status.to_dict()
        for position, image_id in enumerate(output["image_id"]):
            if output["called_jev"].iat[position]:
                status[position] = by_image.get(image_id, "error:missing")
    output["jev_status"] = status
    if fused_estimates is not None:
        eligible = set(output.loc[(status == "ok") & output["called_jev"], "image_id"])
        fused = fused_estimates[fused_estimates["image_id"].isin(eligible)]
        output = apply_fusion(output, fused)
    else:
        output["fused"] = False
    return output


def build_decisions(
    estimates: pd.DataFrame,
    policy: RoutingPolicy | BinaryRoutingPolicy,
    model_version: str,
    cost_profile: str,
) -> pd.DataFrame:
    routed = policy.decide(estimates)
    cost_dtype = np.float64 if isinstance(policy, BinaryRoutingPolicy) else np.float32
    frame = pd.DataFrame(
        {
            "image_id": estimates["image_id"].to_numpy(),
            "n_pred": estimates["n_pred"].to_numpy().astype(np.int32),
            "expected_add": estimates["expected_add"].to_numpy(np.float32),
            "expected_delete": estimates["expected_delete"].to_numpy(np.float32),
            "expected_resize": estimates["expected_resize"].to_numpy(np.float32),
            "expected_relabel": estimates["expected_relabel"].to_numpy(np.float32),
            "quality": estimates["quality"].to_numpy(np.float32),
            "p_bad": estimates["p_bad"].to_numpy(np.float32),
            "p_critical_miss": estimates.get(
                "p_critical_miss", pd.Series(np.nan, index=estimates.index)
            ).to_numpy(np.float32),
            "cost_correction": estimates["cost_correction"].to_numpy(cost_dtype),
            "cost_manual": estimates["cost_manual"].to_numpy(cost_dtype),
            "delta_low": estimates["delta_low"].to_numpy(cost_dtype),
            "delta_high": estimates["delta_high"].to_numpy(cost_dtype),
            "ood_score": estimates["ood_score"].to_numpy(np.float32),
            "route": routed["route"].to_numpy(),
            "called_jev": estimates.get("called_jev", pd.Series(False, index=estimates.index))
            .to_numpy()
            .astype(bool),
            "jev_status": estimates.get(
                "jev_status", pd.Series(NOT_CALLED, index=estimates.index)
            ).to_numpy(),
            "reason": routed["reason"].to_numpy(),
            "model_version": model_version,
            "cost_profile": cost_profile,
        }
    )
    return frame


def decisions_table(frame: pd.DataFrame) -> pa.Table:
    return pa.Table.from_pandas(frame, schema=DECISIONS_SCHEMA, preserve_index=False)
