"""Validate raw cached boxes and regenerate matching targets in a versioned directory."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alce.configuration import resolve_path
from alce.evaluation.audit_v3 import invariant_failures, write_json
from alce.matching.taxonomy import MatchingParameters
from alce.routing.binary import cost_route
from alce.simulator.cost import load_cost_profile
from alce.simulator.targets import BOX_COLUMNS, build_targets_table

SPLITS = ("estimator_train", "estimator_val", "calibration", "final_test")


def box_audit(boxes: pd.DataFrame, frames: pd.DataFrame) -> dict:
    aligned = boxes.join(frames.set_index("image_id")[["width", "height"]], on="image_id")
    return {
        "count": len(boxes),
        "invalid": int(
            (
                ~np.isfinite(aligned[BOX_COLUMNS]).all(axis=1)
                | aligned.x1.ge(aligned.x2)
                | aligned.y1.ge(aligned.y2)
                | aligned.x1.lt(0)
                | aligned.y1.lt(0)
                | aligned.x2.gt(aligned.width + 0.001)
                | aligned.y2.gt(aligned.height + 0.001)
                | aligned.width.isna()
            ).sum()
        ),
        "duplicate_boxes": int(boxes.duplicated(["image_id", "class_id", *BOX_COLUMNS]).sum()),
    }


def rematch() -> None:
    data = resolve_path("data")
    out = resolve_path("experiments") / "v3"
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(data / "manifests" / "manifest.parquet")
    ground_truth = pd.read_parquet(data / "targets" / "ground_truth.parquet")
    previous = pd.read_parquet(data / "targets" / "targets.parquet").set_index("image_id")
    diagnostics, parts = {}, []
    for split in SPLITS:
        print(split, flush=True)
        frames = manifest[manifest.split.eq(split)]
        truth = ground_truth[ground_truth.image_id.isin(frames.image_id)]
        predictions = pd.read_parquet(data / "predictions" / split)
        prelabels = predictions[predictions.is_prelabel]
        current = build_targets_table(
            frames.image_id,
            prelabels,
            truth,
            MatchingParameters.from_configuration(),
            load_cost_profile(),
        ).to_pandas()
        numeric = [
            "n_pred",
            "n_gt",
            "n_add",
            "n_delete",
            "n_resize",
            "n_relabel",
            "n_keep",
            "proxy_corr",
            "proxy_manual",
            "proxy_delta",
            "quality",
            "bad",
        ]
        diagnostics[split] = {
            "ground_truth": box_audit(truth, frames),
            "predictions": box_audit(predictions, frames),
            "prelabels": box_audit(prelabels, frames),
            "invariants": invariant_failures(current),
            "mismatched_stored_rows": int(
                current[numeric]
                .ne(previous.loc[current.image_id, numeric].to_numpy())
                .any(axis=1)
                .sum()
            ),
        }
        parts.append(current)
    target = pd.concat(parts, ignore_index=True)
    target.assign(
        assisted_cost=target.proxy_corr,
        manual_cost=target.proxy_manual,
        cost_difference=target.proxy_delta,
        effort_ratio=target.proxy_corr / target.proxy_manual,
        oracle_route_v3=cost_route(target.proxy_corr, target.proxy_manual),
    ).to_parquet(out / "rematched_targets.parquet", index=False)
    write_json(out / "audit" / "matching.json", diagnostics)


if __name__ == "__main__":
    rematch()
