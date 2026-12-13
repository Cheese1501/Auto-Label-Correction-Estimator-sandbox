"""Reproduce the historical decision and audit the inputs to the binary experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from alce.configuration import resolve_path
from alce.estimators.uncertainty import ConformalInterval
from alce.routing.policy import locked_routing_policy
from alce.simulator.cost import (
    correction_cost,
    evaluated_route_cost,
    load_cost_profile,
    manual_cost,
)

QUANTILES = [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def leakage(manifest: pd.DataFrame) -> dict:
    included = manifest.loc[~manifest.split.isin(["excluded", "unused"])].copy()
    included["filename"] = (
        included.path.str.replace("\\", "/", regex=False)
        .str.rsplit("/", n=1)
        .str[-1]
        .str.casefold()
    )
    checks = {}
    for key in ("image_id", "filename", "sha256", "group_id"):
        rows = included[included[key].notna() & included[key].ne("")]
        counts = rows.groupby(key).split.nunique()
        checks[key] = {
            "missing": len(included) - len(rows),
            "cross_split_keys": int(counts.gt(1).sum()),
            "duplicate_rows": int(rows[key].duplicated(keep=False).sum()),
        }
    return checks


def invariant_failures(target: pd.DataFrame) -> dict:
    sizes = target[["n_pred", "n_gt", "n_add", "n_delete", "n_resize", "n_relabel", "n_keep"]]
    return {
        "negative": int(sizes.lt(0).any(axis=1).sum()),
        "gt_identity": int(target.n_gt.ne(target.n_pred - target.n_delete + target.n_add).sum()),
        "keep_and_edits_exceed_matches": int(
            (
                target.n_keep + np.maximum(target.n_resize, target.n_relabel)
                > target.n_pred - target.n_delete
            ).sum()
        ),
        "empty_predictions": int(target.n_pred.eq(0).sum()),
        "empty_gt": int(target.n_gt.eq(0).sum()),
        "critical_add_exceeds_add": int(target.n_add_critical.gt(target.n_add).sum()),
    }


def plot_costs(costs: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, col in zip(axes.flat, ("assisted", "manual", "delta", "ratio"), strict=False):
        limits = np.histogram_bin_edges(np.r_[costs[f"gt_{col}"], costs[f"pred_{col}"]], bins=60)
        ax.hist(costs[f"gt_{col}"], bins=limits, alpha=0.55, label="Ground truth")
        ax.hist(costs[f"pred_{col}"], bins=limits, alpha=0.6, label="Prediction")
        ax.set_title(
            {
                "assisted": "AI-assisted (s)",
                "manual": "Manual (s)",
                "delta": "Manual − AI-assisted (s)",
                "ratio": "AI-assisted / Manual",
            }[col]
        )
        ax.set_yscale("log")
        ax.legend()
    for ax, prefix in zip(axes.flat[4:], ("gt", "pred"), strict=True):
        ax.scatter(costs[f"{prefix}_assisted"], costs[f"{prefix}_manual"], s=3, alpha=0.25)
        end = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, end], [0, end], color="black", linewidth=1)
        ax.set(xlabel="AI-assisted (s)", ylabel="Manual (s)", title=prefix.upper())
    fig.savefig(out / "cost_distributions.png", dpi=150)
    plt.close(fig)


def audit() -> dict:
    data, models = resolve_path("data"), resolve_path("models")
    out = resolve_path("experiments") / "v3" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(data / "manifests" / "manifest.parquet")
    targets = pd.read_parquet(data / "targets" / "targets.parquet")
    locked = read_json(models / "policy" / "locked_policy.json")
    variant = models / "estimator" / locked["variant"]
    predictions = pd.read_parquet(variant / "predictions_final_test.parquet")
    decisions = pd.read_parquet(data / "decisions" / "decisions_final_test.parquet")
    frame = predictions.merge(targets, on=["image_id", "n_pred"], validate="one_to_one")
    deployed = decisions.set_index("image_id").loc[frame.image_id]
    replay = locked_routing_policy(locked).decide(predictions)
    assert np.array_equal(replay.route, deployed.route)
    profile = load_cost_profile()
    assisted = correction_cost(
        profile,
        targets.n_pred,
        targets.n_add,
        targets.n_delete,
        targets.n_resize,
        targets.n_relabel,
    )
    manual = manual_cost(profile, targets.n_gt)
    costs = pd.DataFrame(
        {
            "gt_assisted": frame.proxy_corr,
            "gt_manual": frame.proxy_manual,
            "gt_delta": frame.proxy_delta,
            "gt_ratio": frame.proxy_corr / frame.proxy_manual,
            "pred_assisted": frame.cost_correction,
            "pred_manual": frame.cost_manual,
            "pred_delta": frame.delta,
            "pred_ratio": frame.cost_correction / frame.cost_manual,
        }
    )
    final_cost = evaluated_route_cost(replay.route, frame.bad, frame.proxy_corr, frame.proxy_manual)
    oracle_cost = evaluated_route_cost(
        frame.oracle_route, frame.bad, frame.proxy_corr, frame.proxy_manual
    )
    calibrator = ConformalInterval.from_dict(locked["delta_interval"])
    raw_low, raw_high = frame.delta_low_raw, frame.delta_high_raw
    low, high = calibrator(np.minimum(raw_low, raw_high), np.maximum(raw_low, raw_high))
    manual_cases = frame.loc[
        frame.proxy_delta.le(0),
        [
            "image_id",
            "oracle_route",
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
            "delta",
        ],
    ].merge(manifest[["image_id", "scene", "weather", "time_of_day"]], on="image_id")
    manual_cases.sort_values("proxy_delta").to_csv(out / "oracle_manual_cases.csv", index=False)
    quantiles = costs.quantile(QUANTILES)
    quantiles.to_csv(out / "cost_quantiles.csv")
    plot_costs(costs, out)
    path = resolve_path("detector_weights")
    with path.open("rb") as stream:
        detector_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "splits": manifest.split.value_counts().to_dict(),
        "leakage": leakage(manifest),
        "detector_sha256": detector_hash,
        "invariants": invariant_failures(targets),
        "stored_target_cost_disagreements": {
            "assisted": int(np.count_nonzero(assisted != targets.proxy_corr)),
            "manual": int(np.count_nonzero(manual != targets.proxy_manual)),
            "delta": int(np.count_nonzero(manual - assisted != targets.proxy_delta)),
        },
        "historical": {
            "count": len(frame),
            "routes": replay.route.value_counts().to_dict(),
            "oracle_routes": frame.oracle_route.value_counts().to_dict(),
            "assisted_mae": float((frame.cost_correction - frame.proxy_corr).abs().mean()),
            "accuracy": float(replay.route.eq(frame.oracle_route).mean()),
            "proposed_mean": float(final_cost.mean()),
            "assisted_mean": float(frame.proxy_corr.mean()),
            "manual_mean": float(frame.proxy_manual.mean()),
            "oracle_mean": float(oracle_cost.mean()),
            "savings_percent": float(100 * (1 - final_cost.sum() / frame.proxy_manual.sum())),
            "jev_calls": int(deployed.called_jev.sum()),
            "pre_calibration_candidates_final": int(
                pd.DataFrame(
                    locked_routing_policy(locked)
                    .with_changes(accept_base_estimates=True)
                    .decide(predictions)
                )
                .route.eq("ACCEPT")
                .sum()
            ),
            "predicted_manual_at_zero_margin": int(frame.delta.le(0).sum()),
            "predicted_delta_min": float(frame.delta.min()),
            "predicted_delete_mae_on_oracle_manual": float(
                (frame.expected_delete - frame.n_delete).abs()[frame.proxy_delta.le(0)].mean()
            ),
        },
        "uncertainty": {
            "coverage": float(np.mean((low <= frame.proxy_delta) & (frame.proxy_delta <= high))),
            "mean_width": float(np.mean(high - low)),
            "crosses_zero": int(np.sum((low <= 0) & (high >= 0))),
            "point_outside": int(np.sum((frame.delta < low) | (frame.delta > high))),
            "point_sign_disagrees_with_interval": int(
                np.sum(((frame.delta <= 0) & (low > 0)) | ((frame.delta > 0) & (high < 0)))
            ),
        },
        "difficulty": {
            "zero": int(frame.estimated_gt_count.le(0).sum()),
            "saturated": int(frame.estimated_gt_count.ge(30).sum()),
        },
        "binary_oracle": {
            "manual": len(manual_cases),
            "ties": int(frame.proxy_delta.eq(0).sum()),
            "manual_strictly_cheaper": int(frame.proxy_delta.lt(0).sum()),
            "recoverable_vs_always_assisted": float(-frame.proxy_delta.clip(upper=0).sum()),
        },
    }
    write_json(out / "audit.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
