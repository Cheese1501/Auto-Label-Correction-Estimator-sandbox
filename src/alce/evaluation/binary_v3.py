"""Evaluate V3 on regenerated GT, select on validation, and publish versioned artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import confusion_matrix

from alce.configuration import load_configuration, resolve_path
from alce.data.splits import split_assignment_sha256
from alce.detectors.infer import file_sha256
from alce.estimators.base import LightGBMSettings
from alce.estimators.estimator import ImageEstimator
from alce.estimators.uncertainty import fit_conformal_interval
from alce.evaluation.audit_v3 import leakage, write_json
from alce.evaluation.cleaned_features import repair_detector_features
from alce.evaluation.logic_reference import reference_evaluation
from alce.pipeline import load_split_features
from alce.routing.binary import (
    AI_ASSISTED,
    EXPERIMENT_VERSION,
    MANUAL,
    ROUTES,
    BinaryRoutingPolicy,
    cost_route,
    interval_for,
    uncertainty_status,
)
from alce.routing.decide import build_decisions
from alce.simulator.cost import correction_cost, load_cost_profile, manual_cost

OPS = ("add", "delete", "resize", "relabel")
EXISTING = ("B4_direct", "B5_operation", "B6_dinov3_global", "B7_dinov3_dense")
YOLO = ("yolo_confidence", "box_geometry")
STATS = ("image_statistics",)
GLOBAL = ("dinov3_global",)
DENSE = ("dinov3_dense",)
ABLATIONS = {
    "image_statistics_only": STATS,
    "yolo_only": YOLO,
    "dinov3_only": GLOBAL + DENSE,
    "yolo_dinov3_global": YOLO + GLOBAL,
    "yolo_dinov3_dense": YOLO + DENSE,
}


def proxy_costs(frame: pd.DataFrame, profile, prefix: str, ground_truth: bool):
    assisted = correction_cost(profile, frame.n_pred, *(frame[f"{prefix}{op}"] for op in OPS))
    manual = manual_cost(profile, frame["n_gt" if ground_truth else "estimated_gt_count"])
    return assisted, manual


def routing_metrics(routes, assisted, manual) -> dict:
    routes = np.asarray(routes)
    assisted, manual = np.asarray(assisted, np.float64), np.asarray(manual, np.float64)
    if (
        routes.ndim != 1
        or not routes.size
        or assisted.shape != routes.shape
        or manual.shape != routes.shape
    ):
        raise ValueError("routing metrics require equally sized, nonempty vectors of paired rows")
    if not np.isin(routes, ROUTES).all():
        raise ValueError("V3 evaluation received a non-binary route")
    oracle = cost_route(assisted, manual)
    matrix = confusion_matrix(oracle, routes, labels=ROUTES)
    actual, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    tp = matrix.diagonal()
    precision = np.divide(tp, predicted, out=np.zeros(2), where=predicted != 0)
    recall = np.divide(tp, actual, out=np.zeros(2), where=actual != 0)
    f1 = np.divide(
        2 * precision * recall, precision + recall, out=np.zeros(2), where=(precision + recall) != 0
    )
    spent = np.where(routes == AI_ASSISTED, assisted, manual)
    regret = spent - np.minimum(assisted, manual)
    manual_ci = (
        list(binomtest(int(tp[1]), int(actual[1])).proportion_ci(confidence_level=0.95))
        if actual[1]
        else None
    )
    return {
        "count": len(routes),
        "distribution": dict(zip(ROUTES, predicted.tolist(), strict=True)),
        "oracle_distribution": dict(zip(ROUTES, actual.tolist(), strict=True)),
        "confusion": matrix.tolist(),
        "accuracy": float(tp.sum() / len(routes)),
        "balanced_accuracy": float(recall[actual != 0].mean()),
        "macro_f1": float(f1[(actual + predicted) > 0].mean()),
        "precision": {
            route: float(value) if support else None
            for route, value, support in zip(ROUTES, precision, predicted, strict=True)
        },
        "recall": {
            route: float(value) if support else None
            for route, value, support in zip(ROUTES, recall, actual, strict=True)
        },
        "manual_recall_ci95": manual_ci,
        "total_cost": float(spent.sum()),
        "mean_cost": float(spent.mean()),
        "total_regret": float(regret.sum()),
        "mean_regret": float(regret.mean()),
        "oracle_gap": float(regret.mean()),
        "saved_seconds_vs_manual": float(manual.sum() - spent.sum()),
        "savings_vs_manual": float(1 - spent.sum() / manual.sum()) if manual.sum() else None,
        "additional_savings": float(1 - spent.sum() / assisted.sum()) if assisted.sum() else None,
    }


def regression(observed, estimate) -> dict:
    error = np.asarray(estimate) - np.asarray(observed)
    spearman = spearmanr(observed, estimate).statistic
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "spearman": float(spearman) if np.isfinite(spearman) else None,
    }


def estimate_metrics(target, estimates, gaps=None) -> dict:
    scores = {
        "assisted": regression(target.proxy_corr, estimates.cost_correction),
        "manual": regression(target.proxy_manual, estimates.cost_manual),
        "gap": regression(target.proxy_delta, estimates.delta if gaps is None else gaps),
        "quality_mae": float((target.quality.to_numpy() - estimates.quality).abs().mean()),
    }
    if estimates.expected_add.notna().all():
        scores["operation_mae"] = {
            op: float((target[f"n_{op}"].to_numpy() - estimates[f"expected_{op}"]).abs().mean())
            for op in OPS
        }
    return scores


def fit_threshold(score, gap) -> float:
    """Fit a simple lower-tail MANUAL rule by GT cost on the validation split."""
    order = np.argsort(score, kind="stable")
    ranked = np.asarray(score)[order]
    if not np.isfinite(ranked).all():
        raise ValueError("baseline score contains missing values")
    changes = np.r_[ranked[1:] != ranked[:-1], True]
    excess = np.cumsum(np.asarray(gap)[order])[changes]
    best = np.argmin(np.r_[0.0, excess])
    return float(ranked[changes][best - 1] if best else np.nextafter(ranked.min(), -np.inf))


def paired_mae_delta(target, baseline, contender, seed=43) -> dict:
    changes = np.abs(contender - target) - np.abs(baseline - target)
    rng = np.random.default_rng(seed)
    bootstrap = np.array([rng.choice(changes, len(changes)).mean() for _ in range(1000)])
    return {"delta": float(changes.mean()), "ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist()}


def fit_density(train_counts) -> dict:
    # A smooth monotone map that gives the training median a score of 0.5.
    scale = float(np.median(train_counts))
    return {"scale": max(1.0, scale), "fit_split": "estimator_train"}


def interval_report(frame, target, density_scale: float) -> dict:
    low, high = frame.delta_low.to_numpy(), frame.delta_high.to_numpy()
    actual = target.proxy_delta.to_numpy()
    covered = (low <= actual) & (actual <= high)
    uncertainty = uncertainty_status(low, high)
    density = frame.estimated_gt_count / (frame.estimated_gt_count + density_scale)
    rows = {}
    for name, mask in {
        "easy": density < 0.33,
        "medium": (density >= 0.33) & (density < 0.67),
        "hard": density >= 0.67,
        "gap_le_0": frame.delta <= 0,
        "gap_0_to_30": (frame.delta > 0) & (frame.delta <= 30),
        "gap_gt_30": frame.delta > 30,
    }.items():
        rows[name] = {
            "count": int(mask.sum()),
            "coverage": float(covered[mask].mean()) if mask.any() else None,
        }
    return {
        "nominal_coverage": 0.9,
        "coverage": float(covered.mean()),
        "mean_width": float((high - low).mean()),
        "crosses_zero": int(np.count_nonzero(uncertainty == "crosses_zero")),
        "point_outside": int(((frame.delta < low) | (frame.delta > high)).sum()),
        "point_sign_disagrees_with_interval": int(
            (((frame.delta <= 0) & (low > 0)) | ((frame.delta > 0) & (high < 0))).sum()
        ),
        "subgroups": rows,
    }


def run(limit: int | None = None, audit_retrain: bool = False) -> dict:
    data, models = resolve_path("data"), resolve_path("models")
    run_name = "v3_logic" if audit_retrain else "v3"
    root = resolve_path("experiments") / (run_name if limit is None else f"{run_name}_smoke")
    root.mkdir(parents=True, exist_ok=True)
    target_table = pd.read_parquet(
        resolve_path("experiments") / "v3" / "rematched_targets.parquet"
    ).set_index("image_id")
    manifest = pd.read_parquet(data / "manifests" / "manifest.parquet")
    if any(check["cross_split_keys"] or check["missing"] for check in leakage(manifest).values()):
        raise ValueError("split isolation audit failed")
    profile = load_cost_profile()
    settings = replace(
        LightGBMSettings.from_configuration(),
        **{
            "maximum_boosting_rounds": 450,
            "early_stopping_rounds": 45,
            "thread_count": 4,
        },
    )
    repaired = {}

    def load(split):
        features = load_split_features(split)
        matching = manifest[manifest.split.eq(split)].set_index("image_id")
        if set(features.image_id) != set(matching.index):
            raise ValueError(f"feature cache does not match {split} manifest")
        if audit_retrain:
            repaired[split] = repair_detector_features(features, matching, split)
        if split == "final_test" and limit is not None:
            features = features.sample(n=limit, random_state=settings.seed)
        features = features.reset_index(drop=True)
        if features.feature_version.nunique(dropna=False) != 1:
            raise ValueError(f"{split}: inconsistent cached feature versions")
        target = target_table.loc[features.image_id].reset_index()
        if not (features["box_geometry__prelabel_count"].to_numpy() == target.n_pred).all():
            raise ValueError(f"{split}: prelabel counts are misaligned")
        return features, target, matching.loc[features.image_id, "group_id"]

    train, train_target, train_groups = load("estimator_train")
    val, val_target, _ = load("estimator_val")
    fit_results, latency = {}, {}
    fit_groups = {name: ("operation", groups) for name, groups in ABLATIONS.items()}
    if audit_retrain:
        for name in EXISTING:
            spec = load_configuration("estimator")["variants"][name]
            fit_groups[name] = (spec["kind"], tuple(spec["feature_groups"]))
    for name, (kind, groups) in fit_groups.items():
        print(f"Fit {name}", flush=True)
        estimator = ImageEstimator(kind, groups, settings, profile).fit(
            train, train_target, train_groups, val, val_target
        )
        fit_results[name] = estimator
    columns = [col for col in train if col.startswith(tuple(g + "__" for g in YOLO + STATS))]
    params = dict(n_estimators=350, learning_rate=0.03, n_jobs=4, random_state=42, verbosity=-1)
    gap_model = LGBMRegressor(**params).fit(train[columns], train_target.proxy_delta)
    # The loss for the wrong route is |delta|. Ties carry zero cost.
    classifier = LGBMClassifier(**params).fit(
        train[columns],
        train_target.proxy_delta.lt(0),
        sample_weight=train_target.proxy_delta.abs(),
    )
    density = fit_density(train_target.n_gt)
    del train, train_target

    def estimates(name, split, features):
        if name in EXISTING and not audit_retrain:
            path = models / "estimator" / name / f"predictions_{split}.parquet"
            return (
                pd.read_parquet(path)
                .set_index("image_id", drop=False)
                .loc[features.image_id]
                .reset_index(drop=True)
            )
        start = time.perf_counter()
        result = fit_results[name].predict(features, profile)
        latency[name] = 1000 * (time.perf_counter() - start) / len(features)
        return result

    def scores(features, base):
        gap = gap_model.predict(features[columns])
        return {
            "C_direct_gap": gap,
            "D_cost_classifier": 0.5 - classifier.predict_proba(features[columns])[:, 1],
            "E_hybrid_gap": (gap + base.delta.to_numpy()) / 2,
        }

    def candidates(split, features, target):
        assessed, frames, selections = {}, {}, {}
        for name in (*EXISTING, *ABLATIONS):
            frame = estimates(name, split, features)
            frames[name] = frame
            selections[name] = cost_route(frame.cost_correction, frame.cost_manual)
            assessed[name] = routing_metrics(
                selections[name], target.proxy_corr, target.proxy_manual
            )
            assessed[name]["estimation"] = estimate_metrics(target, frame)
        base = frames["B5_operation"]
        for name, gap in scores(features, base).items():
            routes = np.where(gap > 0, AI_ASSISTED, MANUAL)
            selections[name] = routes
            assessed[name] = routing_metrics(routes, target.proxy_corr, target.proxy_manual)
            if name != "D_cost_classifier":
                assessed[name]["estimation"] = {"gap": regression(target.proxy_delta, gap)}
        return assessed, frames, selections

    validation, _, _ = candidates("estimator_val", val, val_target)
    confidence = "yolo_confidence__confidence_mean"
    count = "box_geometry__prelabel_count"
    thresholds = {
        "confidence": fit_threshold(val[confidence].fillna(0), val_target.proxy_delta),
        "object_count": fit_threshold(val[count], val_target.proxy_delta),
    }
    # The serving shortlist consists of cost-compatible operation estimators with held-out
    # probability calibration. Other methods remain independently evaluated challengers.
    selected = min(EXISTING[1:], key=lambda name: validation[name]["total_regret"])
    print(f"Locked on estimator_val: {selected}", flush=True)
    calibration_features, calibration_target, _ = load("calibration")
    calibration_frame = estimates(selected, "calibration", calibration_features)
    interval = fit_conformal_interval(
        calibration_frame.delta_low_raw,
        calibration_frame.delta_high_raw,
        calibration_target.proxy_delta,
        0.9,
    )
    del val, calibration_features

    features, target, _ = load("final_test")
    assessed, frames, selections = candidates("final_test", features, target)
    final = interval_for(frames[selected], interval)
    routes = cost_route(final.cost_correction, final.cost_manual)
    oracle = cost_route(target.proxy_corr, target.proxy_manual)
    baselines = {
        "always_manual": np.full(len(target), MANUAL),
        "always_assisted": np.full(len(target), AI_ASSISTED),
        "confidence": np.where(
            features[confidence].fillna(0) <= thresholds["confidence"], MANUAL, AI_ASSISTED
        ),
        "object_count": np.where(
            features[count] <= thresholds["object_count"], MANUAL, AI_ASSISTED
        ),
        "proposed": routes,
        "oracle": oracle,
    }
    for name, selection in baselines.items():
        assessed[name] = routing_metrics(selection, target.proxy_corr, target.proxy_manual)
    selections.update(baselines)
    truth_mapping = {
        row.image_id: (float(row.proxy_corr), float(row.proxy_manual))
        for row in target.itertuples()
    }
    audited = {}
    for name, selection in selections.items():
        independent = reference_evaluation(
            truth_mapping, dict(zip(features.image_id, selection, strict=True))
        )
        for metric in (
            "confusion",
            "total_cost",
            "total_regret",
            "savings_vs_manual",
            "additional_savings",
        ):
            if not np.allclose(independent[metric], assessed[name][metric], rtol=0, atol=1e-10):
                raise AssertionError(f"independent evaluation disagrees for {name}/{metric}")
        audited[name] = independent
    assessed["proposed"]["estimation"] = estimate_metrics(target, final)
    sensitivity = []
    for name in ("fast", profile.name, "careful"):
        current = load_cost_profile(name)
        actual = proxy_costs(target, current, "n_", True)
        inferred = cost_route(*proxy_costs(final, current, "expected_", False))
        sensitivity.append(
            {
                "profile": name,
                "agreement_with_default": float(np.mean(inferred == routes)),
                "always_assisted_total": float(np.sum(actual[0])),
                "always_manual_total": float(np.sum(actual[1])),
                "oracle_total": float(np.minimum(*actual).sum()),
                **routing_metrics(inferred, *actual),
            }
        )
    richness = {}
    for group in GLOBAL + DENSE:
        cache = features.filter(regex=f"^{group}__")
        vectors = cache.to_numpy()
        richness[group] = {
            "dimensions": len(cache.columns),
            "missing_rows": int((~np.isfinite(vectors)).any(axis=1).sum()),
            "constant_dimensions": int(cache.var().eq(0).sum()),
            "duplicate_rows": int(cache.duplicated().sum()),
            "embedding_nonfinite_rows": int(
                (~np.isfinite(cache.loc[:, cache.columns.str[-1].str.isdigit()])).any(axis=1).sum()
            ),
        }
    importance = {}
    for name in EXISTING[1:]:
        fitted = (
            fit_results[name]
            if audit_retrain
            else ImageEstimator.load(models / "estimator" / name / "estimator.pkl")
        )
        gains = {}
        for head in OPS:
            model = fitted.models[head]
            for column, value in zip(
                model.feature_name(), model.feature_importance("gain"), strict=True
            ):
                group = column.split("__", 1)[0]
                gains[group] = gains.get(group, 0.0) + float(value)
        importance[name] = {group: gain / sum(gains.values()) for group, gain in gains.items()}
    meta = {
        "variant": selected,
        "experiment_version": EXPERIMENT_VERSION,
        "cost_profile": profile.name,
        "selected_on": "estimator_val",
        "delta_interval": interval.to_dict(),
        "density": density,
        "fusion_enabled": False,
        "thresholds": thresholds,
    }
    checkpoint = models / "estimator" / selected / "estimator.pkl"
    if audit_retrain:
        checkpoint = root / "checkpoints" / selected / "estimator.pkl"
        fit_results[selected].delta_interval = interval
        fit_results[selected].feature_version = str(features.feature_version.iloc[0])
        fit_results[selected].save(checkpoint)
    detector = resolve_path("detector_weights")
    configuration = {
        name: load_configuration(name)
        for name in ("estimator", "detector", "matching", "cost_profiles", "dinov3", "web")
    }
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    meta["provenance"] = {
        "estimator_sha256": file_sha256(checkpoint),
        "detector_sha256": file_sha256(detector),
        "estimator_path": str(checkpoint),
        "detector_path": str(detector),
        "split_sha256": split_assignment_sha256(manifest),
        "manifest_sha256": file_sha256(data / "manifests" / "manifest.parquet"),
        "configuration_sha256": hashlib.sha256(
            json.dumps(configuration, sort_keys=True).encode()
        ).hexdigest(),
        "matching": configuration["matching"],
        "cost_weights": profile.weights(),
        "feature_columns": features.columns.tolist(),
        "seed": settings.seed,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "git_head": revision.stdout.strip() or None,
    }
    report_variant = f"{selected}@v3{'-logic' if audit_retrain else ''}"
    report = {
        **meta,
        "model_version": report_variant,
        "split": "final_test",
        "smoke": limit is not None,
        "feature_version": str(features.feature_version.iloc[0]),
        "methods": assessed,
        "independent_reference": audited,
        "repaired_feature_images": repaired,
        "validation": validation,
        "sensitivity": sensitivity,
        "interval": interval_report(final, target, density["scale"]),
        "system": {"automatic_jev_calls": 0, "jev_error_rate": None, "jev_cost": None},
        "feature_cache": richness,
        "gain_share": importance,
        "cached_feature_predict_ms": latency,
        "paired_assisted_mae": {
            name: paired_mae_delta(
                target.proxy_corr.to_numpy(),
                frames["B5_operation"].cost_correction.to_numpy(),
                frames[name].cost_correction.to_numpy(),
            )
            for name in ("B6_dinov3_global", "B7_dinov3_dense")
        },
    }
    decisions = build_decisions(final, BinaryRoutingPolicy(), report["model_version"], profile.name)
    decisions["experiment_version"] = EXPERIMENT_VERSION
    decisions["oracle_route_v3"] = oracle
    decision_path = root / "decisions_final_test.parquet"
    decisions.to_parquet(decision_path, index=False)
    report["decision_sha256"] = file_sha256(decision_path)
    pd.DataFrame({"image_id": features.image_id, **selections}).to_parquet(
        root / "route_replay.parquet", index=False
    )
    target.assign(
        assisted_cost=target.proxy_corr,
        manual_cost=target.proxy_manual,
        cost_difference=target.proxy_delta,
        effort_ratio=target.proxy_corr / target.proxy_manual,
        oracle_route_v3=oracle,
    ).to_parquet(root / "oracle_final_test.parquet", index=False)
    write_json(root / "final_test" / "report.json", report)
    if limit is None and not audit_retrain:
        write_json(models / "policy" / "binary_v3.json", meta)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Score a deterministic smoke subset only.")
    parser.add_argument(
        "--audit-retrain",
        action="store_true",
        help="Repair invalid cached boxes and refit under experiments/v3_logic.",
    )
    arguments = parser.parse_args()
    run(arguments.limit, arguments.audit_retrain)
