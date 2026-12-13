"""Read-only data and model checks on the local ALCE artifacts."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from alce.configuration import load_configuration, resolve_path
from alce.data.prepare import file_sha256, relocate_image_paths
from alce.estimators.estimator import ImageEstimator
from alce.evaluation.audit_v3 import leakage, write_json
from alce.features.extract import load_rgb
from alce.features.handcrafted import (
    BOX_GEOMETRY_NAMES,
    YOLO_CONFIDENCE_NAMES,
    column_names,
    compute_box_features,
)
from alce.matching.taxonomy import MatchingParameters, classify_operations
from alce.pipeline import load_split_features
from alce.routing.binary import cost_route
from alce.service.schema import density_fields
from alce.simulator.cost import correction_cost, load_cost_profile

COORDS = ["x1", "y1", "x2", "y2"]


def inspect_image(row):
    path = Path(row.path)
    if not path.is_file():
        return "missing"
    try:
        with Image.open(path) as image:
            image.load()
            if image.size != (row.width, row.height):
                return "dimensions"
        return "ok" if file_sha256(path) == row.sha256 else "hash"
    except (OSError, ValueError):
        return "corrupt"


def check_error_injections(features, manifest, predictions, gt, model) -> dict:
    """Measure wrong directional assisted-cost changes only where GT proxy cost increases."""
    targets = gt.groupby("image_id", sort=False)
    detections = predictions.groupby("image_id", sort=False)
    parameters, profile = MatchingParameters.from_configuration(), load_cost_profile()
    threshold = load_configuration("detector")["predict"]["prelabel_confidence_threshold"]
    columns = column_names("yolo_confidence", YOLO_CONFIDENCE_NAMES) + column_names(
        "box_geometry", BOX_GEOMETRY_NAMES
    )
    kinds = ("remove_correct", "add_false_candidate", "shift_correct", "change_class")
    altered = {kind: features.copy() for kind in kinds}
    actual_deltas = {kind: np.zeros(len(features)) for kind in kinds}
    applied = {kind: np.zeros(len(features), dtype=bool) for kind in kinds}
    for row_index, image_id in enumerate(features.image_id):
        if image_id not in detections.groups:
            continue
        boxes, truth = detections.get_group(image_id), targets.get_group(image_id)
        width, height = manifest.loc[image_id, ["width", "height"]]

        def operations(frame, truth):
            prelabels = frame[frame.is_prelabel]
            return classify_operations(
                prelabels[COORDS], prelabels.class_id, truth[COORDS], truth.class_id, parameters
            ), prelabels

        def assisted(ops, n_pred):
            return correction_cost(
                profile, n_pred, ops.n_add, ops.n_delete, ops.n_resize, ops.n_relabel
            )

        original, prelabels = operations(boxes, truth)
        usable = np.flatnonzero(np.asarray(original.prediction_operations) == "keep")
        if not len(usable):
            continue
        index = prelabels.index[usable[0]]
        changed_class = boxes.copy()
        changed_class.at[index, "class_id"] = (boxes.at[index, "class_id"] + 1) % 10
        shifted = boxes.copy()
        shift = 0.3 * (boxes.at[index, "x2"] - boxes.at[index, "x1"])
        if boxes.at[index, "x2"] + shift > width:
            shift = -shift
        if boxes.at[index, "x1"] + shift < 0:
            continue
        shifted.loc[index, ["x1", "x2"]] += shift
        extra = boxes.loc[[index]].copy()
        extra.loc[:, COORDS] = [0.0, height * 0.8, width * 0.03, height * 0.85]
        transformations = (boxes.drop(index), pd.concat([boxes, extra]), shifted, changed_class)
        for kind, change in zip(kinds, transformations, strict=True):
            ops, pre = operations(change, truth)
            actual_deltas[kind][row_index] = assisted(ops, len(pre)) - assisted(
                original, len(prelabels)
            )
            values = np.concatenate(compute_box_features(change, width, height, threshold))
            altered[kind].loc[features.index[row_index], columns] = values.astype(np.float32)
            applied[kind][row_index] = True
    base = model.predict(features).cost_correction.to_numpy()
    report = {}
    for kind, frame in altered.items():
        change = model.predict(frame).cost_correction.to_numpy() - base
        cost_up = applied[kind] & (actual_deltas[kind] > 0)
        report[kind] = {
            "applied": int(applied[kind].sum()),
            "gt_assisted_cost_increased": int(cost_up.sum()),
            "predicted_assisted_cost_decreased": int(np.sum(cost_up & (change < -1e-6))),
            "predicted_assisted_cost_unchanged": int(np.sum(cost_up & (abs(change) <= 1e-6))),
        }
    return report


def evidence(with_dino: bool = False) -> dict:
    data, models = resolve_path("data"), resolve_path("models")
    manifest = pd.read_parquet(data / "manifests" / "manifest.parquet")
    rows = relocate_image_paths(
        manifest,
        {split: resolve_path(f"bdd_images_{split}") for split in manifest.official_split.unique()},
    )
    gt = pd.read_parquet(data / "targets" / "ground_truth.parquet")
    with ThreadPoolExecutor(max_workers=8) as executor:
        outcomes = list(executor.map(inspect_image, rows.itertuples()))
    disk = pd.crosstab(rows.split, outcomes).to_dict(orient="index")
    features = load_split_features("final_test")
    actual = pd.read_parquet(data / "targets" / "targets.parquet").set_index("image_id")
    actual = actual.loc[features.image_id]
    final = pd.read_parquet(resolve_path("experiments") / "v3" / "decisions_final_test.parquet")
    final = final.set_index("image_id").loc[features.image_id]
    count = final.n_pred - final.expected_delete + final.expected_add
    density = density_fields(count, 17.0)
    score = density["difficulty"]
    report = {
        "disk": disk,
        "leakage": leakage(manifest),
        "ground_truth_unknown_ids": int((~gt.image_id.isin(manifest.image_id)).sum()),
        "ground_truth_duplicate_box_keys": int(gt.duplicated(["image_id", "box_index"]).sum()),
        "manifest_without_boxes": int((~manifest.image_id.isin(gt.image_id)).sum()),
        "density": {
            "mean": float(score.mean()),
            "zero": int(np.count_nonzero(score == 0)),
            "one": int(np.count_nonzero(score == 1)),
            "quantiles": np.quantile(score, [0, 0.01, 0.05, 0.5, 0.95, 0.99, 1]).tolist(),
            "levels": pd.Series(density["level"]).value_counts().to_dict(),
            "hard_quality_ge_08": int(
                ((density["level"] == "HARD") & (final.quality >= 0.8)).sum()
            ),
            "easy_quality_lt_05": int(((density["level"] == "EASY") & (final.quality < 0.5)).sum()),
        },
    }
    regression = {}
    for split, filename in (
        ("estimator_train", "out_of_fold_estimator_train"),
        ("estimator_val", "predictions_estimator_val"),
        ("final_test", "predictions_final_test"),
    ):
        est = pd.read_parquet(models / "estimator" / "B5_operation" / f"{filename}.parquet")
        proxy = pd.read_parquet(data / "targets" / "targets.parquet").set_index("image_id")
        joined = est.join(
            proxy[["proxy_corr", "proxy_delta", "n_add", "n_delete"]],
            on="image_id",
            validate="one_to_one",
        )
        regression[split] = {
            "assisted_mae": float((joined.cost_correction - joined.proxy_corr).abs().mean()),
            "gap_mae": float((joined.delta - joined.proxy_delta).abs().mean()),
            "delta_std": float(joined.delta.std()),
            "actual_delta_std": float(joined.proxy_delta.std()),
            "groups": {},
        }
        for label, mask in {
            "near_boundary_10s": joined.proxy_delta.abs().le(10),
            "many_missing_ge_5": joined.n_add.ge(5),
            "many_extra_ge_5": joined.n_delete.ge(5),
        }.items():
            regression[split]["groups"][label] = {
                "count": int(mask.sum()),
                "delta_mae": float(
                    (joined.loc[mask, "delta"] - joined.loc[mask, "proxy_delta"]).abs().mean()
                )
                if mask.any()
                else None,
            }
    report["generalization"] = regression
    b5 = ImageEstimator.load(models / "estimator" / "B5_operation" / "estimator.pkl")
    perturbations = features.sample(n=min(120, len(features)), random_state=91)
    detector = pd.read_parquet(data / "predictions" / "final_test")
    report["error_injection"] = check_error_injections(
        perturbations,
        rows.set_index("image_id"),
        detector[detector.image_id.isin(perturbations.image_id)],
        gt[gt.image_id.isin(perturbations.image_id)],
        b5,
    )
    sample = features.sample(n=min(2000, len(features)), random_state=42)
    truth = actual.loc[sample.image_id, "proxy_corr"].to_numpy()
    estimator = ImageEstimator.load(models / "estimator" / "B7_dinov3_dense" / "estimator.pkl")
    base = estimator.predict(sample)
    assert np.array_equal(base.delta, estimator.predict(sample.iloc[:, ::-1]).delta)
    permutation = np.random.default_rng(42).permutation(len(sample))
    report["dino_permutation"] = {}
    for group in ("dinov3_global", "dinov3_dense"):
        changed = sample.copy()
        columns = changed.columns[changed.columns.str.startswith(group + "__")]
        changed.loc[:, columns] = changed[columns].iloc[permutation].to_numpy()
        predicted = estimator.predict(changed)
        report["dino_permutation"][group] = {
            "n": len(sample),
            "mae_original": float(np.abs(base.cost_correction - truth).mean()),
            "mae_permuted": float(np.abs(predicted.cost_correction - truth).mean()),
            "mean_absolute_prediction_change": float(
                (predicted.cost_correction - base.cost_correction).abs().mean()
            ),
            "route_changes": int(
                np.count_nonzero(
                    cost_route(base.cost_correction, base.cost_manual)
                    != cost_route(predicted.cost_correction, predicted.cost_manual)
                )
            ),
        }
    if with_dino:
        from alce.features.dinov3 import DinoRunner, DinoSettings

        runner = DinoRunner(DinoSettings.from_configuration(), device="cpu")
        paths = rows.set_index("image_id").loc[sample.image_id.iloc[:2], "path"]
        images = [load_rgb(Path(path)) for path in paths]
        batch_cls, batch_patch = runner(images)
        single_cls, single_patch = runner(images[:1])
        reversed_cls, reversed_patch = runner(images[::-1])
        report["dino_batch"] = {
            "cls_single_diff_max": float(np.max(np.abs(batch_cls[:1] - single_cls))),
            "patch_single_diff_max": float(np.max(np.abs(batch_patch[:1] - single_patch))),
            "cls_reverse_diff_max": float(np.max(np.abs(batch_cls - reversed_cls[::-1]))),
            "patch_reverse_diff_max": float(np.max(np.abs(batch_patch - reversed_patch[::-1]))),
            "distinct_image_cls_l2": float(np.linalg.norm(batch_cls[0] - batch_cls[1])),
            "dtype": str(batch_cls.dtype),
            "shape_cls": list(batch_cls.shape),
            "shape_patch": list(batch_patch.shape),
        }
        np.testing.assert_allclose(batch_cls[:1], single_cls, atol=0.001, rtol=0.0001)
        np.testing.assert_allclose(batch_patch[:1], single_patch, atol=0.001, rtol=0.0001)
        np.testing.assert_allclose(batch_patch, reversed_patch[::-1], atol=0.001, rtol=0.0001)
    write_json(resolve_path("experiments") / "v3_logic" / "logic_checks.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-dino", action="store_true")
    evidence(parser.parse_args().with_dino)
