"""End-to-end run of the CLI stages on the 20 fixture images (PROJECT_PLAN §10.4).

The detector and DINOv3 are replaced by perturbed GT pre-labels and handcrafted features only,
so it runs on CPU in CI. Each fixture image is reused under several ids to reach 60 images.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as parquet
import pytest
from typer.testing import CliRunner

from alce.data.bdd_labels import load_bdd_labels
from alce.data.prepare import build_manifest_and_ground_truth
from alce.data.schema import GROUND_TRUTH_SCHEMA, MANIFEST_SCHEMA
from alce.detectors.infer import prediction_rows, to_predictions_table
from alce.pipeline import app

FIXTURE_DIRECTORY = Path(__file__).parent / "fixtures" / "bdd"
SPLIT_PLAN = (
    ["estimator_train"] * 36 + ["estimator_val"] * 8 + ["calibration"] * 8 + ["final_test"] * 8
)


def perturbed_predictions(ground_truth: pd.DataFrame, image_id: str, seed: int) -> pd.DataFrame:
    random_generator = np.random.default_rng(seed)
    boxes = ground_truth[["x1", "y1", "x2", "y2"]].to_numpy(float)
    classes = ground_truth["class_id"].to_numpy(int)
    keep = random_generator.random(len(boxes)) > 0.2 * (seed % 3)  # ADD on some images
    boxes = boxes[keep] + random_generator.normal(0, 2 + 3 * (seed % 2), size=(keep.sum(), 4))
    classes = classes[keep].copy()
    if len(classes) and seed % 4 == 0:
        classes[0] = (classes[0] + 1) % 10  # RELABEL
    if seed % 5 == 0:
        boxes = np.vstack([boxes, [[600, 300, 700, 400]]])  # DELETE
        classes = np.append(classes, 2)
    confidences = random_generator.uniform(0.3, 0.95, len(classes))
    below = np.array([[50, 50, 80, 90]]), np.array([0.1]), np.array([0])
    return prediction_rows(
        image_id,
        np.vstack([boxes, below[0]]),
        np.concatenate([confidences, below[1]]),
        np.concatenate([classes, below[2]]),
        0.25,
        "test-detector",
        1280,
        720,
    )


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("alce")
    images = load_bdd_labels(FIXTURE_DIRECTORY / "labels.json")
    manifest, ground_truth, _ = build_manifest_and_ground_truth(
        {"val": images}, {"val": FIXTURE_DIRECTORY / "images"}
    )
    manifest_rows, ground_truth_rows, prediction_frames = [], [], {}
    for index, split_name in enumerate(SPLIT_PLAN):
        source = manifest.iloc[index % len(manifest)]
        image_id = f"session{index // 2:03d}-{index:04d}"
        manifest_rows.append(
            source.to_dict()
            | {"image_id": image_id, "split": split_name, "group_id": f"session{index // 2:03d}",
               "sha256": f"{source['sha256'][:56]}{index:08d}"}
        )  # fmt: skip
        source_boxes = ground_truth[ground_truth["image_id"] == source["image_id"]]
        ground_truth_rows.append(source_boxes.assign(image_id=image_id))
        prediction_frames.setdefault(split_name, []).append(
            perturbed_predictions(source_boxes, image_id, seed=index)
        )
    data = root / "data"
    (data / "manifests").mkdir(parents=True)
    (data / "targets").mkdir(parents=True)
    parquet.write_table(
        pa.Table.from_pandas(
            pd.DataFrame(manifest_rows)[MANIFEST_SCHEMA.names], MANIFEST_SCHEMA,
            preserve_index=False,
        ),
        data / "manifests" / "manifest.parquet",
    )  # fmt: skip
    parquet.write_table(
        pa.Table.from_pandas(
            pd.concat(ground_truth_rows), GROUND_TRUTH_SCHEMA, preserve_index=False
        ),
        data / "targets" / "ground_truth.parquet",
    )
    for split_name, frames in prediction_frames.items():
        directory = data / "predictions" / split_name
        directory.mkdir(parents=True)
        parquet.write_table(
            to_predictions_table(pd.concat(frames, ignore_index=True)),
            directory / "part-00000.parquet",
        )
    return root


def run(arguments, root, monkeypatch):
    monkeypatch.setenv("ALCE_PATH_DATA", str(root / "data"))
    monkeypatch.setenv("ALCE_PATH_MODELS", str(root / "models"))
    monkeypatch.setenv("ALCE_PATH_EXPERIMENTS", str(root / "experiments"))
    result = CliRunner().invoke(app, arguments, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.output


def test_pipeline_runs_end_to_end(workspace, monkeypatch):
    root = workspace
    output = run(["build-targets"], root, monkeypatch)
    assert "oracle routes" in output
    targets = parquet.read_table(root / "data" / "targets" / "targets.parquet").to_pandas()
    assert len(targets) == 60
    assert "bad (severe_or_effort)" in output and "severe error:" in output
    # severe errors are a subset of all errors
    assert (targets["bad"] <= targets["bad_any"]).all()
    assert (targets["critical_miss"] <= targets["bad"]).all()
    np.testing.assert_array_equal(
        targets["n_gt"], targets["n_pred"] - targets["n_delete"] + targets["n_add"]
    )

    run(["extract-features", "--no-with-dinov3"], root, monkeypatch)
    run(["train-estimator", "--variants", "B4_direct,B5_operation"], root, monkeypatch)
    for variant in ("B4_direct", "B5_operation"):
        directory = root / "models" / "estimator" / variant
        assert (directory / "estimator.pkl").is_file()
        assert (directory / "predictions_final_test.parquet").is_file()
        out_of_fold = parquet.read_table(directory / "out_of_fold_estimator_train.parquet")
        assert out_of_fold.num_rows == 36
        assert {"effort", "effort_level", "p_effort_high"} <= set(out_of_fold.column_names)
        metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        assert {"effort", "effort_level", "effort_level_from_effort"} <= set(
            metrics["estimator_val"]
        )

    run(["retake-report", "--variant", "B5_operation"], root, monkeypatch)
    retake = json.loads(
        (root / "experiments" / "retake_report_estimator_val_B5_operation.json").read_text(
            encoding="utf-8"
        )
    )
    assert "predicted_effort" in retake["predicted_scores"]["good_bad_separation"]["auroc"]

    # targets built with another cost profile are refused (seconds would mix two scales)
    targets_path = root / "data" / "targets" / "targets.parquet"
    original = targets_path.read_bytes()
    stale = parquet.read_table(targets_path)
    column = stale.schema.get_field_index("cost_profile")
    stale = stale.set_column(column, "cost_profile", pa.array(["base_v1"] * stale.num_rows))
    parquet.write_table(stale, targets_path)
    monkeypatch.setenv("ALCE_PATH_DATA", str(root / "data"))
    monkeypatch.setenv("ALCE_PATH_MODELS", str(root / "models"))
    monkeypatch.setenv("ALCE_PATH_EXPERIMENTS", str(root / "experiments"))
    refused = CliRunner().invoke(app, ["tune-gate", "--variant", "B5_operation"])
    assert refused.exit_code != 0 and "build-targets" in refused.output
    targets_path.write_bytes(original)

    run(["tune-gate", "--variant", "B5_operation"], root, monkeypatch)
    locked_path = root / "models" / "policy" / "locked_policy.json"
    assert json.loads(locked_path.read_text(encoding="utf-8"))["fusion_enabled"] is False

    output = run(["calibrate"], root, monkeypatch)
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    # 8 calibration images cannot support ACCEPT (minimum 30 accepted): it stays off
    assert locked["accept_checks"]["base"]["accept_kept"] is False
    assert locked["accept_checks"]["base"]["image_count"] == 8
    assert locked["accept_checks"]["fused"]["accept_kept"] is False
    assert locked["delta_interval"]["calibration_count"] == 8

    output = run(["evaluate", "--resamples", "50"], root, monkeypatch)
    results = pd.read_csv(root / "experiments" / "final_test" / "policy_results.csv")
    methods = set(results["method"])
    assert {"B0_always_manual", "B1_always_correction", "B11_oracle", "B5_operation"} <= methods
    assert "B2b_class_calibrated_confidence" in methods and "gap_closed" in results
    # with the rework penalty, accepting everything no longer ties the oracle
    by_method = results.set_index("method")
    assert np.allclose(
        by_method["regret_accept_decisions"] + by_method["regret_correction_manual_choice"],
        by_method["regret"],
    )
    near_tie = pd.read_csv(root / "experiments" / "final_test" / "correction_manual_near_tie.csv")
    assert set(near_tie["split"]) == {"estimator_val", "final_test"}
    assert by_method.loc["B1a_always_accept", "regret"] > 0
    oracle = results.set_index("method").loc["B11_oracle"]
    assert oracle["regret"] == pytest.approx(0.0)
    assert (results["cost_per_image"] >= oracle["cost_per_image"] - 1e-9).all()
    experiment_directory = root / "experiments" / "final_test"
    curves = pd.read_csv(experiment_directory / "risk_coverage_curves.csv")
    assert {
        "B2_confidence_threshold",
        "B2b_class_calibrated_confidence",
        "B5_operation",
        "B11_oracle_ranking",
    } <= set(curves["method"])
    assert curves["coverage"].between(0, 1).all() and curves["risk"].between(0, 1).all()
    levels = pd.read_csv(experiment_directory / "risk_coverage_levels.csv")
    assert "B11_oracle_ranking" not in set(levels["method"])  # needs GT: no threshold
    report = json.loads((experiment_directory / "report.json").read_text("utf-8"))
    risk_coverage = report["risk_coverage"]
    assert "critical_miss" in report["estimator_metrics"]["B5_operation"]
    assert risk_coverage["B11_oracle_ranking"]["aurc"] <= risk_coverage["B5_operation"]["aurc"]

    run(["sensitivity"], root, monkeypatch)
    sensitivity_directory = root / "experiments" / "final_test" / "sensitivity"
    assert (sensitivity_directory / "summary_B5_operation.json").is_file()
    noisy = pd.read_csv(sensitivity_directory / "noisy_prelabel_B5_operation.csv")
    assert noisy["verify"].is_monotonic_increasing
    # dearer checking can only make MANUAL more attractive for the oracle
    assert noisy["oracle_manual_share"].is_monotonic_increasing
    relabel_effort = pd.read_csv(sensitivity_directory / "relabel_effort_B5_operation.csv")
    assert relabel_effort["effort_mean"].is_monotonic_increasing
    reference = relabel_effort.set_index("relabel_seconds").loc[3.1]
    assert reference["level_changed_share"] == 0.0

    run(["decide"], root, monkeypatch)
    decisions = parquet.read_table(root / "data" / "decisions" / "decisions_final_test.parquet")
    assert decisions.num_rows == 8
    assert "ACCEPT" not in set(decisions.column("route").to_pylist())


def fake_jev_transport(url, headers, body, timeout):
    """Typed answers that depend on the pre-label so fusion has something to learn."""
    request = json.loads(body)
    share = min(1.0, len(request["state"]["boxes"]) / 20)
    answers = {
        question: {"type": "noul", "noul": share}
        for question in ("missing", "many_missing", "extra_box", "localization", "wrong_class")
    }
    answers["needs_fix"] = {"type": "noul", "noul": 1 - share}
    answers["route"] = {
        "type": "choice",
        "probabilities": {"accept": 0.2, "correction": 0.5, "manual": 0.3},
    }
    response = {"model": request["model"], "answers": answers, "usage": {"input_tokens": 120}}
    return 200, {}, json.dumps(response).encode()


def test_build_controlled_sets_from_ground_truth(workspace, monkeypatch):
    root = workspace
    run(["build-targets"], root, monkeypatch)
    arguments = ["build-controlled-sets", "--split", "estimator_train", "--source",
                 "ground_truth", "--kinds", "drop,spawn", "--images-per-set", "4"]  # fmt: skip
    output = run(arguments, root, monkeypatch)
    directory = root / "data" / "controlled" / "estimator_train"
    selected = pd.read_parquet(directory / "controlled_images.parquet")
    assert set(selected["controlled_set"]) <= {"good", "bad"}
    assert (selected.loc[selected["controlled_set"] == "good", "f1_50"] >= 0.9).all()
    corrupted_targets = pd.read_parquet(directory / "corrupted_ground_truth_targets.parquet")
    good_count = int((selected["controlled_set"] == "good").sum())
    assert len(corrupted_targets) == good_count * 2 * 11
    assert good_count > 0  # the fixture has clean images (perturbation only every few seeds)
    assert "corruption_level" in output
    # GT itself is the level-0 variant: no error at all
    level_zero = corrupted_targets[corrupted_targets["corruption_level"] == 0.0]
    assert (level_zero["effort"] == 0.0).all()


def test_pipeline_with_jev_fusion_and_text_only_ablation(workspace, monkeypatch, tmp_path):
    import shutil

    import yaml

    import alce.judges.jev_adapter as jev_adapter
    from alce.configuration import configuration_directory

    root = workspace
    configs = tmp_path / "configs"
    shutil.copytree(configuration_directory(), configs)
    estimator_configuration = yaml.safe_load((configs / "estimator.yaml").read_text("utf-8"))
    estimator_configuration["fusion"]["minimum_successful_judgments"] = 10
    (configs / "estimator.yaml").write_text(yaml.safe_dump(estimator_configuration), "utf-8")
    monkeypatch.setenv("ALCE_CONFIG_DIR", str(configs))
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key-not-real")
    monkeypatch.setattr(jev_adapter, "urllib_transport", fake_jev_transport)

    run(["build-targets"], root, monkeypatch)
    run(["extract-features", "--no-with-dinov3"], root, monkeypatch)
    run(["train-estimator", "--variants", "B5_operation"], root, monkeypatch)
    variant = ["--variant", "B5_operation"]
    run(["collect-jev", *variant], root, monkeypatch)
    for split_name in ("estimator_val", "calibration", "final_test"):
        run(
            ["collect-jev", *variant, "--split", split_name, "--selection", "all"],
            root,
            monkeypatch,
        )
    # text-only ablation, kept apart from the configured (image) judgments
    run(["collect-jev", *variant, "--no-send-image"], root, monkeypatch)
    run(
        ["collect-jev", *variant, "--no-send-image", "--split", "final_test", "--selection", "all"],
        root,
        monkeypatch,
    )
    run(["train-fusion", *variant], root, monkeypatch)
    output = run(["train-fusion", *variant, "--no-send-image"], root, monkeypatch)
    assert "text_scores" in output
    fusion = root / "models" / "fusion" / "B5_operation"
    assert (fusion / "fused_final_test.parquet").is_file()
    assert (fusion / "ablations" / "text_scores" / "fused_final_test.parquet").is_file()

    run(["tune-gate", *variant], root, monkeypatch)
    locked_path = root / "models" / "policy" / "locked_policy.json"
    assert json.loads(locked_path.read_text(encoding="utf-8"))["fusion_enabled"] is True
    run(["calibrate"], root, monkeypatch)
    checks = json.loads(locked_path.read_text(encoding="utf-8"))["accept_checks"]
    # fused estimates are checked apart, on the images the gate sent to Jev
    assert checks["base"]["image_count"] == 8
    assert checks["fused"]["image_count"] <= checks["fused"]["called_count"] <= 8
    run(["evaluate", "--resamples", "20"], root, monkeypatch)

    results = pd.read_csv(root / "experiments" / "final_test" / "policy_results.csv")
    methods = set(results["method"])
    assert {
        "B8_jev_direct_decision",
        "B9_fusion_full_call",
        "B10_adaptive_fusion",
        "B9_fusion_full_call__text_scores",
    } <= methods
    report = json.loads((root / "experiments" / "final_test" / "report.json").read_text("utf-8"))
    jev_usage = report["compute"]["jev"]
    assert jev_usage["setting"] == "image_scores"
    assert jev_usage["call_count"] == 8 and jev_usage["failure_rate"] == 0.0
    assert jev_usage["token_usage_total"] == {"input_tokens": 960}
    assert report["compute"]["estimator_inference_ms_per_image"] > 0
    assert report["compute"]["stage_seconds_total"]["train-estimator"] > 0


def test_second_opinion_variant_end_to_end(workspace, tmp_path, monkeypatch):
    """1280 px run -> second-opinion features merged into the split features -> B8 trained and
    compared with B5 by the paired group bootstrap (fake detector: GT boxes at confidence 0.8)."""
    import shutil

    root = tmp_path / "copy"
    shutil.copytree(workspace, root)
    run(["build-targets"], root, monkeypatch)
    run(["extract-features", "--no-with-dinov3"], root, monkeypatch)
    ground_truth = parquet.read_table(root / "data" / "targets" / "ground_truth.parquet")
    ground_truth = ground_truth.to_pandas()
    manifest = parquet.read_table(root / "data" / "manifests" / "manifest.parquet").to_pandas()
    for split_name, rows in manifest.groupby("split"):
        frames = []
        for image_id in rows["image_id"]:
            boxes = ground_truth[ground_truth["image_id"] == image_id]
            frames.append(
                prediction_rows(
                    image_id,
                    boxes[["x1", "y1", "x2", "y2"]].to_numpy(float),
                    np.full(len(boxes), 0.8),
                    boxes["class_id"].to_numpy(int),
                    0.25,
                    "test-detector-1280",
                    1280,
                    720,
                )  # fmt: skip
            )
        directory = root / "data" / "predictions_second_opinion" / split_name
        directory.mkdir(parents=True)
        parquet.write_table(
            to_predictions_table(pd.concat(frames, ignore_index=True)),
            directory / "part-00000.parquet",
        )
    run(["extract-second-opinion-features"], root, monkeypatch)
    # flip opinion: the pre-label itself plays the mirrored run (every box confirmed)
    for split_name in manifest["split"].unique():
        source = root / "data" / "predictions" / split_name
        directory = root / "data" / "predictions_flip_opinion" / split_name
        directory.mkdir(parents=True)
        for part in source.glob("*.parquet"):
            (directory / part.name).write_bytes(part.read_bytes())
    run(["extract-second-opinion-features", "--kind", "flip"], root, monkeypatch)
    run(
        ["train-estimator", "--variants", "B5_operation,B8_second_opinion,B9_flip_opinion"],
        root,
        monkeypatch,
    )
    flip_out_of_fold = parquet.read_table(
        root / "models" / "estimator" / "B9_flip_opinion" / "out_of_fold_estimator_train.parquet"
    )
    assert flip_out_of_fold.num_rows == 36
    run(
        ["compare-variants", "--candidate", "B9_flip_opinion", "--baseline",
         "B8_second_opinion", "--resamples", "20"],
        root, monkeypatch,
    )  # fmt: skip
    assert (
        root / "experiments" / "compare_B9_flip_opinion_vs_B8_second_opinion_out_of_fold.json"
    ).is_file()
    estimator_directory = root / "models" / "estimator" / "B8_second_opinion"
    assert (estimator_directory / "predictions_final_test.parquet").is_file()
    run(["compare-variants", "--resamples", "30"], root, monkeypatch)
    result = json.loads(
        (
            root / "experiments" / "compare_B8_second_opinion_vs_B5_operation_out_of_fold.json"
        ).read_text(encoding="utf-8")
    )
    assert result["decision"] in ("keep candidate", "keep baseline")
    assert result["images"] == 36
    assert "bad_auroc" in result["metrics"]
