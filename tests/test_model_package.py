"""Model package shared outside Git: zip, manifest, check after unzipping."""

import json
import zipfile

import pytest

from alce.service.model_package import (
    MANIFEST_PATH,
    check_model_package,
    serving_package_entries,
    write_model_package,
)


def make_artifacts(root, with_judge=True):
    models = root / "models_source"
    (models / "policy").mkdir(parents=True)
    (models / "policy" / "locked_policy.json").write_text(json.dumps({"variant": "B5c_context"}))
    estimator = models / "estimator" / "B5c_context"
    estimator.mkdir(parents=True)
    (estimator / "estimator.pkl").write_bytes(b"estimator")
    (estimator / "metrics.json").write_text("{}")
    (estimator / "predictions_calibration.parquet").write_bytes(b"not packaged")
    detector = root / "best.pt"
    detector.write_bytes(b"weights")
    judge = None
    if with_judge:
        judge = root / "judge" / "main2b_full"
        (judge / "adapter").mkdir(parents=True)
        (judge / "adapter" / "adapter_model.safetensors").write_bytes(b"lora")
        (judge / "adapter" / "adapter_config.json").write_text("{}")
        (judge / "run.json").write_text("{}")
    return models, detector, judge


def test_package_round_trip_and_check(tmp_path):
    models, detector, judge = make_artifacts(tmp_path)
    entries = serving_package_entries(models, detector, judge)
    assert "models/estimator/B5c_context/estimator.pkl" in entries
    assert "models/vlm_judge/main2b_full/adapter/adapter_model.safetensors" in entries
    assert not any(name.endswith(".parquet") for name in entries)
    output = tmp_path / "package.zip"
    manifest = write_model_package(entries, output, {"variant": "B5c_context"})
    assert manifest["files"]["models/detector/yolo26s_bdd/weights/best.pt"]["bytes"] == 7

    unzipped = tmp_path / "repository"
    with zipfile.ZipFile(output) as archive:
        assert MANIFEST_PATH in archive.namelist()
        archive.extractall(unzipped)
    checked, problems = check_model_package(unzipped)
    assert problems == []
    assert checked["variant"] == "B5c_context"

    (unzipped / "models/estimator/B5c_context/estimator.pkl").write_bytes(b"estimatoR")
    (unzipped / "models/policy/locked_policy.json").unlink()
    _, problems = check_model_package(unzipped)
    assert sorted(problems) == [
        "changed models/estimator/B5c_context/estimator.pkl (size or SHA-256 differs)",
        "missing models/policy/locked_policy.json",
    ]


def test_package_without_judge_and_missing_files(tmp_path):
    models, detector, _ = make_artifacts(tmp_path, with_judge=False)
    entries = serving_package_entries(models, detector)
    assert not any("vlm_judge" in name for name in entries)
    (models / "estimator" / "B5c_context" / "metrics.json").unlink()
    with pytest.raises(FileNotFoundError):
        serving_package_entries(models, detector)
    _, problems = check_model_package(tmp_path / "nowhere")
    assert problems and "missing" in problems[0]
