"""Serving API (PROJECT_PLAN §9.3): a served image gets the same answer as the pipeline.

The detector is faked with the stored pre-labels of each image, so the check covers feature
building, the locked estimator and the locked policy without YOLO or DINOv3 (CPU, CI).
"""

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as parquet
import pytest
from fastapi.testclient import TestClient

from alce.detectors.infer import read_parts
from alce.estimators.estimator import ImageEstimator
from alce.routing.policy import locked_routing_policy
from alce.service.api import create_app, safe_image_id
from alce.service.inference import InferenceEngine, yolo_device_of
from alce.service.web import difficulty_fields
from test_pipeline_end_to_end import run, workspace  # noqa: F401  (module fixture)


class StoredPredictionsDetector:
    """Returns the stored prediction rows of the requested image id."""

    detector_version = "test-detector"

    def __init__(self, predictions: pd.DataFrame):
        self.by_image = dict(tuple(predictions.groupby("image_id", sort=False)))
        self.empty = predictions.iloc[0:0]

    def __call__(self, image_paths, image_ids):
        return [self.by_image.get(image_id, self.empty).copy() for image_id in image_ids]


@pytest.fixture(scope="module")
def served(workspace, tmp_path_factory):  # noqa: F811
    root = workspace
    monkeypatch = pytest.MonkeyPatch()
    for key, folder in (("DATA", "data"), ("MODELS", "models"), ("EXPERIMENTS", "experiments")):
        monkeypatch.setenv(f"ALCE_PATH_{key}", str(root / folder))
    run(["build-targets"], root, monkeypatch)
    run(["extract-features", "--no-with-dinov3"], root, monkeypatch)
    run(["train-estimator", "--variants", "B5_operation"], root, monkeypatch)
    run(["tune-gate", "--variant", "B5_operation"], root, monkeypatch)
    run(["calibrate"], root, monkeypatch)
    run(["evaluate", "--resamples", "10"], root, monkeypatch)
    predictions = read_parts(root / "data" / "predictions" / "final_test")
    engine = InferenceEngine.from_artifacts(detector=StoredPredictionsDetector(predictions))
    yield root, engine
    monkeypatch.undo()


def final_test_images(root):
    manifest = parquet.read_table(root / "data" / "manifests" / "manifest.parquet").to_pandas()
    return manifest[manifest["split"] == "final_test"].sort_values("image_id")


def test_served_answer_matches_the_pipeline(served, monkeypatch):
    root, engine = served
    monkeypatch.setenv("ALCE_PATH_DATA", str(root / "data"))
    locked = json.loads((root / "models" / "policy" / "locked_policy.json").read_text("utf-8"))
    estimator = ImageEstimator.load(
        root / "models" / "estimator" / locked["variant"] / "estimator.pkl"
    )
    from alce.pipeline import load_split_features

    stored = load_split_features("final_test")
    expected = estimator.predict(stored).set_index("image_id")
    routes = locked_routing_policy(locked).decide(expected.reset_index())
    expected_routes = routes.set_index("image_id")["route"]
    for row in final_test_images(root).itertuples():
        answer = engine.predict(row.path, row.image_id)
        reference = expected.loc[row.image_id]
        assert answer["route"] == expected_routes[row.image_id]
        assert answer["quality_score"] == pytest.approx(reference["quality"], abs=1e-3)
        assert answer["p_bad"] == pytest.approx(reference["p_bad"], abs=1e-3)
        assert answer["proxy_correction_seconds"] == pytest.approx(
            reference["cost_correction"], abs=1e-2
        )
        assert answer["proxy_manual_seconds"] == pytest.approx(reference["cost_manual"], abs=1e-2)
        assert answer["n_predictions"] == int(reference["n_pred"])
        assert answer["jev_called"] is False and answer["proxy_accept_seconds"] == 0.0
        assert len(answer["prelabels"]) == answer["n_predictions"]


def test_cost_profile_changes_costs_but_not_counts(served):
    root, engine = served
    row = next(final_test_images(root).itertuples())
    base = engine.predict(row.path, row.image_id)
    careful = engine.predict(row.path, row.image_id, "careful")
    assert careful["cost_profile"] == "careful"
    assert careful["expected_errors"] == base["expected_errors"]
    assert careful["proxy_manual_seconds"] > base["proxy_manual_seconds"]
    assert careful["proxy_delta_interval_90"] == [None, None]  # quantiles belong to base_v1


def test_api_predict_health_and_metrics(served):
    root, engine = served
    row = next(final_test_images(root).itertuples())
    application = create_app(lambda: engine, experiments_directory=root / "experiments")
    with TestClient(application) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok" and health["uses_dinov3"] is False

        with open(row.path, "rb") as file:
            response = client.post(
                "/predict",
                files={"image": ("photo.jpg", file, "image/jpeg")},
                data={"image_id": row.image_id},
            )
        assert response.status_code == 200, response.text
        body = response.json()
        direct = engine.predict(row.path, row.image_id)
        for key in ("route", "quality_score", "p_bad", "expected_errors", "prelabels"):
            assert body[key] == direct[key]
        assert body["disclaimer"].startswith("Simulated")

        not_image = client.post("/predict", files={"image": ("a.jpg", b"hello", "image/jpeg")})
        assert not_image.status_code == 400
        with open(row.path, "rb") as file:
            unknown_profile = client.post(
                "/predict",
                files={"image": ("a.jpg", file, "image/jpeg")},
                data={"cost_profile": "no_such_profile"},
            )
        assert unknown_profile.status_code == 400

        metrics = client.get("/metrics").json()
        methods = {record["method"] for record in metrics["policy_results"]}
        assert {"B0_always_manual", "B11_oracle"} <= methods
        assert "compute" in metrics and metrics["locked_variant"] == "B5_operation"
        assert client.get("/metrics", params={"split": "calibration"}).status_code == 404


def test_web_difficulty_accounts_for_missing_and_extra_boxes():
    assert difficulty_fields(10, 25, 2) == {
        "estimated_object_count": 33,
        "difficulty": 1,
        "level": "HARD",
    }
    result = difficulty_fields([10, 25, 4, 10], [25, 0, 0, None], [2, 8, 9, 2])
    np.testing.assert_allclose(result["estimated_object_count"], [33, 17, 0, np.nan])
    np.testing.assert_allclose(result["difficulty"], [1, 17 / 30, 0, np.nan])
    assert result["level"].tolist() == ["HARD", "MEDIUM", "EASY", None]


def test_helpers():
    assert safe_image_id("../../etc/passwd.jpg", "x") == "passwd"
    assert safe_image_id("street photo (1).png", "x") == "street_photo__1_"
    assert safe_image_id("", "x") == "x"
    assert safe_image_id(None, "fallback") == "fallback"
    assert yolo_device_of("cpu") == "cpu"
    assert yolo_device_of("cuda") == "0" and yolo_device_of("cuda:1") == "1"


def test_engine_requires_a_dinov3_runner_for_dinov3_estimators(served):
    _, engine = served
    estimator = engine.estimator
    dinov3_estimator = ImageEstimator(
        estimator.kind,
        (*estimator.feature_groups, "dinov3_global"),
        estimator.settings,
        estimator.training_profile,
    )
    with pytest.raises(ValueError, match="DINOv3"):
        InferenceEngine(
            engine.detector,
            dinov3_estimator,
            engine.policy,
            "m",
            "d",
            engine.settings,
        )
