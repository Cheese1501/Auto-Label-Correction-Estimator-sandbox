"""Serving API (PROJECT_PLAN §9.3): a served image gets the same answer as the pipeline.

The detector is faked with the stored pre-labels of each image, so the check covers feature
building, the locked estimator and the locked policy without YOLO or DINOv3 (CPU, CI).
"""

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as parquet
import pytest
from fastapi.testclient import TestClient

from alce.annotation.uploaded_batch import read_batch, save_batch
from alce.detectors.infer import read_parts
from alce.estimators.estimator import ImageEstimator
from alce.routing.policy import locked_routing_policy
from alce.service.api import StripApiPrefix, create_app, safe_image_id
from alce.service.inference import InferenceEngine, yolo_device_of
from alce.service.web import difficulty_fields, effort_level_fields, prediction_difficulty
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
    engine = InferenceEngine.from_artifacts(
        detector=StoredPredictionsDetector(predictions), legacy=True
    )
    yield root, engine
    monkeypatch.undo()


def final_test_images(root):
    manifest = parquet.read_table(root / "data" / "manifests" / "manifest.parquet").to_pandas()
    return manifest[manifest["split"] == "final_test"].sort_values("image_id")


def test_binary_api_upload_filter_and_jev_fallback(served, tmp_path, monkeypatch):
    from alce.routing.binary import BinaryRoutingPolicy

    root, legacy = served
    row = next(final_test_images(root).itertuples())
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")

    def unavailable(*args):
        return 429, {}, b"{}"

    monkeypatch.setattr("alce.judges.jev_adapter.urllib_transport", unavailable)
    engine = InferenceEngine(
        legacy.detector,
        legacy.estimator,
        BinaryRoutingPolicy(),
        "test@v3",
        legacy.detector_version,
        legacy.settings,
        density_scale=15.0,
    )
    app = create_app(lambda: engine, web_directory=tmp_path, jev_enabled=True, binary=True)
    with TestClient(app) as client:
        assert client.get("/health").json()["experiment_version"] == "v3"
        with open(row.path, "rb") as file:
            response = client.post(
                "/web/predict", files={"image": ("road.jpg", file, "image/jpeg")}
            )
        assert response.status_code == 200, response.text
        answer = response.json()
        image = answer["web_id"]
        assert answer["route"] in ("AI_ASSISTED", "MANUAL")
        assert answer["cost_difference_seconds"] == pytest.approx(
            answer["manual_cost_seconds"] - answer["assisted_cost_seconds"], abs=2e-4
        )
        assert 0 <= answer["difficulty"] < 1
        assert answer["jev_called"] is False and answer["fusion_enabled"] is False
        assert "proxy_accept_seconds" not in answer
        assert client.get("/web/images", params={"route": answer["route"]}).json()["total"] == 1
        assert client.get("/web/images", params={"route": "ACCEPT"}).status_code == 422
        review = f"/web/jev/{image}"
        assert client.post(review, json={"confirmed": True}).status_code == 429
        assert client.post(f"{review}/route", json={"review_id": None}).status_code == 409
        assert client.get(f"/web/images/{image}").json()["estimate"]["route"] == answer["route"]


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


def test_live_inference_is_independent_of_ground_truth_file(served, tmp_path, monkeypatch):
    from alce.routing.binary import BinaryRoutingPolicy

    root, legacy = served
    row = next(final_test_images(root).itertuples())
    targets = tmp_path / "targets"
    targets.mkdir()
    ground_truth = targets / "ground_truth.parquet"
    ground_truth.write_bytes((root / "data" / "targets" / "ground_truth.parquet").read_bytes())
    monkeypatch.setenv("ALCE_PATH_DATA", str(tmp_path))
    engine = InferenceEngine(
        legacy.detector,
        legacy.estimator,
        BinaryRoutingPolicy(),
        "test@v3",
        legacy.detector_version,
        legacy.settings,
        density_scale=15.0,
    )
    with_gt = engine.predict(row.path, row.image_id)
    ground_truth.unlink()
    original = pd.read_parquet

    def reject_truth(path, *args, **kwargs):
        assert "target" not in str(path) and "ground_truth" not in str(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", reject_truth)
    no_gt = engine.predict(row.path, row.image_id)
    assert {k: v for k, v in with_gt.items() if k != "timings_ms"} == {
        k: v for k, v in no_gt.items() if k != "timings_ms"
    }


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


def test_manual_jev_review_applies_route_only_when_selected(served, tmp_path, monkeypatch):
    root, engine = served
    row = next(final_test_images(root).itertuples())
    requests = []
    desired = None

    def fake_jev(_url, headers, body, _timeout):
        assert headers["Authorization"] == "Bearer test-key"
        payload = json.loads(body)
        assert payload["assets"]["prelabel_overlay"]["type"] == "image"
        assert set(payload["state"]) <= {
            "boxes",
            "image_size_pixels",
            "statistical_estimate",
            "prelabel_overlay",
        }
        requests.append(payload)
        if len(requests) == 1:
            return 429, {}, b"{}"
        answer = {
            "model": "test-jev",
            "answers": {
                "missing": {"noul": 0.8},
                "route": {
                    "probabilities": {
                        route: 0.8 if route.upper() == desired else 0.1
                        for route in ("accept", "correction", "manual")
                    }
                },
            },
        }
        return 200, {}, json.dumps(answer).encode()

    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    monkeypatch.setattr("alce.judges.jev_adapter.urllib_transport", fake_jev)
    app = create_app(lambda: engine, web_directory=tmp_path, jev_enabled=True)
    with TestClient(app) as client:
        assert client.get("/health").json()["jev"] == "Configured"
        with open(row.path, "rb") as file:
            upload = client.post("/web/predict", files={"image": ("road.jpg", file, "image/jpeg")})
        assert upload.status_code == 200, upload.text
        image_id = upload.json()["web_id"]
        original = upload.json()["route"]
        desired = "MANUAL" if original != "MANUAL" else "ACCEPT"
        detail = f"/web/images/{image_id}"
        review = f"/web/jev/{image_id}"
        assert client.post(review, json={"confirmed": False}).status_code == 422
        assert client.post(review, json={"confirmed": True}).status_code == 429
        first = client.post(review, json={"confirmed": True})
        assert first.status_code == 200, first.text
        assert first.json()["scores"]["p_missing"] == 0.8
        assert first.json()["scores"]["p_delete"] is None
        assert first.json()["fromCache"] is False
        assert first.json()["proposedRoute"] == desired
        assert client.post(review, json={"confirmed": True}).json()["fromCache"] is True
        assert client.get(detail).json()["estimate"]["route"] == original
        assert client.post(f"{review}/route", json={"review_id": "0" * 64}).status_code == 409
        selected = client.post(f"{review}/route", json={"review_id": first.json()["reviewId"]})
        assert selected.json() == {"route": desired, "routingSource": "jev"}
        applied_image = client.get(detail).json()
        assert applied_image["baseRoute"] == original
        assert applied_image["estimate"]["route"] == desired
        assert client.get("/web/images", params={"route": desired}).json()["total"] == 1
        assert client.get("/web/images", params={"route": original}).json()["total"] == 0
        assert client.post(f"{review}/route", json={"review_id": None}).json()["route"] == original
        assert client.get(detail).json()["routingSource"] == "base"
        assert (
            client.post(f"{review}/route", json={"review_id": first.json()["reviewId"]}).status_code
            == 200
        )

        def fake_cvat(directory):
            batch = read_batch(directory)
            assert batch["images"][0]["answer"]["route"] == desired
            batch["cvat"] = {
                "url": "http://cvat.test",
                "images": [{"image_id": image_id, "task_id": 10, "job_id": 11}],
            }
            save_batch(directory, batch)

        monkeypatch.setattr("alce.service.web.cvat_availability", lambda _enabled: "Configured")
        monkeypatch.setattr("alce.service.web.send_batch_to_cvat", fake_cvat)
        assert client.post("/web/cvat/send", json={"ids": [image_id]}).status_code == 200
        assert client.post(f"{review}/route", json={"review_id": None}).status_code == 409
        assert len(requests) == 2
    assert (tmp_path / "jev" / "web_judgments.jsonl").is_file()
    assert not (tmp_path / "jev" / "jev_cache.jsonl").exists()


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


def test_web_effort_level_fields_and_density_fallback():
    # (a) effort 0.0 with p_critical_miss 0.0 is EASY regardless of object count
    for predicted_count in (0, 5, 30, 60):
        assert effort_level_fields(0.0, 0.0, predicted_count, 0, 0) == {
            "estimated_object_count": float(predicted_count),
            "difficulty": 0.0,
            "level": "EASY",
            "level_source": "effort",
        }

    # (b) effort 1.0 is HARD even on a sparse scene
    assert effort_level_fields(1.0, 0.0, 1, 0, 0) == {
        "estimated_object_count": 1.0,
        "difficulty": 1.0,
        "level": "HARD",
        "level_source": "effort",
    }

    # (c) effort 0.1 with p_critical_miss 0.5 is lifted to MEDIUM by the safety threshold
    assert effort_level_fields(0.1, 0.5, 5, 0, 0) == {
        "estimated_object_count": 5.0,
        "difficulty": 0.1,
        "level": "MEDIUM",
        "level_source": "effort",
    }

    # (d) NaN effort falls back to density with level_source "density"
    assert effort_level_fields(np.nan, 0.0, 10, 25, 2) == {
        "estimated_object_count": 33.0,
        "difficulty": 1.0,
        "level": "HARD",
        "level_source": "density",
    }

    # (e) array input mixes predicted effort and density fallback rows
    mixed = effort_level_fields(
        [0.0, 1.0, 0.1, np.nan],
        [0.0, 0.0, 0.5, 0.0],
        [30, 1, 5, 10],
        [0, 0, 0, 25],
        [0, 0, 0, 2],
    )
    np.testing.assert_allclose(mixed["estimated_object_count"], [30.0, 1.0, 5.0, 33.0])
    np.testing.assert_allclose(mixed["difficulty"], [0.0, 1.0, 0.1, 1.0])
    assert mixed["level"].tolist() == ["EASY", "HARD", "MEDIUM", "HARD"]
    assert mixed["level_source"].tolist() == ["effort", "effort", "effort", "density"]

    # prediction_difficulty uses effort_index when present and falls back to density when None
    base_answer = {
        "n_predictions": 30,
        "expected_errors": {"add": 0.0, "delete": 0.0},
        "p_critical_miss": 0.0,
    }
    assert prediction_difficulty({**base_answer, "effort_index": 0.0}) == {
        "estimated_object_count": 30.0,
        "difficulty": 0.0,
        "level": "EASY",
        "level_source": "effort",
    }
    assert prediction_difficulty({**base_answer, "effort_index": None}) == {
        "estimated_object_count": 30.0,
        "difficulty": 1.0,
        "level": "HARD",
        "level_source": "density",
    }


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


def test_demo_policy_summary_reports_accept_off_when_no_check_kept_it():
    from alce.service.web import demo_policy_summary

    locked = {
        "variant": "B5c_context",
        "locked_at": "2026-12-13T07:47:06+00:00",
        "policy": {
            "accept_enabled": True,
            "critical_miss_probability_maximum": 0.1,
            "bad_probability_maximum": 0.01,
            "effort_accept_maximum": 0.26,
            "effort_manual_minimum": 0.7,
            "ood_threshold": 2.3,
        },
        "accept_checks": {"base": {"accept_kept": False}, "fused": {"accept_kept": False}},
        "effort_level_cuts": {"low_maximum": 0.26, "medium_maximum": 0.41},
    }
    summary = demo_policy_summary(locked)
    assert summary["accept_enabled"] is False
    assert summary["critical_miss_probability_maximum"] == 0.1
    assert summary["effort_level_cuts"]["medium_maximum"] == 0.41
    assert "ood_threshold" not in summary
    locked["accept_checks"]["base"]["accept_kept"] = True
    assert demo_policy_summary(locked)["accept_enabled"] is True


def test_web_demo_policy_and_samples(served, tmp_path, monkeypatch):
    import shutil

    from alce.configuration import load_configuration

    _, engine = served
    first_sample = load_configuration("demo_samples")["samples"][0]["image_id"]
    images = tmp_path / "images"
    images.mkdir()
    row = final_test_images(served[0]).iloc[0]
    shutil.copyfile(row.path, images / f"{first_sample}.jpg")
    monkeypatch.setenv("ALCE_PATH_BDD_IMAGES_TRAIN", str(images))
    monkeypatch.setenv("ALCE_PATH_BDD_IMAGES_VAL", str(tmp_path / "missing"))
    app = create_app(lambda: engine, web_directory=tmp_path)
    with TestClient(app) as client:
        policy = client.get("/web/demo/policy")
        assert policy.status_code == 200, policy.text
        assert policy.json()["critical_miss_probability_maximum"] == pytest.approx(0.1)
        samples = client.get("/web/demo/samples").json()["samples"]
        assert [sample["image_id"] for sample in samples] == [first_sample]
        image = client.get(samples[0]["url"])
        assert image.status_code == 200
        assert image.headers["content-type"] == "image/jpeg"
        assert client.get("/web/demo/samples/unknown-id/image").status_code == 404


def test_public_demo_serves_frontend_and_stores_nothing(served, tmp_path):
    root, engine = served
    row = next(final_test_images(root).itertuples())
    frontend = tmp_path / "dist"
    (frontend / "assets").mkdir(parents=True)
    (frontend / "index.html").write_text("<html>ALCE</html>")
    (frontend / "assets" / "app.js").write_text("console.log(1)")
    with pytest.raises(ValueError):
        create_app(lambda: engine, public_demo=True, cvat_enabled=True)
    application = create_app(lambda: engine, public_demo=True, frontend_directory=frontend)
    before = sorted(path.name for path in (root / "data").iterdir())
    with TestClient(StripApiPrefix(application)) as client:
        health = client.get("/api/health").json()
        assert health["public_demo"] is True and health["cvat"] == "LocalPackage"
        assert client.get("/api/web/demo/samples").json() == {"samples": []}
        assert client.get("/api/web/demo/policy").json()["variant"] == "B5_operation"
        assert client.get("/docs").text == "<html>ALCE</html>"  # no API docs in public mode
        assert client.get("/results").text == "<html>ALCE</html>"
        assert client.get("/assets/app.js").text == "console.log(1)"
        assert client.get("/../pyproject.toml").text == "<html>ALCE</html>"
        # no dataset browsing: unknown API paths fall through to the page, never to JSON
        assert client.get("/api/web/images").text == "<html>ALCE</html>"

        name = f"{row.image_id}.jpg"  # the stored-predictions detector keys on the file stem
        with open(row.path, "rb") as file:
            content = file.read()
        predicted = client.post("/api/web/predict", files={"image": (name, content, "image/jpeg")})
        assert predicted.status_code == 200, predicted.text
        body = predicted.json()
        direct = engine.predict(row.path, row.image_id)
        assert body["web_id"] is None and body["route"] == direct["route"]
        assert body["prelabels"] == direct["prelabels"] and "level" in body

        package = client.post(
            "/api/web/cvat/package", files={"image": (name, content, "image/jpeg")}
        )
        assert package.status_code == 200, package.text
        assert package.headers["content-type"] == "application/zip"
        assert f'filename="alce-cvat-{row.image_id}.zip"' in package.headers["content-disposition"]
        with zipfile.ZipFile(io.BytesIO(package.content)) as archive:
            assert archive.read(name) == content
            assert "cvat_import.py" in archive.namelist()
        bad = client.post("/api/web/cvat/package", files={"image": ("a.jpg", b"no", "image/jpeg")})
        assert bad.status_code == 400
    assert sorted(path.name for path in (root / "data").iterdir()) == before
