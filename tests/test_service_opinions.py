"""Serving API with an estimator that reads the second-opinion groups (B13: 1280 px run and
mirrored-image run). The opinion detectors are faked with stored opinion predictions, so the
check covers that a served image gets the same opinion columns, estimates and route as the
offline path (`extract-second-opinion-features` + `load_split_features`). CPU only.
"""

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as parquet
import pytest

from alce.detectors.infer import read_parts, to_predictions_table
from alce.estimators.estimator import ImageEstimator
from alce.features.second_opinion import OPINION_KINDS
from alce.routing.policy import locked_routing_policy
from alce.service.inference import InferenceEngine, opinion_kinds_of
from test_pipeline_end_to_end import run, workspace  # noqa: F401  (module fixture)
from test_service import StoredPredictionsDetector

VARIANT = "B13_context_both_opinions"
SPLITS = ("estimator_train", "estimator_val", "calibration", "final_test")


def opinion_predictions(predictions: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Another run of the detector: boxes shifted a little, some dropped, one extra box per image
    (a would-be missed object), so the opinion features are not constant."""
    random_generator = np.random.default_rng(seed)
    kept = predictions[random_generator.random(len(predictions)) > 0.2].copy()
    for column in ("x1", "y1", "x2", "y2"):
        kept[column] = kept[column] + random_generator.normal(0.0, 3.0, len(kept))
    extra = predictions.groupby("image_id", sort=False).head(1).copy()
    extra[["x1", "x2"]] = extra[["x1", "x2"]] + 200.0
    extra["confidence"] = random_generator.uniform(0.1, 0.9, len(extra))
    frame = pd.concat([kept, extra], ignore_index=True)
    frame["pred_id"] = frame.groupby("image_id").cumcount()
    frame["is_prelabel"] = frame["confidence"] >= 0.25
    return frame


@pytest.fixture(scope="module")
def served(workspace):  # noqa: F811
    root = workspace
    monkeypatch = pytest.MonkeyPatch()
    for key, folder in (("DATA", "data"), ("MODELS", "models"), ("EXPERIMENTS", "experiments")):
        monkeypatch.setenv(f"ALCE_PATH_{key}", str(root / folder))
    stored_by_kind = {}
    for seed, (kind, (_, _, suffix)) in enumerate(OPINION_KINDS.items(), start=1):
        frames = []
        for split_index, split_name in enumerate(SPLITS):
            stored = read_parts(root / "data" / "predictions" / split_name)
            frame = opinion_predictions(stored, seed * 100 + split_index)
            directory = root / "data" / f"predictions_{suffix}" / split_name
            directory.mkdir(parents=True)
            parquet.write_table(to_predictions_table(frame), directory / "part-00000.parquet")
            frames.append(read_parts(directory))
        stored_by_kind[kind] = pd.concat(frames, ignore_index=True)
    run(["build-targets"], root, monkeypatch)
    run(["extract-features", "--no-with-dinov3"], root, monkeypatch)
    for kind in OPINION_KINDS:
        run(["extract-second-opinion-features", "--kind", kind], root, monkeypatch)
    run(["train-estimator", "--variants", VARIANT], root, monkeypatch)
    run(["tune-gate", "--variant", VARIANT], root, monkeypatch)
    run(["calibrate"], root, monkeypatch)
    predictions = read_parts(root / "data" / "predictions" / "final_test")
    engine = InferenceEngine.from_artifacts(
        detector=StoredPredictionsDetector(predictions),
        opinion_detectors={
            kind: StoredPredictionsDetector(frame) for kind, frame in stored_by_kind.items()
        },
        legacy=True,
    )
    yield root, engine
    monkeypatch.undo()


def test_engine_runs_every_opinion_the_estimator_reads(served):
    _, engine = served
    assert opinion_kinds_of(engine.estimator) == ["second", "flip"]
    assert list(engine.opinion_detectors) == ["second", "flip"]


def test_missing_opinion_detector_is_refused(served):
    _, engine = served
    with pytest.raises(ValueError, match="opinion features"):
        InferenceEngine(
            engine.detector,
            engine.estimator,
            engine.policy,
            "test",
            "test-detector",
            engine.settings,
            opinion_detectors={"second": engine.opinion_detectors["second"]},
        )


def test_served_b13_answer_matches_the_pipeline(served, monkeypatch):
    root, engine = served
    monkeypatch.setenv("ALCE_PATH_DATA", str(root / "data"))
    locked = json.loads((root / "models" / "policy" / "locked_policy.json").read_text("utf-8"))
    assert locked["variant"] == VARIANT
    estimator = ImageEstimator.load(root / "models" / "estimator" / VARIANT / "estimator.pkl")
    from alce.pipeline import load_split_features

    stored = load_split_features("final_test")
    assert any(column.startswith("flip_opinion__") for column in stored.columns)
    expected = estimator.predict(stored).set_index("image_id")
    routes = locked_routing_policy(locked).decide(expected.reset_index())
    expected_routes = routes.set_index("image_id")["route"]
    manifest = parquet.read_table(root / "data" / "manifests" / "manifest.parquet").to_pandas()
    for row in manifest[manifest["split"] == "final_test"].sort_values("image_id").itertuples():
        answer = engine.predict(row.path, row.image_id)
        reference = expected.loc[row.image_id]
        assert answer["route"] == expected_routes[row.image_id]
        assert answer["p_bad"] == pytest.approx(reference["p_bad"], abs=1e-3)
        assert answer["quality_score"] == pytest.approx(reference["quality"], abs=1e-3)
        assert answer["proxy_correction_seconds"] == pytest.approx(
            reference["cost_correction"], abs=1e-2
        )
        assert {"second_opinion_ms", "flip_opinion_ms"} <= set(answer["timings_ms"])
