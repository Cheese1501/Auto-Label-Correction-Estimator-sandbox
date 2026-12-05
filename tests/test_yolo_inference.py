"""P1-T1: YOLO26 inference -> yolo_preds.parquet.

Pure helpers are tested everywhere; the model tests need ultralytics + weights
and are marked slow (skipped in CI).
"""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from alce.data.schemas import YOLO_PREDICTIONS_SCHEMA, validate_table
from alce.data.yolo_inference import (
    build_prediction_rows,
    compute_class_uncertainty,
    compute_image_ids_checksum,
    corner_pixels_to_normalized_center,
    summarize_predictions,
    verify_weight_checksum,
)

FIXTURE_IMAGES = Path(__file__).parent / "fixtures" / "bdd" / "images"
COCO_CLASS_NAMES = {0: "person", 2: "car", 16: "dog", 9: "traffic light"}


def test_corner_pixels_to_normalized_center():
    normalized = corner_pixels_to_normalized_center(
        np.array([[0, 0, 640, 360], [1200, 700, 1300, 760]]), 1280, 720
    )
    np.testing.assert_allclose(normalized[0], [0.25, 0.25, 0.5, 0.5])
    # clipped to the image before normalising
    np.testing.assert_allclose(
        normalized[1], [(1200 + 1280) / 2 / 1280, (700 + 720) / 2 / 720, 80 / 1280, 20 / 720]
    )


def test_class_uncertainty_peaked_versus_flat():
    class_count = 80
    peaked = np.full(class_count, 1e-6)
    peaked[3] = 0.9
    flat = np.full(class_count, 0.5)
    margin, entropy = compute_class_uncertainty(np.stack([peaked, flat]), np.array([3, 0]))
    assert margin[0] == pytest.approx(0.9 - 1e-6)
    assert margin[1] == pytest.approx(0.0)
    assert entropy[0] < 0.01
    assert entropy[1] == pytest.approx(math.log(class_count))


def test_empty_head_gives_no_rows():
    margin, entropy = compute_class_uncertainty(np.zeros((0, 80)), np.zeros(0, dtype=int))
    assert margin.shape == entropy.shape == (0,)
    rows = build_prediction_rows(
        "image",
        "o2o",
        np.zeros((0, 4)),
        np.zeros(0),
        np.zeros(0, dtype=int),
        np.zeros((0, 80)),
        1280,
        720,
        COCO_CLASS_NAMES,
        0.25,
        0,
    )
    assert all(values == [] for values in rows.values())


def test_prelabel_rule():
    boxes = np.array([[0, 0, 100, 100], [0, 0, 50, 50], [10, 10, 20, 20], [5, 5, 60, 60]], float)
    confidences = np.array([0.9, 0.3, 0.9, 0.1])
    coco_classes = np.array([2, 0, 16, 9])
    probabilities = np.full((4, 80), 0.01)
    arguments = (boxes, confidences, coco_classes, probabilities, 1280, 720, COCO_CLASS_NAMES, 0.25)
    o2o_rows = build_prediction_rows("image", "o2o", *arguments, 0)
    assert o2o_rows["bdd_cls"] == ["car", "pedestrian", None, "traffic light"]
    # o2o, conf >= tau_pre and mappable
    assert o2o_rows["is_prelabel"] == [True, True, False, False]
    assert o2o_rows["box_id"] == [0, 1, 2, 3]

    o2m_rows = build_prediction_rows("image", "o2m", *arguments, 4)
    assert o2m_rows["is_prelabel"] == [False] * 4  # o2m is never pre-label
    assert o2m_rows["box_id"] == [4, 5, 6, 7]


def test_summary_counts_images_without_boxes():
    rows = build_prediction_rows(
        "a",
        "o2o",
        np.array([[0, 0, 100, 100]], float),
        np.array([0.9]),
        np.array([2]),
        np.full((1, 80), 0.01),
        1280,
        720,
        COCO_CLASS_NAMES,
        0.25,
        0,
    )
    table = pa.Table.from_pydict(rows, schema=YOLO_PREDICTIONS_SCHEMA)
    text = summarize_predictions(table, 0.25, ["a", "b", "c"])
    assert "images: 3  without any stored box: 2" in text
    assert "images with 0: 2" in text
    assert compute_image_ids_checksum(["b", "a"]) == compute_image_ids_checksum(["a", "b"])


def test_verify_weight_checksum(tmp_path):
    weights_path = tmp_path / "weights.pt"
    weights_path.write_bytes(b"abc")
    sha256_of_abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    verify_weight_checksum(weights_path, sha256_of_abc)
    with pytest.raises(ValueError, match="sha256"):
        verify_weight_checksum(weights_path, "0" * 64)


# --- model tests ---------------------------------------------------------------------------------

needs_ultralytics = pytest.mark.skipif(
    importlib.util.find_spec("ultralytics") is None, reason="ultralytics not installed"
)


@pytest.fixture(scope="module")
def runner():
    from alce.configuration import load_configuration, resolve_path
    from alce.data.yolo_inference import YoloRunner

    detector = load_configuration("data")["detector"]
    weights_path = resolve_path("weights") / detector["model_file"]
    if not weights_path.is_file():
        pytest.skip(f"weights not found at {weights_path}")
    return YoloRunner.from_configuration(device="cpu")


@pytest.mark.slow
@needs_ultralytics
def test_inference_is_reproducible_and_valid(runner):
    from alce.data.yolo_inference import run_yolo_on_images

    paths = sorted(FIXTURE_IMAGES.glob("*.jpg"))[:3]
    first_run = run_yolo_on_images(paths, runner, batch_size=2)
    second_run = run_yolo_on_images(paths, runner, batch_size=2)
    validate_table(first_run, YOLO_PREDICTIONS_SCHEMA)
    assert first_run.equals(second_run)
    assert set(first_run.column("head").to_pylist()) == {"o2o", "o2m"}


@pytest.mark.slow
@needs_ultralytics
def test_class_probabilities_come_from_the_box_anchor(runner):
    import cv2

    images = [cv2.imread(str(path)) for path in sorted(FIXTURE_IMAGES.glob("*.jpg"))[:2]]
    for image_predictions in runner(images, return_neck_features=True):
        for head in image_predictions.heads.values():
            rows = np.arange(len(head.confidences))
            np.testing.assert_allclose(
                head.class_probabilities[rows, head.coco_class_indices],
                head.confidences,
                rtol=1e-5,
            )
        feature_shapes = {
            name: feature.shape for name, feature in image_predictions.neck_features.items()
        }
        assert feature_shapes == {
            "P3": (128, 48, 80),
            "P4": (256, 24, 40),
            "P5": (512, 12, 20),
        }


@pytest.mark.slow
@needs_ultralytics
def test_prelabel_matches_predict_without_nms(runner):
    from ultralytics import YOLO

    from alce.data.yolo_inference import run_yolo_on_images

    paths = sorted(FIXTURE_IMAGES.glob("*.jpg"))[:3]
    predictions = run_yolo_on_images(paths, runner, batch_size=1).to_pandas()
    reference_model = YOLO(str(runner.weights_path))
    for path in paths:
        reference = reference_model.predict(
            str(path), imgsz=640, conf=runner.tau_pre, nms=False, verbose=False, device="cpu"
        )
        class_names = reference[0].names
        reference_classes = sorted(
            class_names[int(class_index)] for class_index in reference[0].boxes.cls
        )
        selected = (
            (predictions["image_id"] == path.stem)
            & (predictions["head"] == "o2o")  # not predictions.head: that is DataFrame.head()
            & (predictions["conf"] >= runner.tau_pre)
        )
        our_classes = sorted(
            class_names[class_index] for class_index in predictions[selected]["coco_cls"]
        )
        assert our_classes == reference_classes
