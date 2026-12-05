"""P1-T1: YOLO26 inference -> yolo_preds.parquet.

Pure helpers are tested everywhere; the model tests need ultralytics + weights
and are marked slow (skipped in CI).
"""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from alce.data.yolo_infer import (
    build_rows,
    class_uncertainty,
    verify_weights,
    xyxy_to_cxcywh_norm,
)

FIXTURE_IMAGES = Path(__file__).parent / "fixtures" / "bdd" / "images"
COCO_NAMES = {0: "person", 2: "car", 16: "dog", 9: "traffic light"}


def test_xyxy_to_normalized_cxcywh():
    out = xyxy_to_cxcywh_norm(np.array([[0, 0, 640, 360], [1200, 700, 1300, 760]]), 1280, 720)
    np.testing.assert_allclose(out[0], [0.25, 0.25, 0.5, 0.5])
    # clipped to the image before normalising
    np.testing.assert_allclose(
        out[1], [(1200 + 1280) / 2 / 1280, (700 + 720) / 2 / 720, 80 / 1280, 20 / 720]
    )


def test_class_uncertainty_peaked_vs_flat():
    nc = 80
    peaked = np.full(nc, 1e-6)
    peaked[3] = 0.9
    flat = np.full(nc, 0.5)
    margin, ent = class_uncertainty(np.stack([peaked, flat]), np.array([3, 0]))
    assert margin[0] == pytest.approx(0.9 - 1e-6)
    assert margin[1] == pytest.approx(0.0)
    assert ent[0] < 0.01
    assert ent[1] == pytest.approx(math.log(nc))


def test_empty_head_gives_no_rows():
    margin, ent = class_uncertainty(np.zeros((0, 80)), np.zeros(0, dtype=int))
    assert margin.shape == ent.shape == (0,)
    rows = build_rows(
        "img",
        "o2o",
        np.zeros((0, 4)),
        np.zeros(0),
        np.zeros(0, dtype=int),
        np.zeros((0, 80)),
        1280,
        720,
        COCO_NAMES,
        0.25,
        0,
    )
    assert all(v == [] for v in rows.values())


def test_build_rows_prelabel_rule():
    xyxy = np.array([[0, 0, 100, 100], [0, 0, 50, 50], [10, 10, 20, 20], [5, 5, 60, 60]], float)
    conf = np.array([0.9, 0.3, 0.9, 0.1])
    cls = np.array([2, 0, 16, 9])
    probs = np.full((4, 80), 0.01)
    rows = build_rows("img", "o2o", xyxy, conf, cls, probs, 1280, 720, COCO_NAMES, 0.25, 0)
    assert rows["bdd_cls"] == ["car", "pedestrian", None, "traffic light"]
    # o2o, conf >= tau_pre and mappable
    assert rows["is_prelabel"] == [True, True, False, False]
    assert rows["box_id"] == [0, 1, 2, 3]

    m = build_rows("img", "o2m", xyxy, conf, cls, probs, 1280, 720, COCO_NAMES, 0.25, 4)
    assert m["is_prelabel"] == [False] * 4  # o2m never pre-label
    assert m["box_id"] == [4, 5, 6, 7]


def test_summarize_counts_images_without_boxes():
    import pyarrow as pa

    from alce.data.schemas import YOLO_PREDS
    from alce.data.yolo_infer import image_ids_digest, summarize

    rows = build_rows(
        "a",
        "o2o",
        np.array([[0, 0, 100, 100]], float),
        np.array([0.9]),
        np.array([2]),
        np.full((1, 80), 0.01),
        1280,
        720,
        COCO_NAMES,
        0.25,
        0,
    )
    table = pa.Table.from_pydict(rows, schema=YOLO_PREDS)
    text = summarize(table, 0.25, ["a", "b", "c"])
    assert "images: 3  without any stored box: 2" in text
    assert "images with 0: 2" in text
    assert image_ids_digest(["b", "a"]) == image_ids_digest(["a", "b"])


def test_verify_weights(tmp_path):
    w = tmp_path / "w.pt"
    w.write_bytes(b"abc")
    sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    verify_weights(w, sha)
    with pytest.raises(ValueError, match="sha256"):
        verify_weights(w, "0" * 64)


# --- model tests ---------------------------------------------------------------------------------

needs_model = pytest.mark.skipif(
    importlib.util.find_spec("ultralytics") is None, reason="ultralytics not installed"
)


@pytest.fixture(scope="module")
def runner():
    from alce.config import load_config, resolve_path
    from alce.data.yolo_infer import YoloRunner

    cfg = load_config("data")
    weights = resolve_path("weights") / cfg["detector"]["model"]
    if not weights.is_file():
        pytest.skip(f"weights not found at {weights}")
    return YoloRunner.from_config(device="cpu")


@pytest.mark.slow
@needs_model
def test_inference_is_reproducible_and_valid(runner):
    from alce.data.schemas import YOLO_PREDS, validate
    from alce.data.yolo_infer import run_inference

    paths = sorted(FIXTURE_IMAGES.glob("*.jpg"))[:3]
    a = run_inference(paths, runner, batch_size=2)
    b = run_inference(paths, runner, batch_size=2)
    validate(a, YOLO_PREDS)
    assert a.equals(b)
    assert set(a.column("head").to_pylist()) == {"o2o", "o2m"}


@pytest.mark.slow
@needs_model
def test_probs_come_from_the_box_anchor(runner):
    import cv2

    ims = [cv2.imread(str(p)) for p in sorted(FIXTURE_IMAGES.glob("*.jpg"))[:2]]
    for out in runner(ims, return_feats=True):
        for head in out.heads.values():
            rows = np.arange(len(head.conf))
            np.testing.assert_allclose(head.probs[rows, head.cls], head.conf, rtol=1e-5)
        assert {k: v.shape for k, v in out.feats.items()} == {
            "P3": (128, 48, 80),
            "P4": (256, 24, 40),
            "P5": (512, 12, 20),
        }


@pytest.mark.slow
@needs_model
def test_prelabel_matches_predict_nms_false(runner):
    from ultralytics import YOLO

    from alce.data.yolo_infer import run_inference

    paths = sorted(FIXTURE_IMAGES.glob("*.jpg"))[:3]
    table = run_inference(paths, runner, batch_size=1).to_pandas()
    ref = YOLO(str(runner.weights))
    for p in paths:
        r = ref.predict(
            str(p), imgsz=640, conf=runner.tau_pre, nms=False, verbose=False, device="cpu"
        )
        names = r[0].names
        ref_classes = sorted(names[int(c)] for c in r[0].boxes.cls)
        sel = (
            (table["image_id"] == p.stem)
            & (table["head"] == "o2o")  # not table.head: that is DataFrame.head()
            & (table["conf"] >= runner.tau_pre)
        )
        ours = table[sel]
        assert sorted(names[c] for c in ours.coco_cls) == ref_classes
