"""Handcrafted features, DINOv3 global features and dense pooling (no model weights needed)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alce.data.bdd_labels import load_bdd_labels
from alce.data.prepare import build_manifest_and_ground_truth
from alce.features.dense_pooling import DENSE_STATISTIC_NAMES, box_to_cells, dense_features
from alce.features.dinov3 import global_features, preprocess_for_dinov3
from alce.features.extract import columns_of_groups, extract_features, read_features
from alce.features.handcrafted import (
    BOX_GEOMETRY_NAMES,
    YOLO_CONFIDENCE_NAMES,
    build_handcrafted_features,
    compute_box_features,
)

FIXTURE_DIRECTORY = Path(__file__).parent / "fixtures" / "bdd"


def boxes_frame(rows):
    return pd.DataFrame(rows, columns=["x1", "y1", "x2", "y2", "class_id", "confidence"])


def test_empty_prelabel_gives_nan_confidence_and_flag():
    confidence, geometry = compute_box_features(boxes_frame([]), 1280, 720, 0.25)
    named = dict(zip(YOLO_CONFIDENCE_NAMES, confidence, strict=True))
    assert named["prelabel_empty"] == 1.0
    assert np.isnan(named["confidence_mean"])  # never faked as 1
    assert dict(zip(BOX_GEOMETRY_NAMES, geometry, strict=True))["prelabel_count"] == 0


def test_box_features_count_threshold_and_overlap():
    frame = boxes_frame(
        [
            [0, 0, 100, 100, 2, 0.9],
            [5, 5, 100, 100, 2, 0.8],  # duplicate-like overlap, same class
            [500, 300, 510, 310, 9, 0.3],  # tiny sign
            [800, 400, 900, 500, 0, 0.2],  # near threshold, uncovered
            [0, 0, 100, 100, 2, 0.05],  # below, covered
        ]
    )
    confidence, geometry = compute_box_features(frame, 1280, 720, 0.25)
    named_confidence = dict(zip(YOLO_CONFIDENCE_NAMES, confidence, strict=True))
    named_geometry = dict(zip(BOX_GEOMETRY_NAMES, geometry, strict=True))
    assert named_confidence["near_threshold_count"] == 1
    assert named_confidence["near_threshold_uncovered_count"] == 1
    assert named_confidence["below_threshold_count"] == 2
    assert named_geometry["prelabel_count"] == 3
    assert named_geometry["class_count_car"] == 2
    assert named_geometry["same_class_overlapping_pair_count"] == 1
    assert named_geometry["tiny_count"] == 1
    assert named_geometry["edge_touch_count"] == 1  # only the box at x = 0


def test_handcrafted_table_on_fixtures():
    images = load_bdd_labels(FIXTURE_DIRECTORY / "labels.json")[:3]
    manifest, _, _ = build_manifest_and_ground_truth(
        {"val": images}, {"val": FIXTURE_DIRECTORY / "images"}
    )
    predictions = boxes_frame([[10, 10, 200, 200, 2, 0.7]]).assign(image_id=manifest["image_id"][0])
    frame = build_handcrafted_features(manifest, predictions, 0.25, include_metadata=True)
    assert len(frame) == 3 and frame["image_id"].tolist() == manifest["image_id"].tolist()
    assert columns_of_groups(frame.columns, ["metadata"])
    assert np.isfinite(frame[columns_of_groups(frame.columns, ["image_statistics"])]).all().all()


def test_dinov3_preprocessing_shape_and_normalisation():
    image = np.full((720, 1280, 3), 255, dtype=np.uint8)
    tensor = preprocess_for_dinov3(image, 640, 352)
    assert tensor.shape == (3, 352, 640)
    assert tensor[0, 0, 0] == pytest.approx((1 - 0.485) / 0.229, rel=1e-5)


def test_global_features_layout():
    cls_token = np.ones(4)
    patches = np.arange(24, dtype=float).reshape(6, 4)
    values = global_features(cls_token, patches)
    assert values.shape == (2 * 4 + 4,)
    assert values[4:8] == pytest.approx(patches.mean(axis=0))


def test_box_to_cells_alignment():
    # 1280x720 image on a 22 x 40 grid: cells are 32 x 32.7 pixels
    assert box_to_cells([0, 0, 64, 65.4], 1280, 720, 22, 40) == (0, 2, 0, 2)
    assert box_to_cells([1270, 700, 1280, 720], 1280, 720, 22, 40)[1] == 22
    # tiny box -> the single cell holding its centre
    assert box_to_cells([100, 100, 110, 110], 1280, 720, 22, 40) == (3, 4, 3, 4)


def test_dense_pooling_sees_a_planted_object():
    grid = np.zeros((22, 40, 8))
    grid[..., 0] = 1.0  # background direction
    grid[5:8, 10:14, :] = 0.0
    grid[5:8, 10:14, 1] = 1.0  # object direction
    cell_width, cell_height = 1280 / 40, 720 / 22
    box = [10 * cell_width, 5 * cell_height, 14 * cell_width, 8 * cell_height]
    values = dense_features(grid, np.array([box]), 1280, 720)
    named = dict(zip(DENSE_STATISTIC_NAMES, values, strict=False))
    assert named["object_context_cosine_mean"] == pytest.approx(0.0, abs=1e-9)
    assert named["uncovered_fraction"] == pytest.approx(1 - 12 / 880)
    uncovered_mean = values[len(DENSE_STATISTIC_NAMES) :]
    assert uncovered_mean[0] == pytest.approx(1.0) and uncovered_mean[1] == pytest.approx(0.0)


def test_extract_features_with_a_fake_dinov3_runner_resumes(tmp_path):
    images = load_bdd_labels(FIXTURE_DIRECTORY / "labels.json")[:4]
    manifest, _, _ = build_manifest_and_ground_truth(
        {"val": images}, {"val": FIXTURE_DIRECTORY / "images"}
    )
    predictions = boxes_frame([[10, 10, 200, 200, 2, 0.7]]).assign(image_id=manifest["image_id"][0])
    calls = []

    def fake_runner(batch):
        calls.append(len(batch))
        return np.ones((len(batch), 6)), np.ones((len(batch), 22, 40, 6))

    arguments = dict(
        prelabel_threshold=0.25, output_directory=tmp_path, rows_per_part=3,
        dinov3_runner=fake_runner, dinov3_cache_key="fake", dinov3_batch_size=2,
    )  # fmt: skip
    files = extract_features(manifest, predictions, **arguments)
    assert len(files) == 2 and sum(calls) == 4
    extract_features(manifest, predictions, **arguments)  # parts exist: nothing recomputed
    assert sum(calls) == 4
    frame = read_features(tmp_path)
    assert len(frame) == 4
    assert len(columns_of_groups(frame.columns, ["dinov3_global"])) == 2 * 6 + 4
    assert len(columns_of_groups(frame.columns, ["dinov3_dense"])) == len(DENSE_STATISTIC_NAMES) + 6
    with pytest.raises(ValueError, match="incompatible feature cache"):
        extract_features(manifest, predictions.assign(confidence=0.9), **arguments)
