"""P1-T5: 64 image statistics (box + pixel)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from alce.configuration import load_configuration
from alce.data.schemas import YOLO_PREDICTIONS_SCHEMA
from alce.features.image_statistics import (
    BOX_FEATURE_NAMES,
    IMAGE_STATISTICS_FEATURE_NAMES,
    IMAGE_STATISTICS_SCHEMA,
    PIXEL_FEATURE_NAMES,
    build_image_statistics_table,
    compute_box_statistics,
    compute_pixel_statistics,
    load_image_for_statistics,
    pairwise_iou,
)

FIXTURE_IMAGES = Path(__file__).parent / "fixtures" / "bdd" / "images"
TAU_PRE, IOU_MATCH = 0.25, 0.5


def _boxes(rows: list[tuple]) -> pd.DataFrame:
    """rows: (head, cx, cy, w, h, conf, bdd_cls)."""
    frame = pd.DataFrame(rows, columns=["head", "cx", "cy", "w", "h", "conf", "bdd_cls"])
    frame["image_id"] = "image"
    frame["top2_margin"] = 0.5
    frame["cls_entropy"] = 0.2
    frame["is_prelabel"] = (
        (frame["head"] == "o2o") & (frame["conf"] >= TAU_PRE) & frame["bdd_cls"].notna()
    )
    return frame


def _feature(values: np.ndarray, name: str) -> float:
    return float(values[BOX_FEATURE_NAMES.index(name)])


def test_feature_count_matches_student_configuration():
    assert len(IMAGE_STATISTICS_FEATURE_NAMES) == 64
    assert len(set(IMAGE_STATISTICS_FEATURE_NAMES)) == 64
    assert load_configuration("student")["image_statistics"] == 64


def test_pairwise_iou():
    first = np.array([[0.5, 0.5, 0.2, 0.2]])
    second = np.array([[0.5, 0.5, 0.2, 0.2], [0.6, 0.5, 0.2, 0.2], [0.9, 0.9, 0.1, 0.1]])
    assert pairwise_iou(first, second)[0] == pytest.approx([1.0, 1 / 3, 0.0])
    assert pairwise_iou(np.zeros((0, 4)), second).shape == (0, 3)


def test_box_statistics_of_image_without_boxes_are_zero():
    values = compute_box_statistics(_boxes([]), TAU_PRE, IOU_MATCH)
    assert values.shape == (44,)
    assert np.all(values == 0)


def test_box_statistics_counts():
    boxes = _boxes(
        [
            ("o2o", 0.30, 0.5, 0.10, 0.20, 0.90, "car"),
            ("o2o", 0.31, 0.5, 0.10, 0.20, 0.30, "car"),  # duplicate-like pre-label
            ("o2o", 0.70, 0.5, 0.05, 0.10, 0.20, "pedestrian"),  # below tau_pre
            ("o2o", 0.10, 0.1, 0.05, 0.05, 0.60, None),  # unmappable
            ("o2m", 0.30, 0.5, 0.10, 0.20, 0.85, "truck"),  # matches pre-label, other class
            ("o2m", 0.70, 0.5, 0.05, 0.10, 0.40, "pedestrian"),  # no pre-label -> candidate FN
        ]
    )
    values = compute_box_statistics(boxes, TAU_PRE, IOU_MATCH)
    assert _feature(values, "prelabel_count") == 2
    assert _feature(values, "prelabel_confidence_minimum") == pytest.approx(0.30)
    assert _feature(values, "prelabel_low_confidence_count") == 1
    assert _feature(values, "o2o_below_threshold_count") == 1
    assert _feature(values, "o2o_near_threshold_count") == 1
    assert _feature(values, "unmappable_confident_count") == 1
    assert _feature(values, "prelabel_count_car") == 2
    assert _feature(values, "prelabel_overlapping_pair_count") == 1
    assert _feature(values, "prelabel_crowded_fraction") == 1.0
    assert _feature(values, "o2m_confident_count") == 2
    assert _feature(values, "o2m_unmatched_confident_count") == 1
    assert _feature(values, "o2m_unmatched_pedestrian_count") == 1
    assert _feature(values, "prelabel_without_o2m_support_count") == 0
    assert _feature(values, "prelabel_o2m_class_disagreement_count") == 2


def test_pixel_statistics_of_flat_images():
    gray_image = np.full((180, 320, 3), 0.5)
    values = dict(zip(PIXEL_FEATURE_NAMES, compute_pixel_statistics(gray_image), strict=True))
    assert values["brightness_mean"] == pytest.approx(0.5)
    assert values["brightness_standard_deviation"] == pytest.approx(0.0)
    assert values["brightness_entropy"] == pytest.approx(0.0)
    assert values["edge_density"] == 0.0
    assert values["saturation_mean"] == pytest.approx(0.0)
    black_image = np.zeros((180, 320, 3))
    black_values = dict(
        zip(PIXEL_FEATURE_NAMES, compute_pixel_statistics(black_image), strict=True)
    )
    assert black_values["dark_pixel_fraction"] == 1.0


def test_pixel_statistics_detect_edges_and_brightness_layout():
    image = np.zeros((180, 320, 3))
    image[:60] = 1.0  # bright sky, dark road
    values = dict(zip(PIXEL_FEATURE_NAMES, compute_pixel_statistics(image), strict=True))
    assert values["top_third_brightness_mean"] == pytest.approx(1.0)
    assert values["bottom_third_brightness_mean"] == pytest.approx(0.0)
    assert values["edge_density"] > 0


def test_fixture_image_loads_at_reduced_size():
    path = sorted(FIXTURE_IMAGES.glob("*.jpg"))[0]
    rgb = load_image_for_statistics(path)
    assert rgb.shape == (180, 320, 3)
    assert rgb.min() >= 0 and rgb.max() <= 1
    assert np.isfinite(compute_pixel_statistics(rgb)).all()


def test_build_table_on_fixtures():
    image_ids = sorted(path.stem for path in FIXTURE_IMAGES.glob("*.jpg"))
    boxes = _boxes(
        [("o2o", 0.5, 0.5, 0.1, 0.1, 0.9, "car"), ("o2m", 0.5, 0.5, 0.1, 0.1, 0.8, "car")]
    )
    boxes["image_id"] = image_ids[0]
    boxes["box_id"] = [0, 1]
    boxes["coco_cls"] = 2
    predictions = pa.Table.from_pandas(boxes, preserve_index=False).select(
        YOLO_PREDICTIONS_SCHEMA.names
    )
    table = build_image_statistics_table(
        image_ids, predictions.cast(YOLO_PREDICTIONS_SCHEMA), FIXTURE_IMAGES, TAU_PRE, IOU_MATCH
    )
    assert table.schema.equals(IMAGE_STATISTICS_SCHEMA)
    assert table.num_rows == len(image_ids) == 20
    assert table["image_id"].to_pylist() == image_ids
    prelabel_counts = table["prelabel_count"].to_pylist()
    assert prelabel_counts[0] == 1 and sum(prelabel_counts) == 1
