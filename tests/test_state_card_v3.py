"""Tests for v3 text state cards with per-box lists and base model predictions."""

from __future__ import annotations

import pandas as pd
import pytest

from alce.data.schema import CLASS_ID_BY_NAME
from alce.judges.decision_dataset import (
    DECISION_HYPOTHESES,
    build_base_texts,
    build_box_texts,
    decision_pairs,
)
from alce.judges.state_card import base_prediction_text, box_list_text, state_card


def sample_feature_row(**overrides: float) -> dict[str, float]:
    row: dict[str, float] = {
        "yolo_confidence__prelabel_empty": 0.0,
        "yolo_confidence__confidence_mean": 0.614,
        "yolo_confidence__confidence_quantile_10": 0.312,
        "yolo_confidence__low_confidence_prelabel_count": 4.0,
        "yolo_confidence__near_threshold_count": 5.0,
        "yolo_confidence__below_threshold_count": 7.0,
        "yolo_confidence__below_threshold_confidence_sum": 2.41,
        "yolo_confidence__near_threshold_uncovered_count": 3.0,
        "box_geometry__prelabel_count": 23.0,
        "box_geometry__class_count_pedestrian": 6.0,
        "box_geometry__class_count_rider": 0.0,
        "box_geometry__class_count_car": 14.0,
        "box_geometry__class_count_truck": 0.0,
        "box_geometry__class_count_bus": 0.0,
        "box_geometry__class_count_train": 0.0,
        "box_geometry__class_count_motorcycle": 0.0,
        "box_geometry__class_count_bicycle": 0.0,
        "box_geometry__class_count_traffic_light": 3.0,
        "box_geometry__class_count_traffic_sign": 0.0,
        "box_geometry__small_fraction": 0.52,
        "box_geometry__tiny_count": 4.0,
        "box_geometry__pair_iou_maximum": 0.71,
        "box_geometry__crowded_fraction": 0.30,
        "box_geometry__edge_touch_fraction": 0.12,
        "box_geometry__coverage_fraction": 0.18,
        "image_statistics__brightness_mean": 0.21,
        "image_statistics__dark_pixel_fraction": 0.64,
        "image_statistics__sharpness_laplacian_variance": 85.0,
        "image_statistics__edge_density": 0.04,
        "image_statistics__noise_level": 0.015,
    }
    row.update(overrides)
    return row


def test_box_list_text_sorting_tie_breaking_and_truncation() -> None:
    predictions = pd.DataFrame(
        [
            {
                "image_id": "image_01",
                "pred_id": 2,
                "x1": 100.0,
                "y1": 100.0,
                "x2": 150.0,
                "y2": 150.0,
                "class_id": CLASS_ID_BY_NAME["car"],
                "confidence": 0.40,
            },
            {
                "image_id": "image_01",
                "pred_id": 1,
                "x1": 10.0,
                "y1": 10.0,
                "x2": 50.0,
                "y2": 50.0,
                "class_id": CLASS_ID_BY_NAME["pedestrian"],
                "confidence": 0.40,
            },
            {
                "image_id": "image_01",
                "pred_id": 3,
                "x1": 210.0,
                "y1": 210.0,
                "x2": 260.0,
                "y2": 260.0,
                "class_id": CLASS_ID_BY_NAME["bus"],
                "confidence": 0.26,
            },
            {
                "image_id": "image_01",
                "pred_id": 0,
                "x1": 210.0,
                "y1": 10.0,
                "x2": 260.0,
                "y2": 60.0,
                "class_id": CLASS_ID_BY_NAME["truck"],
                "confidence": 0.90,
            },
        ]
    )

    text = box_list_text(
        predictions,
        width=300,
        height=300,
        prelabel_threshold=0.25,
        maximum_boxes=2,
        maximum_candidates=6,
    )
    first_line, second_line = text.splitlines()
    assert first_line == (
        "Least confident boxes: "
        "bus 0.26 medium bottom-right; "
        "pedestrian 0.40 medium top-left "
        "(2 more boxes not listed)."
    )
    assert second_line == "Uncovered candidates: none."

    # Deterministic when pred_id is absent (falls back to x1, y1 tie-breaker).
    without_pred_id = predictions.drop(columns=["pred_id"]).iloc[::-1].reset_index(drop=True)
    text_without_pred_id = box_list_text(
        without_pred_id,
        width=300,
        height=300,
        prelabel_threshold=0.25,
        maximum_boxes=2,
        maximum_candidates=6,
    )
    assert text_without_pred_id == text


def test_box_list_text_size_and_position_words() -> None:
    predictions = pd.DataFrame(
        [
            {
                "pred_id": 0,
                "x1": 10.0,
                "y1": 10.0,
                "x2": 20.0,
                "y2": 40.0,
                "class_id": CLASS_ID_BY_NAME["traffic light"],
                "confidence": 0.30,
            },
            {
                "pred_id": 1,
                "x1": 100.0,
                "y1": 10.0,
                "x2": 120.0,
                "y2": 60.0,
                "class_id": CLASS_ID_BY_NAME["traffic sign"],
                "confidence": 0.40,
            },
            {
                "pred_id": 2,
                "x1": 200.0,
                "y1": 100.0,
                "x2": 250.0,
                "y2": 180.0,
                "class_id": CLASS_ID_BY_NAME["car"],
                "confidence": 0.50,
            },
            {
                "pred_id": 3,
                "x1": 100.0,
                "y1": 180.0,
                "x2": 220.0,
                "y2": 300.0,
                "class_id": CLASS_ID_BY_NAME["truck"],
                "confidence": 0.60,
            },
        ]
    )

    text = box_list_text(predictions, width=300, height=300, prelabel_threshold=0.25)
    first_line = text.splitlines()[0]
    assert first_line == (
        "Least confident boxes: "
        "traffic light 0.30 tiny top-left; "
        "traffic sign 0.40 small top-center; "
        "car 0.50 medium middle-right; "
        "truck 0.60 large bottom-center."
    )


def test_box_list_text_cross_class_overlap_note() -> None:
    predictions = pd.DataFrame(
        [
            {
                "pred_id": 0,
                "x1": 100.0,
                "y1": 100.0,
                "x2": 160.0,
                "y2": 160.0,
                "class_id": CLASS_ID_BY_NAME["car"],
                "confidence": 0.30,
            },
            {
                "pred_id": 1,
                "x1": 105.0,
                "y1": 100.0,
                "x2": 165.0,
                "y2": 160.0,
                "class_id": CLASS_ID_BY_NAME["truck"],
                "confidence": 0.80,
            },
            {
                "pred_id": 2,
                "x1": 10.0,
                "y1": 10.0,
                "x2": 50.0,
                "y2": 50.0,
                "class_id": CLASS_ID_BY_NAME["car"],
                "confidence": 0.60,
            },
            {
                "pred_id": 3,
                "x1": 10.0,
                "y1": 10.0,
                "x2": 50.0,
                "y2": 50.0,
                "class_id": CLASS_ID_BY_NAME["car"],
                "confidence": 0.65,
            },
        ]
    )

    text = box_list_text(predictions, width=300, height=300, prelabel_threshold=0.25)
    first_line = text.splitlines()[0]
    assert "car 0.30 medium middle-center overlaps truck" in first_line
    assert "truck 0.80 medium middle-center overlaps car" in first_line
    assert "car 0.60 medium top-left overlaps" not in first_line
    assert "car 0.65 medium top-left overlaps" not in first_line


def test_box_list_text_uncovered_vs_covered_candidates_and_truncation() -> None:
    predictions = pd.DataFrame(
        [
            {
                "pred_id": 0,
                "x1": 100.0,
                "y1": 100.0,
                "x2": 160.0,
                "y2": 160.0,
                "class_id": CLASS_ID_BY_NAME["car"],
                "confidence": 0.70,
            },
            {
                "pred_id": 1,
                "x1": 100.0,
                "y1": 100.0,
                "x2": 160.0,
                "y2": 160.0,
                "class_id": CLASS_ID_BY_NAME["truck"],
                "confidence": 0.24,
            },
            {
                "pred_id": 2,
                "x1": 10.0,
                "y1": 10.0,
                "x2": 20.0,
                "y2": 40.0,
                "class_id": CLASS_ID_BY_NAME["pedestrian"],
                "confidence": 0.22,
            },
            {
                "pred_id": 3,
                "x1": 250.0,
                "y1": 250.0,
                "x2": 270.0,
                "y2": 290.0,
                "class_id": CLASS_ID_BY_NAME["rider"],
                "confidence": 0.15,
            },
            {
                "pred_id": 4,
                "x1": 10.0,
                "y1": 250.0,
                "x2": 30.0,
                "y2": 290.0,
                "class_id": CLASS_ID_BY_NAME["bicycle"],
                "confidence": 0.10,
            },
        ]
    )

    text = box_list_text(
        predictions,
        width=300,
        height=300,
        prelabel_threshold=0.25,
        maximum_boxes=12,
        maximum_candidates=2,
    )
    first_line, second_line = text.splitlines()
    assert first_line == "Least confident boxes: car 0.70 medium middle-center."
    assert second_line == (
        "Uncovered candidates: "
        "pedestrian 0.22 tiny top-left; "
        "rider 0.15 small bottom-right "
        "(1 more)."
    )
    assert "truck 0.24" not in second_line


def test_box_list_text_empty_image() -> None:
    empty_predictions = pd.DataFrame(
        columns=["image_id", "pred_id", "x1", "y1", "x2", "y2", "class_id", "confidence"]
    )
    text = box_list_text(empty_predictions, width=1280, height=720, prelabel_threshold=0.25)
    assert text == "Least confident boxes: none.\nUncovered candidates: none."


def test_base_prediction_text_formats_values_and_nan() -> None:
    assert base_prediction_text(0.834, 0.121, 0.45) == (
        "Base model: bad probability 0.83, missed-person probability 0.12, effort 0.45."
    )
    assert base_prediction_text(float("nan"), None, float("inf")) == (
        "Base model: bad probability unknown, missed-person probability unknown, effort unknown."
    )


def test_state_card_v3_extends_v1_without_changing_v1() -> None:
    row = sample_feature_row()
    v1_card = state_card(row, version="v1")
    box_text = "Least confident boxes: none.\nUncovered candidates: none."
    base_text = base_prediction_text(0.83, 0.12, 0.45)

    v3_without_base = state_card(row, version="v3", box_text=box_text)
    assert v3_without_base.startswith(v1_card + "\n")
    assert v3_without_base == f"{v1_card}\n{box_text}"

    v3_with_base = state_card(row, version="v3", box_text=box_text, base_text=base_text)
    assert v3_with_base.startswith(v1_card + "\n")
    assert v3_with_base == f"{v1_card}\n{box_text}\n{base_text}"

    assert state_card(row) == v1_card

    with pytest.raises(ValueError, match="box_text"):
        state_card(row, version="v3")


def test_build_helpers_and_decision_pairs_v3() -> None:
    features = pd.DataFrame(
        [
            {"image_id": "image_01", **sample_feature_row()},
            {"image_id": "image_02", **sample_feature_row(image_statistics__brightness_mean=0.55)},
        ]
    )
    targets = pd.DataFrame(
        [
            {"image_id": "image_01", "bad": 0, "effort_level": "Low", "critical_miss": 0},
            {"image_id": "image_02", "bad": 1, "effort_level": "High", "critical_miss": 1},
        ]
    )
    manifest_sizes = pd.DataFrame(
        [
            {"image_id": "image_01", "width": 300, "height": 300},
            {"image_id": "image_02", "width": 300, "height": 300},
        ]
    )
    predictions = pd.DataFrame(
        [
            {
                "image_id": "image_01",
                "pred_id": 0,
                "x1": 100.0,
                "y1": 100.0,
                "x2": 150.0,
                "y2": 150.0,
                "class_id": CLASS_ID_BY_NAME["car"],
                "confidence": 0.42,
            }
        ]
    )
    base_predictions = pd.DataFrame(
        [
            {"image_id": "image_01", "p_bad": 0.20, "p_critical_miss": 0.05, "effort": 0.10},
            {
                "image_id": "image_02",
                "p_bad": 0.85,
                "p_critical_miss": float("nan"),
                "effort": 0.72,
            },
        ]
    )

    box_texts = build_box_texts(
        features["image_id"],
        predictions,
        manifest_sizes,
        prelabel_threshold=0.25,
    )
    assert set(box_texts) == {"image_01", "image_02"}
    assert "car 0.42 medium middle-center." in box_texts["image_01"]
    assert box_texts["image_02"] == "Least confident boxes: none.\nUncovered candidates: none."

    base_texts = build_base_texts(base_predictions)
    assert base_texts["image_01"] == (
        "Base model: bad probability 0.20, missed-person probability 0.05, effort 0.10."
    )
    assert base_texts["image_02"] == (
        "Base model: bad probability 0.85, missed-person probability unknown, effort 0.72."
    )

    pairs = decision_pairs(
        features,
        targets,
        state_card_version="v3",
        box_texts=box_texts,
        base_texts=base_texts,
    )
    assert len(pairs) == len(features) * len(DECISION_HYPOTHESES)

    first_premise = pairs.loc[pairs["image_id"] == "image_01", "premise"].iloc[0]
    second_premise = pairs.loc[pairs["image_id"] == "image_02", "premise"].iloc[0]
    assert box_texts["image_01"] in first_premise
    assert base_texts["image_01"] in first_premise
    assert box_texts["image_02"] in second_premise
    assert base_texts["image_02"] in second_premise

    with pytest.raises(ValueError, match="box_texts"):
        decision_pairs(features, targets, state_card_version="v3")

    with pytest.raises(ValueError, match="image_02"):
        decision_pairs(
            features,
            targets,
            state_card_version="v3",
            box_texts={"image_01": box_texts["image_01"]},
        )

    with pytest.raises(ValueError, match="image_02"):
        decision_pairs(
            features,
            targets,
            state_card_version="v3",
            box_texts=box_texts,
            base_texts={"image_01": base_texts["image_01"]},
        )
