"""Tests for v2 text state cards with training-distribution percentiles."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alce.judges.decision_dataset import decision_pairs
from alce.judges.state_card import (
    CLASS_COUNT_COLUMNS,
    HANDCRAFTED_PREFIXES,
    STATE_CARD_COLUMNS,
    STATE_CARD_VERSION,
    StateCardReference,
    state_card,
    state_card_v2,
)

EXTRA_HANDCRAFTED_DEFAULTS: dict[str, float] = {
    "yolo_confidence__confidence_std": 0.14,
    "yolo_confidence__confidence_min": 0.26,
    "yolo_confidence__confidence_max": 0.94,
    "yolo_confidence__confidence_median": 0.63,
    "yolo_confidence__confidence_quantile_25": 0.48,
    "yolo_confidence__confidence_quantile_75": 0.79,
    "yolo_confidence__confidence_quantile_90": 0.88,
    "yolo_confidence__high_confidence_fraction": 0.35,
    "yolo_confidence__confidence_entropy": 0.67,
    "yolo_confidence__below_threshold_confidence_mean": 0.19,
    "box_geometry__area_mean": 0.032,
    "box_geometry__area_std": 0.041,
    "box_geometry__area_min": 0.004,
    "box_geometry__area_max": 0.14,
    "box_geometry__aspect_ratio_mean": 1.35,
    "box_geometry__aspect_ratio_std": 0.42,
    "box_geometry__center_x_mean": 0.51,
    "box_geometry__center_y_mean": 0.56,
    "box_geometry__pair_iou_mean": 0.12,
    "box_geometry__unique_class_count": 3.0,
    "box_geometry__medium_fraction": 0.36,
    "box_geometry__large_fraction": 0.12,
    "image_statistics__brightness_std": 0.18,
    "image_statistics__contrast_rms": 0.22,
    "image_statistics__bright_pixel_fraction": 0.08,
    "image_statistics__saturation_mean": 0.31,
    "image_statistics__saturation_std": 0.15,
    "image_statistics__hue_entropy": 2.45,
    "image_statistics__colorfulness": 24.5,
    "image_statistics__blur_fft_score": 0.62,
    "image_statistics__gradient_magnitude_mean": 0.075,
    "image_statistics__exposure_clip_fraction": 0.025,
}


def full_handcrafted_row(**overrides: float) -> dict[str, float]:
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
        "image_statistics__sharpness_laplacian_variance": 142.4,
        "image_statistics__edge_density": 0.04,
        "image_statistics__noise_level": 0.015,
        **EXTRA_HANDCRAFTED_DEFAULTS,
    }
    row.update(overrides)
    return row


def synthetic_training_features(row_count: int = 50, seed: int = 17) -> pd.DataFrame:
    generator = np.random.default_rng(seed)
    base_row = full_handcrafted_row()
    columns: dict[str, object] = {"image_id": [f"image_{index:03d}" for index in range(row_count)]}
    for column, base_value in base_row.items():
        if column.endswith("_empty"):
            columns[column] = generator.integers(0, 2, size=row_count).astype(np.float64)
        elif column.endswith("_count") or column.startswith("box_geometry__class_count_"):
            upper = max(2, round(base_value) + 10)
            columns[column] = generator.integers(0, upper, size=row_count).astype(np.float64)
        else:
            scale = max(abs(base_value) * 0.5, 0.05)
            values = np.clip(
                base_value + generator.normal(0.0, scale, size=row_count),
                0.0,
                None,
            )
            columns[column] = values
    return pd.DataFrame(columns)


def test_state_card_reference_percentiles() -> None:
    values = list(np.linspace(0.0, 100.0, 101)) + [float("nan"), float("inf"), float("-inf")]
    training_frame = pd.DataFrame(
        {
            "image_id": [f"image_{index:03d}" for index in range(len(values))],
            "yolo_confidence__confidence_mean": values,
            "image_statistics__all_missing": [float("nan")] * len(values),
            "dinov3_global__0": values,
            "bad": [0] * len(values),
        }
    )

    reference = StateCardReference.from_features(training_frame)
    assert reference.columns == (
        "yolo_confidence__confidence_mean",
        "image_statistics__all_missing",
    )
    assert "dinov3_global__0" not in reference.sorted_values
    assert "bad" not in reference.sorted_values

    minimum_percentile = reference.percentile("yolo_confidence__confidence_mean", 0.0)
    median_percentile = reference.percentile("yolo_confidence__confidence_mean", 50.0)
    maximum_percentile = reference.percentile("yolo_confidence__confidence_mean", 100.0)
    assert minimum_percentile is not None and 0 <= minimum_percentile <= 2
    assert median_percentile is not None and 48 <= median_percentile <= 52
    assert maximum_percentile is not None and 98 <= maximum_percentile <= 100

    assert reference.percentile("unknown_column", 0.5) is None
    assert reference.percentile("image_statistics__all_missing", 0.5) is None
    assert reference.percentile("yolo_confidence__confidence_mean", float("nan")) is None
    assert reference.percentile("yolo_confidence__confidence_mean", float("inf")) is None


def test_state_card_v2_covers_all_handcrafted_columns_and_class_list() -> None:
    training_frame = synthetic_training_features()
    reference = StateCardReference.from_features(training_frame)
    assert len(reference.columns) == len(STATE_CARD_COLUMNS) + len(EXTRA_HANDCRAFTED_DEFAULTS)

    row = full_handcrafted_row()
    card = state_card(row, version="v2", reference=reference)
    assert card == state_card_v2(row, reference)
    assert "nan" not in card.lower()

    paragraphs = card.splitlines()
    assert len(paragraphs) == 3
    assert paragraphs[0].startswith("Pre-label confidence: ")
    assert paragraphs[1].startswith("Boxes: ")
    assert paragraphs[2].startswith("Image: ")

    class_count_columns = {column for _, column in CLASS_COUNT_COLUMNS}
    for column in reference.columns:
        if column in class_count_columns:
            continue
        prefix = next(
            candidate for candidate in HANDCRAFTED_PREFIXES if column.startswith(candidate)
        )
        readable_name = column.removeprefix(prefix).replace("_", " ")
        assert readable_name in card

    assert "classes: pedestrian 6, car 14, traffic light 3" in card
    assert "prelabel count 23 (p" in card
    assert "confidence mean 0.61 (p" in card
    assert "noise level 0.015 (p" in card
    assert "sharpness laplacian variance 142 (p" in card

    no_classes_row = full_handcrafted_row(
        box_geometry__class_count_pedestrian=0.0,
        box_geometry__class_count_car=0.0,
        box_geometry__class_count_traffic_light=0.0,
        yolo_confidence__confidence_mean=float("nan"),
        image_statistics__noise_level=float("inf"),
    )
    no_classes_card = state_card(no_classes_row, version="v2", reference=reference)
    assert "classes: none" in no_classes_card
    assert "Pre-label confidence: confidence mean" not in no_classes_card
    assert "; confidence mean" not in no_classes_card
    assert "noise level" not in no_classes_card
    assert "nan" not in no_classes_card.lower()


def test_state_card_v2_is_deterministic_and_under_400_words() -> None:
    training_frame = synthetic_training_features()
    reference = StateCardReference.from_features(training_frame)
    row = full_handcrafted_row()

    first = state_card(row, version="v2", reference=reference)
    second = state_card(row, version="v2", reference=reference)
    assert first == second
    assert state_card(pd.Series(row), version="v2", reference=reference) == first

    word_count = len(first.split())
    assert word_count < 400


def test_state_card_v2_requires_reference_and_rejects_unknown_version() -> None:
    row = full_handcrafted_row()
    assert STATE_CARD_VERSION == "v1"

    with pytest.raises(ValueError, match="reference|StateCardReference"):
        state_card(row, version="v2")

    with pytest.raises(ValueError, match="unknown state card version"):
        state_card(row, version="v3")

    features = synthetic_training_features(row_count=3)
    targets = pd.DataFrame(
        {
            "image_id": features["image_id"],
            "bad": [0, 1, 0],
            "effort_level": ["Low", "High", "Medium"],
            "critical_miss": [0, 1, 0],
        }
    )
    with pytest.raises(ValueError, match="state_card_reference"):
        decision_pairs(features, targets, state_card_version="v2")

    with pytest.raises(ValueError, match="unknown state card version"):
        decision_pairs(features, targets, state_card_version="v9")


def test_state_card_v2_never_includes_non_handcrafted_columns() -> None:
    training_frame = synthetic_training_features(row_count=20)
    training_frame["dinov3_global__0"] = np.linspace(0.0, 1.0, len(training_frame))
    training_frame["bad"] = np.arange(len(training_frame)) % 2
    training_frame["metadata__weather_rainy"] = 1.0

    reference = StateCardReference.from_features(training_frame)
    assert "dinov3_global__0" not in reference.columns
    assert "bad" not in reference.columns
    assert "metadata__weather_rainy" not in reference.columns

    row = {
        **full_handcrafted_row(),
        "dinov3_global__0": 9.87,
        "bad": 1.0,
        "metadata__weather_rainy": 1.0,
    }
    card = state_card(row, version="v2", reference=reference)
    lowered = card.lower()
    for forbidden in ("dinov3", "bad", "metadata", "weather"):
        assert forbidden not in lowered


def test_decision_pairs_v2_matches_v1_labels_and_differs_in_premises() -> None:
    features = synthetic_training_features(row_count=6, seed=23)
    features["dinov3_global__0"] = np.linspace(1.0, 6.0, len(features))
    features["bad"] = [0, 1, 0, 1, 0, 1]
    targets = pd.DataFrame(
        {
            "image_id": features["image_id"],
            "bad": [0, 1, 1, 0, 1, 0],
            "effort_level": ["Low", "High", "Medium", "Low", "High", "Medium"],
            "critical_miss": [0, 1, 0, 0, 1, 0],
        }
    )

    reference = StateCardReference.from_features(features)
    v1_pairs = decision_pairs(features, targets)
    v2_pairs = decision_pairs(
        features,
        targets,
        state_card_version="v2",
        state_card_reference=reference,
    )

    assert list(v2_pairs.columns) == list(v1_pairs.columns)
    assert v2_pairs["image_id"].tolist() == v1_pairs["image_id"].tolist()
    assert v2_pairs["hypothesis_name"].tolist() == v1_pairs["hypothesis_name"].tolist()
    assert v2_pairs["hypothesis"].tolist() == v1_pairs["hypothesis"].tolist()
    assert v2_pairs["label"].tolist() == v1_pairs["label"].tolist()
    assert (v2_pairs["premise"] != v1_pairs["premise"]).all()
    for premise in v2_pairs["premise"].unique():
        assert premise.startswith("Pre-label confidence: ")
        assert "Boxes: " in premise
        assert "Image: " in premise
        assert "dinov3" not in premise.lower()
        assert "bad" not in premise.lower()
