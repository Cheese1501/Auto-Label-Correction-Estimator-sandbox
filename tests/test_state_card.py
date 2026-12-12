"""Tests for text state cards, NLI decision pairs, probability reshaping, and config."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alce.configuration import load_configuration
from alce.judges import decision_dataset
from alce.judges import state_card as state_card_module
from alce.judges.decision_dataset import (
    CONTRADICTION,
    DECISION_HYPOTHESES,
    DECISION_PROBABILITY_PREFIX,
    ENTAILMENT,
    decision_pairs,
    decision_probabilities_frame,
    hypothesis_labels,
)
from alce.judges.state_card import STATE_CARD_COLUMNS, STATE_CARD_VERSION, state_card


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


def empty_feature_row(**overrides: float) -> dict[str, float]:
    row = sample_feature_row(
        yolo_confidence__prelabel_empty=1.0,
        yolo_confidence__confidence_mean=float("nan"),
        yolo_confidence__confidence_quantile_10=float("nan"),
        yolo_confidence__low_confidence_prelabel_count=0.0,
        yolo_confidence__near_threshold_count=1.0,
        yolo_confidence__below_threshold_count=2.0,
        yolo_confidence__below_threshold_confidence_sum=0.55,
        yolo_confidence__near_threshold_uncovered_count=1.0,
        box_geometry__prelabel_count=0.0,
        box_geometry__class_count_pedestrian=0.0,
        box_geometry__class_count_car=0.0,
        box_geometry__class_count_traffic_light=0.0,
        box_geometry__small_fraction=0.0,
        box_geometry__tiny_count=0.0,
        box_geometry__pair_iou_maximum=0.0,
        box_geometry__crowded_fraction=0.0,
        box_geometry__edge_touch_fraction=0.0,
        box_geometry__coverage_fraction=0.0,
    )
    row.update(overrides)
    return row


def test_state_card_is_deterministic_and_ignores_extra_columns():
    base_row = sample_feature_row()
    first = state_card(base_row)
    second = state_card(base_row)
    assert first == second

    with_extra = {
        **base_row,
        "dinov3_global__000": 9.5,
        "metadata__weather_rainy": 1.0,
    }
    assert state_card(with_extra) == first
    assert state_card(pd.Series(base_row)) == first


def test_state_card_mentions_counts_classes_and_brightness_regimes():
    card = state_card(sample_feature_row())
    word_count = len(card.split())
    assert 60 <= word_count <= 120

    assert "Pre-label: 23 boxes (pedestrian 6, car 14, traffic light 3)." in card
    assert "Confidence mean 0.61, 10th percentile 0.31, low-confidence boxes 4;" in card
    assert "5 boxes near the threshold; 7 candidates below the threshold" in card
    assert "(confidence sum 2.41), 3 of them not covered by any box." in card
    assert "Small boxes 52%, tiny 4." in card
    assert "Max overlap IoU 0.71, crowded 30%, touching the edge 12%, coverage 0.18." in card
    assert "Image: dark (brightness 0.21), dark pixels 64%, sharpness 85, edge density 0.04" in card

    for absent_class in ("rider", "truck", "bus", "train", "motorcycle", "bicycle", "traffic sign"):
        assert absent_class not in card

    dim_card = state_card(sample_feature_row(image_statistics__brightness_mean=0.25))
    assert "Image: dim (brightness 0.25)" in dim_card

    bright_card = state_card(sample_feature_row(image_statistics__brightness_mean=0.40))
    assert "Image: bright (brightness 0.40)" in bright_card

    low_variance_card = state_card(
        sample_feature_row(image_statistics__sharpness_laplacian_variance=0.0045)
    )
    assert "sharpness 0.0045" in low_variance_card


def test_state_card_handles_empty_prelabel_and_nan_values():
    empty_card = state_card(empty_feature_row())
    assert empty_card.startswith("Pre-label: no boxes.")
    assert "1 box near the threshold; 2 candidates below the threshold" in empty_card
    assert "Confidence mean" not in empty_card
    assert "Image: dark (brightness 0.21)" in empty_card

    missing_values_card = state_card(
        sample_feature_row(
            yolo_confidence__confidence_mean=float("nan"),
            yolo_confidence__confidence_quantile_10=math.nan,
            box_geometry__small_fraction=float("nan"),
            image_statistics__brightness_mean=float("nan"),
            image_statistics__sharpness_laplacian_variance=float("nan"),
            image_statistics__noise_level=float("nan"),
        )
    )
    assert "Confidence mean unknown, 10th percentile unknown" in missing_values_card
    assert "Small boxes unknown" in missing_values_card
    assert "Image: brightness unknown" in missing_values_card
    assert "sharpness unknown" in missing_values_card
    assert "noise unknown" in missing_values_card


def test_state_card_raises_key_error_naming_missing_column():
    for column in (
        "yolo_confidence__confidence_mean",
        "box_geometry__class_count_traffic_light",
        "image_statistics__brightness_mean",
    ):
        incomplete = sample_feature_row()
        del incomplete[column]
        with pytest.raises(KeyError, match=column):
            state_card(incomplete)


def test_state_card_contains_no_target_words():
    forbidden_words = ("bad", "oracle", "effort", "target", "ground truth")
    cards = [
        state_card(sample_feature_row()),
        state_card(empty_feature_row()),
        state_card(sample_feature_row(image_statistics__brightness_mean=float("nan"))),
    ]
    for card in cards:
        lowered = card.lower()
        for word in forbidden_words:
            assert word not in lowered


def test_hypothesis_labels_on_synthetic_targets():
    clean_low = hypothesis_labels({"bad": False, "effort_level": "Low", "critical_miss": False})
    assert clean_low == {
        "acceptable": ENTAILMENT,
        "effort_low": ENTAILMENT,
        "effort_medium": CONTRADICTION,
        "effort_high": CONTRADICTION,
        "missed_person": CONTRADICTION,
    }

    medium_bad = hypothesis_labels({"bad": 1, "effort_level": "Medium", "critical_miss": 0})
    assert medium_bad == {
        "acceptable": CONTRADICTION,
        "effort_low": CONTRADICTION,
        "effort_medium": ENTAILMENT,
        "effort_high": CONTRADICTION,
        "missed_person": CONTRADICTION,
    }

    high_critical = hypothesis_labels({"bad": True, "effort_level": "High", "critical_miss": True})
    assert high_critical == {
        "acceptable": CONTRADICTION,
        "effort_low": CONTRADICTION,
        "effort_medium": CONTRADICTION,
        "effort_high": ENTAILMENT,
        "missed_person": ENTAILMENT,
    }

    with pytest.raises(ValueError, match="effort_level"):
        hypothesis_labels({"bad": False, "effort_level": "Extreme", "critical_miss": False})
    with pytest.raises(KeyError, match="critical_miss"):
        hypothesis_labels({"bad": False, "effort_level": "Low"})


def test_decision_pairs_shape_order_and_hypothesis_subset():
    features = pd.DataFrame(
        [
            {"image_id": "image_01", **sample_feature_row(), "dinov3_global__000": 1.0},
            {"image_id": "image_02", **empty_feature_row(), "dinov3_global__000": 2.0},
            {
                "image_id": "image_03",
                **sample_feature_row(image_statistics__brightness_mean=0.55),
                "dinov3_global__000": 3.0,
            },
        ]
    )
    targets = pd.DataFrame(
        [
            {"image_id": "image_01", "bad": 0, "effort_level": "Low", "critical_miss": 0},
            {"image_id": "image_02", "bad": 1, "effort_level": "High", "critical_miss": 1},
            {"image_id": "image_03", "bad": 1, "effort_level": "Medium", "critical_miss": 0},
        ]
    )

    pairs = decision_pairs(features, targets)
    assert list(pairs.columns) == ["image_id", "premise", "hypothesis_name", "hypothesis", "label"]
    assert pairs.shape == (len(features) * len(DECISION_HYPOTHESES), 5)
    assert pairs["image_id"].tolist() == ["image_01"] * 5 + ["image_02"] * 5 + ["image_03"] * 5
    second_premise = pairs.loc[pairs["image_id"] == "image_02", "premise"].iloc[0]
    assert second_premise.startswith("Pre-label: no boxes.")
    assert set(pairs["label"].unique()).issubset({CONTRADICTION, ENTAILMENT})

    subset_pairs = decision_pairs(features, targets, hypotheses=["acceptable", "missed_person"])
    assert subset_pairs.shape == (len(features) * 2, 5)
    assert subset_pairs["hypothesis_name"].tolist() == ["acceptable", "missed_person"] * 3

    custom_pairs = decision_pairs(
        features, targets, hypotheses={"acceptable": "Custom acceptance statement."}
    )
    assert custom_pairs.shape == (len(features), 5)
    assert custom_pairs["hypothesis"].unique().tolist() == ["Custom acceptance statement."]


def test_decision_pairs_enforces_one_percent_join_loss_limit():
    feature_rows = [
        {"image_id": f"image_{index:03d}", **sample_feature_row()} for index in range(100)
    ]
    features = pd.DataFrame(feature_rows)

    ninety_nine_targets = pd.DataFrame(
        [
            {
                "image_id": f"image_{index:03d}",
                "bad": 0,
                "effort_level": "Low",
                "critical_miss": 0,
            }
            for index in range(99)
        ]
    )
    allowed_pairs = decision_pairs(features, ninety_nine_targets)
    assert len(allowed_pairs) == 99 * len(DECISION_HYPOTHESES)

    ninety_eight_targets = ninety_nine_targets.iloc[:98].copy()
    with pytest.raises(ValueError, match="lost 2 of 100"):
        decision_pairs(features, ninety_eight_targets)


def test_decision_probabilities_frame_round_trip_and_validation():
    features = pd.DataFrame(
        [
            {"image_id": "image_a", **sample_feature_row()},
            {"image_id": "image_b", **empty_feature_row()},
        ]
    )
    targets = pd.DataFrame(
        [
            {"image_id": "image_a", "bad": 0, "effort_level": "Low", "critical_miss": 0},
            {"image_id": "image_b", "bad": 1, "effort_level": "High", "critical_miss": 1},
        ]
    )
    pairs = decision_pairs(features, targets)
    probabilities = np.linspace(0.05, 0.95, len(pairs))

    wide = decision_probabilities_frame(pairs["image_id"], pairs["hypothesis_name"], probabilities)
    expected_columns = [
        "image_id",
        *(f"{DECISION_PROBABILITY_PREFIX}{name}" for name in DECISION_HYPOTHESES),
    ]
    assert list(wide.columns) == expected_columns
    assert wide["image_id"].tolist() == ["image_a", "image_b"]
    for row_index, pair_row in pairs.iterrows():
        column = f"{DECISION_PROBABILITY_PREFIX}{pair_row['hypothesis_name']}"
        matched = wide.loc[wide["image_id"] == pair_row["image_id"], column].iloc[0]
        assert matched == pytest.approx(probabilities[row_index])

    # Shuffled rows still map every probability to the right (image_id, hypothesis) cell.
    permutation = np.array([7, 2, 9, 0, 5, 3, 8, 1, 6, 4])
    shuffled = decision_probabilities_frame(
        pairs["image_id"].iloc[permutation],
        pairs["hypothesis_name"].iloc[permutation],
        probabilities[permutation],
    )
    realigned = shuffled.set_index("image_id").loc[wide["image_id"], expected_columns[1:]]
    pd.testing.assert_frame_equal(realigned.reset_index(), wide)

    empty = decision_probabilities_frame([], [], [])
    assert list(empty.columns) == ["image_id"]
    assert len(empty) == 0

    with pytest.raises(ValueError, match="1-dimensional"):
        decision_probabilities_frame(["a"], ["acceptable"], np.array([[0.2, 0.8]]))
    with pytest.raises(ValueError, match="same length"):
        decision_probabilities_frame(["a", "b"], ["acceptable"], [0.5])
    with pytest.raises(ValueError, match="finite"):
        decision_probabilities_frame(["a"], ["acceptable"], [float("nan")])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        decision_probabilities_frame(["a"], ["acceptable"], [1.2])
    with pytest.raises(ValueError, match="duplicate"):
        decision_probabilities_frame(["a", "a"], ["acceptable", "acceptable"], [0.4, 0.6])
    with pytest.raises(ValueError, match="complete image x hypothesis grid"):
        decision_probabilities_frame(
            ["a", "a", "b"],
            ["acceptable", "missed_person", "acceptable"],
            [0.9, 0.1, 0.3],
        )


def test_openjev_decision_yaml_configuration():
    configuration = load_configuration("openjev_decision")
    assert configuration["state_card_version"] == STATE_CARD_VERSION
    assert configuration["hypotheses"] == list(DECISION_HYPOTHESES)
    assert configuration["repository"] == "AlexWortega/openjev"
    assert configuration["base_checkpoints"] == [
        "qwen3.5-0.8b-nli-v2s-long",
        "qwen3.5-2b-nli-v5",
        "qwen3.5-4b-nli-v5",
    ]
    assert configuration["maximum_length"] == 512

    training = configuration["training"]
    assert isinstance(training["learning_rate"], float)
    assert training["learning_rate"] == pytest.approx(2e-5)
    assert training["epochs"] == 1
    assert training["batch_size"] == 16
    assert training["gradient_accumulation"] == 2
    assert training["warmup_ratio"] == pytest.approx(0.05)
    assert training["seed"] == 13


def test_state_card_and_decision_modules_have_no_heavy_imports():
    forbidden = {"torch", "transformers", "PIL", "sklearn", "lightgbm"}
    for module in (state_card_module, decision_dataset):
        assert module.__file__ is not None
        source = Path(module.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = {alias.name.split(".")[0] for alias in node.names}
                assert not (roots & forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden


def test_state_card_columns_exclude_dinov3_and_metadata():
    for column in STATE_CARD_COLUMNS:
        assert not column.startswith("dinov3")
        assert not column.startswith("metadata__")
