"""Offline tests for the openjev judge: crops, claims, features, validation, and config."""

from __future__ import annotations

import ast
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from alce.configuration import load_configuration
from alce.data.schema import BDD_CLASSES
from alce.judges import openjev_claims, openjev_features, openjev_scorer
from alce.judges.openjev_claims import (
    BOX_CLASS_KIND,
    IMAGE_MISSING_KIND,
    box_claims,
    box_crop,
    missing_claims,
)
from alce.judges.openjev_features import OpenJevSettings, judge_image
from alce.judges.openjev_scorer import (
    LABEL_ORDER,
    TransformersOpenJevScorer,
    validate_probabilities,
)


class FakeOpenJevScorer:
    """Deterministic scorer with no torch dependency; records calls for inspection."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, int], list[str]]] = []

    def score(self, image: Image.Image, hypotheses: Sequence[str]) -> np.ndarray:
        hypothesis_list = list(hypotheses)
        self.calls.append((image.size, hypothesis_list))
        rows: list[list[float]] = []
        for hypothesis in hypothesis_list:
            lowered = hypothesis.lower()
            if "car" in lowered:
                rows.append([0.80, 0.10, 0.10])
            elif "person" in lowered:
                rows.append([0.70, 0.20, 0.10])
            elif "vehicle" in lowered:
                rows.append([0.25, 0.65, 0.10])
            elif "traffic control" in lowered:
                rows.append([0.45, 0.45, 0.10])
            elif "truck" in lowered:
                rows.append([0.45, 0.45, 0.10])  # tie: not strictly contradicted
            else:
                rows.append([0.10, 0.80, 0.10])
        return np.asarray(rows, dtype=np.float64)


def make_gradient_image(width: int = 200, height: int = 100) -> Image.Image:
    horizontal = np.linspace(0, 255, width, dtype=np.uint8)
    vertical = np.linspace(0, 255, height, dtype=np.uint8)
    red = np.broadcast_to(horizontal[None, :], (height, width))
    green = np.broadcast_to(vertical[:, None], (height, width))
    blue = np.full((height, width), 128, dtype=np.uint8)
    return Image.fromarray(np.stack([red, green, blue], axis=-1), mode="RGB")


def test_box_crop_enlarges_clips_and_scales_long_side():
    image = make_gradient_image(width=200, height=100)

    centered = box_crop(image, [60, 30, 140, 70], context_factor=1.5, long_side=120)
    assert centered.mode == "RGB"
    assert centered.size == (120, 60)

    # Box touching the top-left border clips to x=0, y=0: box 20x10 -> 30x15 around (10, 5)
    # Clipped window is [0, 25] x [0, 13] -> 25x13, resized so long side is 100.
    clipped = box_crop(image, [0, 0, 20, 10], context_factor=1.5, long_side=100)
    assert max(clipped.size) == 100
    assert clipped.size == (100, round(13 * 100 / 25))

    # Inverted coordinates yield the exact same pixels as normalized coordinates.
    normal = box_crop(image, [50, 20, 110, 80], context_factor=1.5, long_side=90)
    inverted = box_crop(image, [110, 80, 50, 20], context_factor=1.5, long_side=90)
    assert inverted.size == normal.size == (90, 90)
    assert np.array_equal(np.asarray(inverted), np.asarray(normal))

    # Degenerate out-of-bounds box is clamped to at least 1x1 before resizing.
    out_of_bounds = box_crop(image, [250, 150, 250, 150], context_factor=1.5, long_side=64)
    assert out_of_bounds.size == (64, 64)


def test_box_claims_skip_small_boxes_and_keep_one_based_indices():
    boxes = [
        [10, 10, 15, 30],  # width 5 < 8 -> skipped
        [20, 20, 60, 50],  # 40x30 -> kept as box_index 2 (car)
        [100, 100, 108, 108],  # 8x8 == 8 -> kept as box_index 3 (pedestrian)
        [80, 90, 60, 70],  # inverted 20x20 -> kept as box_index 4 (traffic sign)
    ]
    class_ids = [2, 2, 0, 9]

    claims = box_claims(boxes, class_ids, minimum_box_side=8)
    assert [claim.box_index for claim in claims] == [2, 3, 4]
    assert [claim.claim_id for claim in claims] == ["box_2", "box_3", "box_4"]
    assert all(claim.kind == BOX_CLASS_KIND for claim in claims)
    assert claims[0].class_name == "car"
    assert claims[0].hypothesis == "The object in the center of this image is a car."
    assert claims[1].class_name == "pedestrian"
    assert claims[1].hypothesis == "The object in the center of this image is a pedestrian."
    assert claims[2].class_name == "traffic sign"
    assert claims[2].hypothesis == "The object in the center of this image is a traffic sign."


def test_missing_claims_format_and_metadata():
    groups = {
        "person": ("pedestrian", "rider"),
        "traffic control": ("traffic light", "traffic sign"),
    }
    claims = missing_claims(groups)
    assert len(claims) == 2
    assert claims[0].claim_id == "missing_person"
    assert claims[0].kind == IMAGE_MISSING_KIND
    assert claims[0].box_index is None
    assert claims[0].class_name == "person"
    assert claims[0].hypothesis == "Every person in this image is enclosed by a drawn box."
    assert claims[1].claim_id == "missing_traffic_control"
    assert claims[1].hypothesis == (
        "Every traffic control in this image is enclosed by a drawn box."
    )


def test_judge_image_features_with_boxes_and_skips():
    settings = OpenJevSettings.from_configuration()
    scorer = FakeOpenJevScorer()
    image = make_gradient_image(width=640, height=360)
    boxes = [
        [10, 10, 14, 40],  # width 4 -> skipped
        [50, 50, 150, 120],  # car -> [0.80, 0.10, 0.10], contradicted
        [200, 100, 300, 200],  # truck -> [0.45, 0.45, 0.10], tie -> not contradicted
        [350, 120, 410, 220],  # pedestrian -> [0.10, 0.80, 0.10], entailed
    ]
    class_ids = [2, 2, 3, 0]

    features = judge_image(image, boxes, class_ids, scorer, settings)

    # 3 box crop calls (1 hypothesis each) + 1 whole-image overlay call (3 missing hypotheses).
    assert len(scorer.calls) == 4
    for crop_size, crop_hypotheses in scorer.calls[:3]:
        assert max(crop_size) == settings.crop_long_side
        assert len(crop_hypotheses) == 1
    overlay_size, overlay_hypotheses = scorer.calls[3]
    assert max(overlay_size) <= settings.overlay_maximum_side
    assert len(overlay_hypotheses) == len(settings.class_groups)

    assert features["openjev__box_count_scored"] == 3
    assert features["openjev__box_count_skipped"] == 1
    assert features["openjev__box_contradiction_mean"] == pytest.approx((0.80 + 0.45 + 0.10) / 3)
    assert features["openjev__box_contradiction_max"] == pytest.approx(0.80)
    assert features["openjev__box_entailment_mean"] == pytest.approx((0.10 + 0.45 + 0.80) / 3)
    assert features["openjev__box_share_contradicted"] == pytest.approx(1 / 3)
    assert features["openjev__missing_person_contradiction"] == pytest.approx(0.70)
    assert features["openjev__missing_vehicle_contradiction"] == pytest.approx(0.25)
    assert features["openjev__missing_traffic_control_contradiction"] == pytest.approx(0.45)


def test_judge_image_with_no_scored_boxes_returns_nan_box_stats():
    settings = OpenJevSettings.from_configuration()
    image = make_gradient_image(width=320, height=240)

    empty_scorer = FakeOpenJevScorer()
    empty_features = judge_image(image, [], [], empty_scorer, settings)
    assert len(empty_scorer.calls) == 1  # overlay missing claims only
    assert empty_features["openjev__box_count_scored"] == 0
    assert empty_features["openjev__box_count_skipped"] == 0
    for key in (
        "openjev__box_contradiction_mean",
        "openjev__box_contradiction_max",
        "openjev__box_entailment_mean",
        "openjev__box_share_contradicted",
    ):
        assert math.isnan(empty_features[key])
    assert empty_features["openjev__missing_person_contradiction"] == pytest.approx(0.70)

    # All boxes below minimum_box_side -> same NaN box stats, skipped count preserved.
    tiny_scorer = FakeOpenJevScorer()
    tiny_features = judge_image(
        image, [[10, 10, 14, 14], [20, 20, 25, 25]], [2, 0], tiny_scorer, settings
    )
    assert len(tiny_scorer.calls) == 1
    assert tiny_features["openjev__box_count_scored"] == 0
    assert tiny_features["openjev__box_count_skipped"] == 2
    assert math.isnan(tiny_features["openjev__box_contradiction_mean"])


def test_validate_probabilities_accepts_valid_and_rejects_invalid():
    assert LABEL_ORDER == ("contradiction", "entailment", "neutral")

    valid = validate_probabilities(np.array([[0.2, 0.5, 0.3], [0.9995, 0.0, 0.0]]), 2)
    assert valid.shape == (2, 3)

    empty = validate_probabilities(np.empty((0, 3)), 0)
    assert empty.shape == (0, 3)

    with pytest.raises(ValueError, match="shape"):
        validate_probabilities(np.array([[0.5, 0.5]]), 1)
    with pytest.raises(ValueError, match="shape"):
        validate_probabilities(np.array([[0.2, 0.5, 0.3]]), 2)
    with pytest.raises(ValueError, match="shape"):
        validate_probabilities(np.array([0.2, 0.5, 0.3]), 1)
    with pytest.raises(ValueError, match="finite"):
        validate_probabilities(np.array([[float("nan"), 0.5, 0.5]]), 1)
    with pytest.raises(ValueError, match="finite"):
        validate_probabilities(np.array([[float("inf"), 0.0, 0.0]]), 1)
    with pytest.raises(ValueError, match="non-negative"):
        validate_probabilities(np.array([[-0.1, 0.6, 0.5]]), 1)
    with pytest.raises(ValueError, match="sum to 1"):
        validate_probabilities(np.array([[0.3, 0.3, 0.3]]), 1)
    with pytest.raises(ValueError, match="sum to 1"):
        validate_probabilities(np.array([[0.5, 0.5, 0.01]]), 1)


def test_real_openjev_yaml_parses_into_settings():
    mapping = load_configuration("openjev")
    settings = OpenJevSettings.from_mapping(mapping)

    assert settings.repository == "AlexWortega/openjev"
    assert settings.subfolder == "qwen3.5-4b-nli-v2"
    assert settings.image_processor == "Qwen/Qwen3.5-4B"
    assert "{image}" in settings.premise_template
    assert settings.maximum_length == 4096
    assert settings.batch_size == 16
    assert settings.crop_context_factor == pytest.approx(1.5)
    assert settings.crop_long_side == 320
    assert settings.minimum_box_side == 8
    assert settings.overlay_maximum_side == 640
    assert settings.pilot_image_count == 200
    assert list(settings.class_groups) == ["person", "vehicle", "traffic control"]

    covered_classes = [
        class_name for members in settings.class_groups.values() for class_name in members
    ]
    assert set(covered_classes) == set(BDD_CLASSES)
    assert len(covered_classes) == len(BDD_CLASSES)

    with pytest.raises(ValueError, match="premise_template"):
        OpenJevSettings.from_mapping({**mapping, "premise_template": "no placeholder"})
    with pytest.raises(ValueError, match="unknown BDD classes"):
        OpenJevSettings.from_mapping({**mapping, "class_groups": {"other": ["spaceship"]}})


def test_transformers_scorer_empty_hypotheses_and_validation_without_torch():
    scorer = TransformersOpenJevScorer(
        repository="AlexWortega/openjev",
        subfolder="qwen3.5-4b-nli-v2",
        image_processor_name="Qwen/Qwen3.5-4B",
        premise_template="{image}",
        maximum_length=4096,
        device="cuda",
        batch_size=16,
    )
    empty = scorer.score(make_gradient_image(64, 64), [])
    assert empty.shape == (0, 3)

    with pytest.raises(ValueError, match="premise_template"):
        TransformersOpenJevScorer(
            repository="AlexWortega/openjev",
            subfolder="qwen3.5-4b-nli-v2",
            image_processor_name="Qwen/Qwen3.5-4B",
            premise_template="missing slot",
            maximum_length=4096,
        )


def test_openjev_modules_have_no_top_level_heavy_imports():
    forbidden = {"torch", "transformers"}
    for module in (openjev_claims, openjev_scorer, openjev_features):
        assert module.__file__ is not None
        source = Path(module.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.Import):
                roots = {alias.name.split(".")[0] for alias in node.names}
                overlap = roots & forbidden
                assert not overlap, f"top-level import of {overlap} in {module.__name__}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden, f"top-level import from {root} in {module.__name__}"


def test_letterbox_matches_the_training_canvas():
    from PIL import Image

    from alce.judges.openjev_scorer import LETTERBOX_FILL, TRAINING_IMAGE_SIZE, letterbox

    tall = letterbox(Image.new("RGB", (50, 400), (255, 0, 0)))
    assert tall.size == TRAINING_IMAGE_SIZE
    assert tall.getpixel((0, 120)) == LETTERBOX_FILL  # padded at the sides
    assert tall.getpixel((160, 120)) == (255, 0, 0)
    wide = letterbox(Image.new("RGB", (1280, 720), (0, 0, 255)))
    assert wide.size == TRAINING_IMAGE_SIZE and wide.getpixel((160, 120)) == (0, 0, 255)


def test_judge_image_uses_batched_pairs_when_the_scorer_offers_them():
    from PIL import Image

    from alce.judges.openjev_features import OpenJevSettings, judge_image

    class BatchedScorer:
        def __init__(self):
            self.pair_calls = []

        def score_pairs(self, images, hypotheses):
            self.pair_calls.append(len(images))
            return np.tile([0.7, 0.2, 0.1], (len(images), 1))

        def score(self, image, hypotheses):
            return np.tile([0.1, 0.8, 0.1], (len(hypotheses), 1))

    scorer = BatchedScorer()
    settings = OpenJevSettings.from_configuration()
    features = judge_image(
        Image.new("RGB", (640, 360)),
        [[10, 10, 110, 110], [200, 50, 300, 200]],
        [2, 0],
        scorer,
        settings,
    )
    assert scorer.pair_calls == [2]
    assert features["openjev__box_contradiction_mean"] == 0.7
    assert features["openjev__box_share_contradicted"] == 1.0


def test_judge_image_missing_claims_only_skips_box_crops():
    settings = OpenJevSettings.from_configuration()
    scorer = FakeOpenJevScorer()
    image = make_gradient_image(width=640, height=360)
    boxes = [[50, 50, 150, 120], [350, 120, 410, 220]]

    features = judge_image(image, boxes, [2, 0], scorer, settings, score_boxes=False)

    assert len(scorer.calls) == 1  # only the overlay call with the missing claims
    assert len(scorer.calls[0][1]) == len(settings.class_groups)
    assert not any(key.startswith("openjev__box_") for key in features)
    assert features["openjev__missing_person_contradiction"] == pytest.approx(0.70)


def test_openjev_judgment_file_name_keeps_the_pilot_name():
    from alce.pipeline import openjev_judgment_file_name

    assert openjev_judgment_file_name("estimator_val", "all") == "openjev_estimator_val.jsonl"
    assert openjev_judgment_file_name("calibration", "missing") == (
        "openjev_calibration_missing.jsonl"
    )


def test_collect_openjev_rejects_unknown_class_groups():
    from typer.testing import CliRunner

    from alce.pipeline import app

    result = CliRunner().invoke(
        app, ["collect-openjev", "--claims", "missing", "--groups", "vehicle,spaceship"]
    )
    assert result.exit_code != 0
    assert "spaceship" in result.output


def test_openjev_image_scores_keeps_probability_features_of_successful_images():
    import pandas as pd

    from alce.pipeline import openjev_image_scores

    judgments = pd.DataFrame(
        [
            {
                "image_id": "a",
                "status": "ok",
                "openjev__missing_vehicle_contradiction": 0.7,
                "openjev__box_count_scored": 3,
                "seconds": 9.0,
            },
            {"image_id": "b", "status": "error", "error": "OSError"},
        ]
    )
    scores = openjev_image_scores(judgments)
    assert list(scores.columns) == ["image_id", "openjev_decision__p_missing_vehicle_contradiction"]
    assert scores["image_id"].tolist() == ["a"]
