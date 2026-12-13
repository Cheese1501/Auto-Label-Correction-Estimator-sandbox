"""Second-opinion features (1280 px run vs the 640 px pre-label) and the variant comparison."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alce.data.schema import CLASS_ID_BY_NAME
from alce.evaluation.variant_comparison import compare_variants, safe_set_bounds
from alce.features.second_opinion import (
    SecondOpinionSettings,
    build_second_opinion_features,
    image_second_opinion_features,
    second_opinion_column_names,
)

CAR = CLASS_ID_BY_NAME["car"]
TRUCK = CLASS_ID_BY_NAME["truck"]
PEDESTRIAN = CLASS_ID_BY_NAME["pedestrian"]
SETTINGS = SecondOpinionSettings()
GROUP = "second_opinion__"


def test_unseen_boxes_are_counted_by_confidence_group_and_size():
    prelabel = np.array([[100, 100, 200, 200], [400, 100, 500, 200]], float)
    second = np.array(
        [
            [102, 101, 199, 201],  # confirms the first pre-label box
            [600, 300, 620, 330],  # small pedestrian nobody boxed, confident
            [800, 100, 900, 200],  # car nobody boxed, low confidence
        ],
        float,
    )
    features = image_second_opinion_features(
        prelabel, [CAR, CAR], second, [CAR, PEDESTRIAN, CAR], [0.9, 0.6, 0.3], SETTINGS
    )
    assert features[f"{GROUP}unmatched_count_c25"] == 2
    assert features[f"{GROUP}unmatched_count_c50"] == 1
    assert features[f"{GROUP}unmatched_person_count_c50"] == 1
    assert features[f"{GROUP}unmatched_vehicle_count_c25"] == 1
    assert features[f"{GROUP}unmatched_small_count_c50"] == 1
    assert features[f"{GROUP}unmatched_person_confidence_maximum"] == pytest.approx(0.6)
    assert features[f"{GROUP}unmatched_confidence_sum"] == pytest.approx(0.9)
    # the second pre-label box is not confirmed by the 1280 px run (a possible false box)
    assert features[f"{GROUP}prelabel_unconfirmed_count"] == 1
    assert features[f"{GROUP}prelabel_unconfirmed_fraction"] == pytest.approx(0.5)
    assert features[f"{GROUP}unmatched_fraction_c25"] == pytest.approx(2 / 4)
    assert features[f"{GROUP}class_disagreement_count"] == 0
    assert set(features) == set(second_opinion_column_names(SETTINGS))


def test_class_disagreement_and_empty_runs():
    box = np.array([[100, 100, 200, 200]], float)
    disagreement = image_second_opinion_features(box, [CAR], box, [TRUCK], [0.8], SETTINGS)
    assert disagreement[f"{GROUP}class_disagreement_count"] == 1
    assert disagreement[f"{GROUP}unmatched_count_c25"] == 0
    nothing = image_second_opinion_features(
        np.zeros((0, 4)), [], np.zeros((0, 4)), [], [], SETTINGS
    )
    assert all(value == 0 for value in nothing.values())


def test_frame_builder_covers_every_image_and_matches_the_shared_definition():
    from alce.features.extract import build_feature_frame

    predictions = pd.DataFrame(
        {
            "image_id": ["a", "a"],
            "pred_id": [0, 1],
            "x1": [100.0, 300.0], "y1": [100.0, 100.0], "x2": [200.0, 360.0], "y2": [200.0, 160.0],
            "class_id": [CAR, CAR],
            "confidence": [0.9, 0.1],  # the second box is below the pre-label threshold
            "is_prelabel": [True, False],
            "detector_version": "test",
        }
    )  # fmt: skip
    second = predictions.assign(confidence=[0.95, 0.7])
    frame = build_second_opinion_features(["a", "b"], predictions, second, 0.25, SETTINGS)
    assert list(frame["image_id"]) == ["a", "b"]
    assert frame.loc[0, f"{GROUP}unmatched_count_c50"] == 1  # 640 px saw it only below 0.25
    assert (frame.loc[1, second_opinion_column_names(SETTINGS)] == 0).all()
    image = sorted((Path(__file__).parent / "fixtures" / "bdd" / "images").glob("*.jpg"))[0]
    manifest_rows = pd.DataFrame(
        {"image_id": ["a", "b"], "width": [1280, 1280], "height": [720, 720],
         "path": [str(image), str(image)]}
    )  # fmt: skip
    shared = build_feature_frame(
        manifest_rows, predictions, 0.25, second_opinion_predictions=second,
        second_opinion_settings=SETTINGS,
    )  # fmt: skip
    assert any(name.startswith("yolo_confidence__") for name in shared.columns)
    pd.testing.assert_frame_equal(
        shared[frame.columns].reset_index(drop=True), frame, check_dtype=False
    )


def test_settings_reject_levels_below_the_store_threshold():
    with pytest.raises(ValueError):
        SecondOpinionSettings(store_confidence_threshold=0.3, confidence_levels=(0.25,))
    assert SecondOpinionSettings.from_configuration().image_size == 1280


def _comparison_frames(seed: int = 0, count: int = 600):
    random_generator = np.random.default_rng(seed)
    missed = random_generator.poisson(3, count).astype(float)
    bad = (missed + random_generator.normal(0, 1, count) > 3).astype(int)
    targets = pd.DataFrame(
        {
            "image_id": [f"image-{index:04d}" for index in range(count)],
            "n_add": missed,
            "bad": bad,
            "critical_miss": (missed > 4).astype(int),
            "effort": np.clip(missed / 10, 0, 1),
        }
    )

    def predictions(noise: float) -> pd.DataFrame:
        guess = missed + random_generator.normal(0, noise, count)
        return pd.DataFrame(
            {
                "image_id": targets["image_id"],
                "expected_add": guess,
                "p_bad": 1 / (1 + np.exp(-(guess - 3))),
                "p_critical_miss": 1 / (1 + np.exp(-(guess - 4))),
                "effort": np.clip(guess / 10, 0, 1),
            }
        )

    groups = [f"session-{index // 3:03d}" for index in range(count)]
    return targets, predictions, groups


def test_a_clearly_better_candidate_is_kept_and_an_equal_one_is_not():
    targets, predictions, groups = _comparison_frames()
    baseline = predictions(3.0)
    better = compare_variants(targets, baseline, predictions(0.5), groups, resamples=200)
    assert better["decision"] == "keep candidate"
    assert better["metrics"]["missed_objects_spearman"]["verdict"] == "better"
    assert better["metrics"]["effort_mae"]["verdict"] == "better"  # lower MAE is better
    same = compare_variants(targets, baseline, baseline.copy(), groups, resamples=200)
    assert same["decision"] == "keep baseline"
    assert {entry["verdict"] for entry in same["metrics"].values()} == {"no difference"}
    with pytest.raises(ValueError):
        compare_variants(targets, baseline.iloc[::-1], baseline, groups, resamples=10)


def test_safe_set_bounds_use_the_lowest_risk_images():
    observed = np.r_[np.zeros(50, int), np.ones(150, int)]
    p_bad = np.r_[np.linspace(0, 0.1, 50), np.linspace(0.5, 1, 150)]
    bounds = safe_set_bounds(observed, p_bad, sizes=(50, 100, 500))
    assert bounds["50"]["bad_rate"] == 0.0
    assert bounds["50"]["upper_bound"] == pytest.approx(1 - 0.05 ** (1 / 50))
    assert bounds["100"]["bad_rate"] == 0.5
    assert "500" not in bounds


def test_flip_kind_uses_its_own_group_and_settings():
    flip = SecondOpinionSettings.from_configuration("flip")
    assert flip.horizontal_flip and flip.group == "flip_opinion" and flip.image_size == 640
    names = second_opinion_column_names(flip)
    assert all(name.startswith("flip_opinion__") for name in names)
    box = np.array([[100, 100, 200, 200]], float)
    features = image_second_opinion_features(
        box, [CAR], np.array([[500, 100, 600, 200]], float), [CAR], [0.9], flip
    )
    assert features["flip_opinion__unmatched_count_c50"] == 1
    assert set(features) == set(names)
    with pytest.raises(ValueError):
        SecondOpinionSettings.from_configuration("rotate")


def test_boxes_from_a_mirrored_image_map_back(tmp_path):
    from PIL import Image

    from alce.detectors.infer import flipped_bgr_image, unflip_boxes

    boxes = np.array([[10.0, 5.0, 40.0, 25.0], [0.0, 0.0, 100.0, 50.0]])
    mirrored = np.array([[60.0, 5.0, 90.0, 25.0], [0.0, 0.0, 100.0, 50.0]])
    np.testing.assert_allclose(unflip_boxes(mirrored, 100), boxes)
    np.testing.assert_allclose(unflip_boxes(unflip_boxes(boxes, 100), 100), boxes)
    pixels = np.zeros((4, 6, 3), np.uint8)
    pixels[:, 0] = [255, 0, 0]  # red left column
    Image.fromarray(pixels).save(tmp_path / "image.png")
    flipped = flipped_bgr_image(tmp_path / "image.png")
    assert flipped.shape == (4, 6, 3) and flipped.flags["C_CONTIGUOUS"]
    assert (flipped[:, -1] == [0, 0, 255]).all()  # now the right column, in BGR order
    assert (flipped[:, 0] == 0).all()
