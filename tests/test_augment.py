"""P4-T1: label augmentation and target recomputation (PROJECT_PLAN §11 test_augment)."""

import numpy as np
import pytest

from alce.data.bdd_labels import BDDImage, GroundTruthBox
from alce.data.matching import MatchingParameters
from alce.data.targets import TimeCostCoefficients
from alce.features.box_tokens import ImageBoxes
from alce.train.augment import (
    AUGMENTED_BOX_ID,
    AugmentationSettings,
    augment_boxes,
    change_classes,
    compute_targets,
    delete_boxes,
    jitter_boxes,
    promote_candidates,
)

PARAMETERS = MatchingParameters(0.5, 0.75, 10)
COEFFICIENTS = TimeCostCoefficients(10, 3, 6, 4, 25, 2, version="prior-test")

# three objects in pixels of the 1280x720 image + one tiny (ignored) object
GROUND_TRUTH = [
    (100, 100, 300, 300, "car"),
    (600, 200, 700, 500, "pedestrian"),
    (900, 400, 1200, 600, "truck"),
    (50, 600, 55, 605, "car"),  # 5 px: ignore region
]


def make_image() -> BDDImage:
    boxes = tuple(
        GroundTruthBox(x1, y1, x2, y2, category, False, False, index)
        for index, (x1, y1, x2, y2, category) in enumerate(GROUND_TRUTH)
    )
    return BDDImage("image", "image.jpg", "daytime", "clear", "city street", boxes)


def boxes_from_pixels(rows, confidence=0.8) -> ImageBoxes:
    geometry = np.array(
        [
            [(x1 + x2) / 2 / 1280, (y1 + y2) / 2 / 720, (x2 - x1) / 1280, (y2 - y1) / 720]
            for x1, y1, x2, y2, _ in rows
        ]
    ).reshape(-1, 4)
    count = len(rows)
    return ImageBoxes(
        geometry,
        np.full(count, confidence),
        np.full(count, 0.5),
        np.full(count, 0.3),
        np.array([row[4] for row in rows], dtype=object),
        np.arange(count, dtype=np.int64),
    )


def targets_of(boxes: ImageBoxes):
    return compute_targets(boxes, make_image(), PARAMETERS, COEFFICIENTS)


PERFECT = boxes_from_pixels(GROUND_TRUTH[:3])


def test_perfect_prelabels():
    targets = targets_of(PERFECT)
    assert (targets.tp, targets.fp, targets.fn, targets.n_loc, targets.n_cls) == (3, 0, 0, 0, 0)
    assert targets.q_proxy == 1.0
    assert targets.t_proxy == pytest.approx(10 + 2 * 3)
    assert targets.box_is_true_positive.all()


def test_deleting_one_tp_adds_one_fn():
    before = targets_of(PERFECT)
    after = targets_of(delete_boxes(PERFECT, np.array([False, True, False])))
    assert after.fn == before.fn + 1 and after.tp == before.tp - 1
    assert after.false_negative_boxes.shape == (1, 4)
    np.testing.assert_allclose(after.false_negative_boxes[0], PERFECT.geometry[1], atol=1e-9)
    assert after.false_negative_classes.tolist() == [0]  # pedestrian


def test_jitter_makes_loc_or_turns_tp_into_fp_and_fn():
    random = np.random.default_rng(0)
    before = targets_of(PERFECT)
    for _ in range(30):
        jittered = jitter_boxes(PERFECT, np.array([True, False, False]), 0.4, random)
        after = targets_of(jittered)
        became_loc = after.n_loc == before.n_loc + 1 and after.tp == before.tp
        became_miss = (after.tp, after.fp, after.fn) == (
            before.tp - 1,
            before.fp + 1,
            before.fn + 1,
        )
        unchanged = after.n_loc == before.n_loc and after.tp == before.tp  # tiny noise
        assert became_loc or became_miss or unchanged
        assert jittered.box_ids[0] == AUGMENTED_BOX_ID and jittered.box_ids[1] == 1


def test_class_change_adds_one_cls_error():
    changed = change_classes(PERFECT, np.array([False, False, True]), np.random.default_rng(0))
    assert changed.classes[2] != "truck" and changed.classes[2] != "rider"
    targets = targets_of(changed)
    assert (targets.tp, targets.n_cls) == (3, 1)
    assert targets.box_class_swapped.tolist() == [False, False, True]


def test_promoting_candidates():
    candidates = boxes_from_pixels([(400, 50, 450, 100, "car"), (600, 200, 700, 500, "pedestrian")])
    candidates.confidence[:] = [0.2, 0.15]
    random = np.random.default_rng(0)
    missing_pedestrian = delete_boxes(PERFECT, np.array([False, True, False]))
    prelabels, remaining = promote_candidates(missing_pedestrian, candidates, 2, 0.1, random)
    assert len(prelabels) == 4 and len(remaining) == 0
    targets = targets_of(prelabels)
    # the far car is a new FP; the pedestrian candidate fixes the missing object
    assert (targets.tp, targets.fp, targets.fn) == (3, 1, 0)
    unmappable = boxes_from_pixels([(400, 50, 450, 100, None)])
    unchanged, _ = promote_candidates(PERFECT, unmappable, 2, 0.1, random)
    assert len(unchanged) == 3


def test_box_on_ignored_object_is_neither_tp_nor_fp():
    with_tiny = boxes_from_pixels([*GROUND_TRUTH[:3], (49, 599, 56, 606, "car")])
    targets = targets_of(with_tiny)
    assert targets.box_labels[-1] == "ignore"
    assert (targets.tp, targets.fp, targets.fn) == (3, 0, 0)


def test_augment_boxes_is_seeded_and_can_be_switched_off():
    settings = AugmentationSettings(image_probability=1.0, delete_probability=0.5)
    first = augment_boxes(PERFECT, ImageBoxes.empty(), settings, np.random.default_rng(3))
    second = augment_boxes(PERFECT, ImageBoxes.empty(), settings, np.random.default_rng(3))
    np.testing.assert_array_equal(first.prelabels.geometry, second.prelabels.geometry)
    never = AugmentationSettings(image_probability=0.0)
    kept = augment_boxes(PERFECT, ImageBoxes.empty(), never, np.random.default_rng(3))
    assert not kept.changed and kept.prelabels is PERFECT


def test_settings_reject_unknown_keys():
    assert AugmentationSettings.from_mapping({"delete_probability": 0.2}).delete_probability == 0.2
    with pytest.raises(KeyError):
        AugmentationSettings.from_mapping({"delete_probabilty": 0.2})
