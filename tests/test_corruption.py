"""Controlled corruption of pre-labels and the retake test sets."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from alce.data.schema import CLASS_ID_BY_NAME
from alce.evaluation.controlled_sets import (
    SelectionParameters,
    build_corrupted_targets,
    select_controlled_images,
)
from alce.matching.iou import pairwise_iou
from alce.matching.taxonomy import MatchingParameters, SevereErrorParameters
from alce.simulator.corruption import (
    CORRUPTION_KINDS,
    CorruptionParameters,
    build_corrupted_predictions,
    corrupt_image,
    plan_image,
    variant_table,
)
from alce.simulator.cost import load_cost_profile

CAR = CLASS_ID_BY_NAME["car"]
TRUCK = CLASS_ID_BY_NAME["truck"]
BUS = CLASS_ID_BY_NAME["bus"]
PEDESTRIAN = CLASS_ID_BY_NAME["pedestrian"]
SEVERE = SevereErrorParameters.from_configuration()
PARAMETERS = CorruptionParameters.from_configuration()
WIDTH, HEIGHT = 1280.0, 720.0
LEVELS = [round(0.1 * step, 1) for step in range(11)]


def scene(count: int = 20, pedestrians: int = 4):
    boxes = np.array(
        [[60.0 * (i % 20), 80.0 * (i // 20), 60.0 * (i % 20) + 50, 80.0 * (i // 20) + 60]
         for i in range(count)]
    )  # fmt: skip
    classes = np.array([PEDESTRIAN] * pedestrians + [CAR] * (count - pedestrians))
    return boxes, classes, np.full(count, 0.8)


def corrupt(kind, level, image_id="image-a", count=20):
    boxes, classes, confidences = scene(count)
    plan = plan_image(image_id, boxes, classes, WIDTH, HEIGHT, PARAMETERS, SEVERE)
    return corrupt_image(plan, boxes, classes, confidences, kind, level, WIDTH, HEIGHT, PARAMETERS)


@pytest.mark.parametrize("kind", CORRUPTION_KINDS)
def test_level_zero_leaves_the_source_unchanged(kind):
    boxes, classes, confidences = scene()
    corrupted = corrupt(kind, 0.0)
    np.testing.assert_array_equal(corrupted[0], boxes)
    np.testing.assert_array_equal(corrupted[1], classes)
    np.testing.assert_array_equal(corrupted[2], confidences)


def test_dropped_boxes_are_nested_across_levels():
    previous = None
    for level in LEVELS:
        kept = {tuple(box) for box in corrupt("drop", level)[0]}
        assert len(kept) == 20 - int(np.floor(level * 20 + 0.5))
        if previous is not None:
            assert kept <= previous
        previous = kept


def test_corruption_is_deterministic_per_image_and_differs_between_images():
    first, again = corrupt("drop", 0.5), corrupt("drop", 0.5)
    np.testing.assert_array_equal(first[0], again[0])
    other = corrupt("drop", 0.5, image_id="image-b")
    assert {tuple(b) for b in first[0]} != {tuple(b) for b in other[0]}


def test_shift_reaches_the_target_iou_inside_the_image():
    boxes, _, _ = scene()
    shifted = corrupt("shift", 1.0)[0]
    iou = np.diag(pairwise_iou(shifted, boxes))
    np.testing.assert_allclose(iou, PARAMETERS.shift_target_iou, atol=1e-9)
    assert (shifted[:, [0, 1]] >= 0).all() and (shifted[:, 2] <= WIDTH).all()
    assert (shifted[:, 3] <= HEIGHT).all()


def test_relabel_similar_stays_in_the_group_and_skips_pedestrians():
    _, classes, _ = scene()
    relabelled = corrupt("relabel_similar", 1.0)[1]
    assert (relabelled[:4] == PEDESTRIAN).all()
    assert set(relabelled[4:]) <= {TRUCK, BUS}
    other = corrupt("relabel_other", 1.0)[1]
    assert (other != classes).all()
    assert not set(other[4:]) & {CAR, TRUCK, BUS}


def test_spawn_adds_boxes_that_overlap_no_source_box():
    boxes, _, _ = scene()
    spawned = corrupt("spawn", 0.5)[0]
    assert len(spawned) == 30
    extra = spawned[20:]
    assert pairwise_iou(extra, boxes).max() <= PARAMETERS.spawn_maximum_iou


def test_empty_source_gets_spurious_boxes_only_from_spawn():
    plan = plan_image("empty", np.zeros((0, 4)), np.zeros(0, int), WIDTH, HEIGHT, PARAMETERS,
                      SEVERE)  # fmt: skip
    for kind in ("drop", "shift", "relabel_other"):
        boxes, _, _ = corrupt_image(plan, np.zeros((0, 4)), [], [], kind, 1.0, WIDTH, HEIGHT,
                                    PARAMETERS)  # fmt: skip
        assert len(boxes) == 0
    boxes, _, _ = corrupt_image(plan, np.zeros((0, 4)), [], [], "spawn", 1.0, WIDTH, HEIGHT,
                                PARAMETERS)  # fmt: skip
    assert len(boxes) == 1


def corruption_curves(kinds):
    boxes, classes, _ = scene()
    ground_truth = pd.DataFrame(boxes, columns=["x1", "y1", "x2", "y2"]).assign(
        image_id="image-a", class_id=classes
    )
    sizes = pd.DataFrame({"image_id": ["image-a"], "width": [WIDTH], "height": [HEIGHT]})
    corrupted = build_corrupted_predictions(ground_truth, sizes, kinds, LEVELS, PARAMETERS, SEVERE)
    variants = variant_table(["image-a"], kinds, LEVELS)
    return build_corrupted_targets(
        corrupted, variants, ground_truth, MatchingParameters.from_configuration(),
        load_cost_profile(),
    )  # fmt: skip


def test_effort_follows_the_damage_and_similar_relabel_stays_low():
    targets = corruption_curves(list(CORRUPTION_KINDS))
    assert len(targets) == len(CORRUPTION_KINDS) * len(LEVELS)
    for kind, curve in targets.groupby("corruption_kind"):
        curve = curve.sort_values("corruption_level")
        effort = curve["effort"].to_numpy()
        assert effort[0] == 0.0, kind
        assert (np.diff(effort) >= -1e-9).all(), kind  # never falls as damage grows
        if kind == "relabel_similar":
            assert effort.max() < 0.2 and (curve["effort_level"] == "Low").all()
            assert (curve["n_severe"] == 0).all()
        else:
            rho = spearmanr(curve["corruption_level"], effort).statistic
            assert rho >= 0.9, (kind, rho)
    dropped = targets[targets["corruption_kind"] == "drop"].sort_values("corruption_level")
    assert dropped["effort"].iloc[-1] == pytest.approx(1.0)


def test_selection_spreads_good_images_over_object_counts():
    rows = []
    for index in range(90):
        rows.append({"image_id": f"g{index}", "f1_50": 0.95, "n_gt": index + 1, "n_pred": 1,
                     "effort": 0.0, "effort_level": "Low"})  # fmt: skip
    for index in range(30):
        rows.append({"image_id": f"b{index}", "f1_50": 0.2, "n_gt": 5, "n_pred": 1,
                     "effort": 0.8, "effort_level": "High"})  # fmt: skip
    rows.append({"image_id": "mid", "f1_50": 0.6, "n_gt": 5, "n_pred": 5, "effort": 0.3,
                 "effort_level": "Medium"})  # fmt: skip
    targets = pd.DataFrame(rows)
    manifest = targets[["image_id"]].assign(width=1280, height=720, weather="clear",
                                            time_of_day="night", scene="city street")  # fmt: skip
    selected = select_controlled_images(
        targets, manifest, SelectionParameters(images_per_set=9, object_count_strata=3)
    )
    good = selected[selected["controlled_set"] == "good"]
    bad = selected[selected["controlled_set"] == "bad"]
    assert len(good) == 9 and len(bad) == 9 and "mid" not in set(selected["image_id"])
    assert sorted(np.digitize(good["n_gt"], [30.5, 60.5]).tolist()) == [0] * 3 + [1] * 3 + [2] * 3
    assert (bad["time_of_day"] == "night").all()
