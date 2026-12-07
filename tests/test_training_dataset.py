"""P4-T1: F_box, heatmap, Student training samples and batches."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alce.features.box_tokens import BOX_FEATURE_NAMES, ImageBoxes, compute_box_features
from alce.features.heatmap import HEATMAP_CHANNEL_NAMES, compute_heatmap
from alce.features.image_statistics import IMAGE_STATISTICS_FEATURE_NAMES
from alce.train.augment import AugmentationSettings
from alce.train.dataset import (
    ImageRecord,
    SampleSettings,
    StatisticsNormalizer,
    StudentDataset,
    build_sample,
    teacher_soft_labels,
)
from test_augment import COEFFICIENTS, GROUND_TRUTH, PARAMETERS, boxes_from_pixels, make_image

SETTINGS = SampleSettings(
    tau_pre=0.25, maximum_boxes=100, matching=PARAMETERS, time_cost=COEFFICIENTS
)
FEATURE_SHAPES = {
    "yolo_p3": (128, 48, 80),
    "yolo_p4": (256, 24, 40),
    "yolo_p5": (512, 12, 20),
    "dino": (881, 384),
}
NORMALIZER = StatisticsNormalizer(
    np.zeros(len(IMAGE_STATISTICS_FEATURE_NAMES)), np.ones(len(IMAGE_STATISTICS_FEATURE_NAMES))
)


def fake_features(_image_id):
    return {name: np.zeros(shape, np.float16) for name, shape in FEATURE_SHAPES.items()}


def make_record(teacher_lines=()) -> ImageRecord:
    prelabels = boxes_from_pixels(GROUND_TRUTH[:2])  # the truck is missed
    prelabels.box_ids = np.array([3, 7])
    other_o2o = boxes_from_pixels([(400, 50, 450, 100, "car"), (10, 10, 40, 40, None)])
    other_o2o.confidence[:] = [0.2, 0.3]
    o2m = boxes_from_pixels([*GROUND_TRUTH[:3]])
    record = ImageRecord(make_image(), prelabels, other_o2o, o2m, np.zeros(20))
    record.teacher = teacher_soft_labels(teacher_lines, prelabels.box_ids)
    return record


def teacher_line(verdicts, occlusion="partial", valid=True):
    return {
        "image_id": "image",
        "sample_idx": 0,
        "valid_json": valid,
        "verdict": {
            "boxes": [
                {"mark": mark, "verdict": verdict, "new_class": None}
                for mark, verdict in enumerate(verdicts, start=1)
            ],
            "missed_per_cell": [[0, 0, 0], [0, 0, 1], [0, 0, 2]],
            "occlusion_level": occlusion,
            "scene_difficulty": "easy",
            "lighting": "good",
        },
    }


# ---- F_box + heatmap -------------------------------------------------------------------------


def test_box_features_values():
    prelabels = boxes_from_pixels(GROUND_TRUTH[:3])
    prelabels.confidence[:] = [0.9, 0.5, 0.7]
    o2m = boxes_from_pixels(GROUND_TRUTH[:1])
    features = compute_box_features(prelabels, o2m)
    assert features.shape == (3, len(BOX_FEATURE_NAMES)) and len(BOX_FEATURE_NAMES) == 24
    column = {name: index for index, name in enumerate(BOX_FEATURE_NAMES)}
    assert features[:, column["confidence_rank"]].tolist() == [0.0, 1.0, 0.5]
    assert features[0, column["class_car"]] == 1 and features[1, column["class_pedestrian"]] == 1
    assert features[0, column["best_o2m_iou"]] == pytest.approx(1.0)
    assert features[0, column["best_o2m_same_class"]] == 1
    assert features[1, column["best_o2m_iou"]] == 0.0
    assert compute_box_features(ImageBoxes.empty(), o2m).shape == (0, 24)


def test_heatmap_channels_follow_the_letterbox():
    prelabels = boxes_from_pixels([(0, 0, 160, 160, "car")])  # top-left corner of the image
    heatmap = compute_heatmap(prelabels, ImageBoxes.empty(), ImageBoxes.empty())
    assert (
        heatmap.shape == (len(HEATMAP_CHANNEL_NAMES), 48, 80) and len(HEATMAP_CHANNEL_NAMES) == 12
    )
    coverage = heatmap[0]
    # 160 px of the image = 80 input px = 10 cells; the image starts 12 px (1.5 cells) down
    assert coverage[1:11, 0:10].all() and not coverage[0].any() and not coverage[12:].any()
    assert heatmap[6].sum() == coverage.sum() and heatmap[5].sum() == 0  # vehicle, not person


def test_heatmap_marks_only_uncovered_o2m_candidates():
    prelabel = boxes_from_pixels([(100, 100, 300, 300, "car")])
    o2m = boxes_from_pixels([(100, 100, 300, 300, "car"), (800, 300, 900, 500, "pedestrian")])
    o2m.confidence[:] = [0.9, 0.6]
    heatmap = compute_heatmap(prelabel, ImageBoxes.empty(), o2m)
    unmatched, person = heatmap[10], heatmap[11]
    assert unmatched.max() == pytest.approx(0.6) and person.max() == pytest.approx(0.6)
    assert unmatched[:, :25].sum() == 0  # the covered car (left of x = 300 px) is absent


# ---- teacher soft labels ---------------------------------------------------------------------


def test_teacher_soft_labels_average_valid_samples_and_map_marks():
    lines = [
        teacher_line(["correct", "false_positive"]),
        teacher_line(["correct", "correct"], occlusion="heavy"),
        teacher_line(["duplicate", "duplicate"], valid=False),
    ]
    soft = teacher_soft_labels(lines, prelabel_box_ids=[7, 3])  # mark 1 = box 3 (box_id order)
    np.testing.assert_allclose(soft.box_verdicts[3], [1, 0, 0, 0, 0])
    np.testing.assert_allclose(soft.box_verdicts[7], [0.5, 0, 0, 0, 0.5])
    np.testing.assert_allclose(soft.attributes["occlusion_level"], [0, 0.5, 0.5])
    assert soft.missed_per_cell[2, 2] == 2.0
    assert teacher_soft_labels([lines[2]], [3, 7]) is None


# ---- samples ---------------------------------------------------------------------------------


def test_sample_targets_without_augmentation():
    sample = build_sample(
        make_record(), fake_features("image"), SETTINGS, NORMALIZER, None, np.random.default_rng(0)
    )
    assert sample["error_counts"].tolist() == [0, 1, 0, 0]  # fp, fn (truck), loc, cls
    assert sample["box_true_positive"].tolist() == [1, 1]
    assert sample["false_negative_classes"].tolist() == [3]  # truck
    assert sample["box_features"].shape == (2, 24) and sample["heatmap"].shape == (12, 48, 80)
    assert sample["image_statistics"].shape == (64,) and sample["dino"].dtype == np.float32
    assert not sample["augmented"] and "attributes" not in sample


def test_augmented_sample_drops_distillation_but_keeps_attributes():
    record = make_record([teacher_line(["correct", "correct"])])
    plain = build_sample(record, fake_features(""), SETTINGS, NORMALIZER, None, None)
    assert plain["distillation_weight"] == 1.0
    np.testing.assert_allclose(plain["box_verdict_distribution"][:, 0], [1, 1])
    always = AugmentationSettings(image_probability=1.0, delete_probability=1.0)
    augmented = build_sample(
        record, fake_features(""), SETTINGS, NORMALIZER, always, np.random.default_rng(0)
    )
    assert augmented["augmented"] and augmented["distillation_weight"] == 0.0
    assert augmented["error_counts"][1] >= 3  # every pre-label deleted
    assert "attributes" in augmented


def test_dataset_augmentation_changes_with_the_epoch():
    records = {"image": make_record()}
    settings = AugmentationSettings(image_probability=1.0, jitter_probability=1.0)
    dataset = StudentDataset(records, ["image"], fake_features, NORMALIZER, SETTINGS, settings)
    first = dataset[0]["box_geometry"]
    np.testing.assert_array_equal(first, dataset[0]["box_geometry"])  # same epoch: same sample
    dataset.set_epoch(1)
    assert not np.array_equal(first, dataset[0]["box_geometry"])


def test_normalizer_round_trip():
    names = list(IMAGE_STATISTICS_FEATURE_NAMES)
    table = pd.DataFrame(np.arange(3 * 64, dtype=float).reshape(3, 64), columns=names)
    table.insert(0, "image_id", ["a", "b", "c"])
    normalizer = StatisticsNormalizer.fit(table, ["a", "b", "c"])
    normalized = normalizer(table.loc[1, names].to_numpy(float))
    np.testing.assert_allclose(normalized, 0.0, atol=1e-6)
    again = StatisticsNormalizer.from_dict(json.loads(json.dumps(normalizer.to_dict())))
    np.testing.assert_allclose(again.mean, normalizer.mean)


# ---- batch -> Student -> loss ----------------------------------------------------------------


def test_batch_runs_through_student_and_loss():
    torch = pytest.importorskip("torch")
    from alce.model.losses import StudentLoss
    from alce.model.student import Student, StudentConfiguration
    from alce.train.dataset import collate_student_batch

    records = {
        "image": make_record([teacher_line(["correct", "loose_box"])]),
        "empty": make_record(),
        "other": make_record(),
    }
    for image_id, record in records.items():
        record.image = dataclasses.replace(record.image, image_id=image_id)
    records["empty"].prelabels = ImageBoxes.empty()  # an image without pre-labels
    dataset = StudentDataset(
        records,
        list(records),
        fake_features,
        NORMALIZER,
        SETTINGS,
        AugmentationSettings(image_probability=0.5),
    )
    inputs, targets, image_ids = collate_student_batch([dataset[index] for index in range(3)])
    assert image_ids == ["image", "empty", "other"]
    assert inputs["box_padding_mask"][1].all() and targets.attribute_mask.tolist() == [1, 0, 0]
    torch.manual_seed(0)
    model = Student(StudentConfiguration.from_configuration())
    result = StudentLoss.from_configuration("train_stage1")(model(**inputs), targets)
    assert torch.isfinite(result.total)
    result.total.backward()
    assert {"false_negative_queries", "attributes", "per_box"} <= set(result.terms)


# ---- real data -------------------------------------------------------------------------------


@pytest.mark.slow
def test_samples_reproduce_targets_and_statistics_on_real_data():
    from alce.configuration import resolve_path
    from alce.data.bdd_labels import load_bdd_labels

    outputs = Path("outputs")
    paths = [outputs / name for name in ("yolo_preds.parquet", "targets.parquet")]
    statistics_path = outputs / "image_statistics.parquet"
    labels_path = resolve_path("bdd_labels")
    if not all(path.is_file() for path in [*paths, statistics_path, labels_path]):
        pytest.skip("needs yolo_preds, targets, image_statistics and BDD labels")
    from alce.train.dataset import load_image_records

    targets = pd.read_parquet(paths[1]).set_index("image_id")
    statistics = pd.read_parquet(statistics_path)
    image_ids = sorted(targets.index)[:300]
    records = load_image_records(
        pd.read_parquet(paths[0]), load_bdd_labels(labels_path), statistics, image_ids
    )
    names = list(IMAGE_STATISTICS_FEATURE_NAMES)
    scale = 1000.0  # keeps every raw statistic inside the +-10 clip
    scaled = StatisticsNormalizer(np.zeros(64), np.full(64, scale))
    settings = SampleSettings.from_configuration()
    cached = statistics.set_index("image_id")
    for image_id in image_ids:
        sample = build_sample(records[image_id], fake_features(""), settings, scaled, None, None)
        row = targets.loc[image_id]
        assert sample["error_counts"].tolist() == [row.fp, row.fn, row.n_loc, row.n_cls]
        assert sample["quality"] == pytest.approx(row.q_proxy, abs=1e-6)
        assert len(sample["false_negative_boxes"]) == row.fn
        np.testing.assert_allclose(
            sample["image_statistics"] * scale,
            cached.loc[image_id, names].to_numpy(float),
            rtol=1e-5,
            atol=1e-3,
        )
