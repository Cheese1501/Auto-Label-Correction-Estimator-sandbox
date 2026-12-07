"""P4-T4: stage 1 training loop, variants, metrics, checkpoints and resume."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from alce.features.box_tokens import ImageBoxes  # noqa: E402
from alce.train.augment import AugmentationSettings  # noqa: E402
from alce.train.dataset import StudentDataset, find_feature_stores  # noqa: E402
from alce.train.stage1 import (  # noqa: E402
    BEST_MODEL_NAME,
    LAST_CHECKPOINT_NAME,
    METRICS_FILE_NAME,
    PREDICTIONS_FILE_NAME,
    Stage1Settings,
    learning_rate_factor,
    stage1_metrics,
    train_stage1,
)
from test_training_dataset import NORMALIZER, SETTINGS, fake_features, make_record  # noqa: E402

# ---- settings --------------------------------------------------------------------------------


def test_variants_switch_loss_terms_and_augmentation():
    a1 = Stage1Settings.from_configuration("A1")
    assert a1.loss_weights.time > 0 and a1.loss_weights.quality > 0
    assert a1.loss_weights.per_box == 0 and a1.loss_weights.false_negative_queries == 0
    assert a1.augmentation is None
    a2 = Stage1Settings.from_configuration("A2")
    assert a2.loss_weights.per_box > 0 and a2.loss_weights.attributes == 0
    a3 = Stage1Settings.from_configuration("A3")
    assert a3.loss_weights.false_negative_queries > 0 and a3.augmentation is None
    a4 = Stage1Settings.from_configuration("A4")
    assert a4.loss_weights == a3.loss_weights
    assert isinstance(a4.augmentation, AugmentationSettings)
    assert a4.to_parameters()["augmentation"] is True
    with pytest.raises(KeyError, match="unknown variant"):
        Stage1Settings.from_configuration("A9")


def test_learning_rate_warms_up_then_decays_to_zero():
    factors = [learning_rate_factor(step, 10, 100) for step in range(100)]
    assert factors[0] == pytest.approx(0.1) and factors[9] == pytest.approx(1.0)
    assert all(later <= earlier for earlier, later in zip(factors[10:], factors[11:], strict=False))
    assert learning_rate_factor(100, 10, 100) == pytest.approx(0.0)


# ---- metrics ---------------------------------------------------------------------------------


def prediction_frame():
    frame = pd.DataFrame(
        {
            "q_proxy": [0.1, 0.5, 0.9],
            "q_hat": [0.2, 0.4, 0.8],
            "t_proxy": [100.0, 200.0, 300.0],
            "t50": [110.0, 190.0, 330.0],
            "t90": [150.0, 180.0, 400.0],
            "time_of_day_class": [0, 1, -1],
            "time_of_day_predicted_class": [0, 0, 2],
        }
    )
    for name in ("n_fp", "n_fn", "n_loc", "n_cls"):
        frame[name] = [1.0, 2.0, 3.0]
        frame[f"{name}_hat"] = [1.5, 2.0, 3.0]
    for name in ("weather", "scene"):
        frame[f"{name}_class"] = [0, 0, 0]
        frame[f"{name}_predicted_class"] = [0, 0, 0]
    return frame


def test_stage1_metrics_values():
    metrics = stage1_metrics(prediction_frame())
    assert metrics["q_proxy_spearman"] == pytest.approx(1.0)
    assert metrics["q_proxy_mae"] == pytest.approx(0.1)
    assert metrics["t_proxy_mae"] == pytest.approx(50.0 / 3)
    assert metrics["t_proxy_p90_coverage"] == pytest.approx(2 / 3)  # 200 s > t90 180 s
    assert metrics["n_fp_mae"] == pytest.approx(0.5 / 3)
    assert metrics["time_of_day_accuracy"] == pytest.approx(0.5)  # undefined image skipped
    assert metrics["mean_spearman"] == pytest.approx(1.0)


# ---- feature store discovery -----------------------------------------------------------------


def test_find_feature_stores_does_not_enter_stores(tmp_path):
    first = tmp_path / "datasets" / "owner" / "shard1" / "cache" / "features_shard1of2.zarr"
    (first / "yolo_p3" / "features_shard9of9.zarr").mkdir(parents=True)  # inside: ignored
    second = tmp_path / "notebooks" / "features_shard2of2.zarr"
    second.mkdir(parents=True)
    too_deep = tmp_path / "a" / "b" / "c" / "d" / "e" / "f" / "g" / "features_shard3of3.zarr"
    too_deep.mkdir(parents=True)
    assert find_feature_stores([tmp_path]) == sorted([first, second])
    assert find_feature_stores([second]) == [second]


# ---- training loop ---------------------------------------------------------------------------


def make_datasets():
    records = {}
    for index in range(4):
        record = make_record()
        image_id = f"image{index}"
        record.image = dataclasses.replace(record.image, image_id=image_id)
        if index % 2:
            record.prelabels = ImageBoxes.empty()  # every object missed: low Q, long time
        records[image_id] = record
    training = StudentDataset(
        records, ["image0", "image1", "image2"], fake_features, NORMALIZER, SETTINGS, None
    )
    validation = StudentDataset(records, ["image2", "image3"], fake_features, NORMALIZER, SETTINGS)
    return training, validation


def tiny_settings(epochs: int) -> Stage1Settings:
    settings = Stage1Settings.from_configuration("A3")
    return dataclasses.replace(
        settings, epochs=epochs, batch_size=2, data_loader_workers=0, mixed_precision=False
    )


def test_training_writes_outputs_and_resumes(tmp_path):
    training, validation = make_datasets()
    metadata = {"splits_sha256": "test", "statistics_normalizer": NORMALIZER.to_dict()}
    first = train_stage1(
        training, validation, tiny_settings(2), tmp_path / "run", metadata, device="cpu"
    )
    assert first.finished and first.epochs_done == 2 and len(first.history) == 2
    for name in (BEST_MODEL_NAME, LAST_CHECKPOINT_NAME, METRICS_FILE_NAME, PREDICTIONS_FILE_NAME):
        assert (tmp_path / "run" / name).is_file()
    assert np.isfinite(first.history[-1]["training_loss"])
    record = json.loads((tmp_path / "run" / METRICS_FILE_NAME).read_text(encoding="utf-8"))
    assert record["variant"] == "A3" and record["splits_sha256"] == "test"
    predictions = pd.read_parquet(tmp_path / "run" / PREDICTIONS_FILE_NAME)
    assert predictions["image_id"].tolist() == ["image2", "image3"]

    import torch

    best = torch.load(tmp_path / "run" / BEST_MODEL_NAME, weights_only=False)
    assert best["statistics_normalizer"] == NORMALIZER.to_dict()
    assert best["student_configuration"]["model_dimension"] == 256

    # resume in a new directory: only the missing third epoch runs, history carries over
    resumed = train_stage1(
        training,
        validation,
        tiny_settings(3),
        tmp_path / "resumed",
        metadata,
        device="cpu",
        resume_from=tmp_path / "run",
    )
    assert resumed.epochs_done == 3 and [row["epoch"] for row in resumed.history] == [0, 1, 2]
    assert (tmp_path / "resumed" / BEST_MODEL_NAME).is_file()


def test_time_limit_stops_between_epochs(tmp_path):
    training, validation = make_datasets()
    report = train_stage1(
        training,
        validation,
        tiny_settings(3),
        tmp_path,
        {},
        device="cpu",
        time_limit_seconds=0.0,
    )
    assert not report.finished and report.epochs_done == 0


def test_resume_refuses_another_variant(tmp_path):
    training, validation = make_datasets()
    train_stage1(training, validation, tiny_settings(1), tmp_path, {}, device="cpu")
    other = dataclasses.replace(tiny_settings(2), variant="A4")
    with pytest.raises(ValueError, match="variant"):
        train_stage1(
            training, validation, other, tmp_path / "other", {}, device="cpu", resume_from=tmp_path
        )
