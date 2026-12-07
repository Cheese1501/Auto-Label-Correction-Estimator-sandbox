"""Stage 1 training of the Student on the proxy targets (PROJECT_PLAN §9 P4-T4, §10).

Fit on stage1_ids, select the best epoch and report on stage1_val_ids (the internal
validation split, never pilot_test / calib: I2, I3). The ablation ladder A1 -> A4 is a set of
overrides in configs/train_stage1.yaml `variants` (loss weights + label augmentation).

Long Kaggle runs survive interruptions: `checkpoint_last.pt` is written after every epoch
(model, optimizer, schedule, scaler, history), a run resumes from it, and a time limit stops
cleanly between epochs. The best epoch is kept as `model_best.pt` together with everything the
service needs to reproduce the inputs (Student configuration, statistics normaliser).
"""

from __future__ import annotations

import json
import math
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from alce.configuration import load_configuration
from alce.data.scene_attributes import SCENE_CATEGORY_VALUES
from alce.model.losses import LossSettings, LossWeights
from alce.model.student import ERROR_COUNT_NAMES
from alce.train.augment import AugmentationSettings

FORBIDDEN_FOR_FITTING = ("pilot_test_ids", "calib_ids", "stage1_val_ids")
LAST_CHECKPOINT_NAME = "checkpoint_last.pt"
BEST_MODEL_NAME = "model_best.pt"
METRICS_FILE_NAME = "metrics.json"
PREDICTIONS_FILE_NAME = "stage1_val_predictions.parquet"


# ---- settings --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Stage1Settings:
    variant: str
    seed: int
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    warmup_epochs: float
    gradient_clip_norm: float
    mixed_precision: bool
    data_loader_workers: int
    selection_metric: str
    loss_weights: LossWeights
    loss_settings: LossSettings
    augmentation: AugmentationSettings | None

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any], variant: str) -> Stage1Settings:
        variants = values.get("variants", {})
        if variant not in variants:
            raise KeyError(f"unknown variant {variant!r}; expected one of {sorted(variants)}")
        overrides = variants[variant] or {}
        loss_weights = {**values.get("loss_weights", {}), **overrides.get("loss_weights", {})}
        augmentation = (
            AugmentationSettings.from_mapping(values.get("augmentation", {}))
            if overrides.get("augmentation", False)
            else None
        )
        optimizer = values.get("optimizer", {})
        return cls(
            variant=variant,
            seed=int(values["seed"]),
            epochs=int(values["epochs"]),
            batch_size=int(values["batch_size"]),
            learning_rate=float(optimizer["learning_rate"]),
            weight_decay=float(optimizer.get("weight_decay", 0.01)),
            warmup_epochs=float(optimizer.get("warmup_epochs", 0)),
            gradient_clip_norm=float(optimizer.get("gradient_clip_norm", 0)),
            mixed_precision=bool(values.get("mixed_precision", False)),
            data_loader_workers=int(values.get("data_loader_workers", 0)),
            selection_metric=str(values.get("selection_metric", "mean_spearman")),
            loss_weights=LossWeights.from_mapping(loss_weights),
            loss_settings=LossSettings.from_mapping(values.get("loss", {})),
            augmentation=augmentation,
        )

    @classmethod
    def from_configuration(cls, variant: str, name: str = "train_stage1") -> Stage1Settings:
        return cls.from_mapping(load_configuration(name), variant)

    def to_parameters(self) -> dict[str, Any]:
        """Flat key -> value, for MLflow parameters and metrics.json."""
        parameters = {
            item.name: getattr(self, item.name)
            for item in fields(self)
            if item.name not in ("loss_weights", "loss_settings", "augmentation")
        }
        parameters.update({f"lambda_{k}": v for k, v in asdict(self.loss_weights).items()})
        parameters.update({f"loss_{k}": v for k, v in asdict(self.loss_settings).items()})
        parameters["augmentation"] = self.augmentation is not None
        if self.augmentation is not None:
            parameters.update(
                {f"augmentation_{k}": v for k, v in asdict(self.augmentation).items()}
            )
        return parameters


# ---- metrics ---------------------------------------------------------------------------------


def _spearman(true_values: np.ndarray, predicted_values: np.ndarray) -> float:
    if len(true_values) < 2 or np.ptp(true_values) == 0 or np.ptp(predicted_values) == 0:
        return float("nan")
    return float(spearmanr(true_values, predicted_values).statistic)


def stage1_metrics(predictions: pd.DataFrame) -> dict[str, float]:
    """Validation metrics from the per-image prediction table (columns of
    `prediction_table`). q / t metrics are the A0 ones, so the two compare directly."""
    metrics: dict[str, float] = {}
    for target, predicted in (("q_proxy", "q_hat"), ("t_proxy", "t50")):
        true_values = predictions[target].to_numpy(np.float64)
        predicted_values = predictions[predicted].to_numpy(np.float64)
        metrics[f"{target}_spearman"] = _spearman(true_values, predicted_values)
        metrics[f"{target}_mae"] = float(np.abs(true_values - predicted_values).mean())
    metrics["t_proxy_p90_coverage"] = float((predictions["t_proxy"] <= predictions["t90"]).mean())
    for name in ERROR_COUNT_NAMES:
        metrics[f"{name}_mae"] = float(
            (predictions[name] - predictions[f"{name}_hat"]).abs().mean()
        )
    for name in SCENE_CATEGORY_VALUES:
        defined = predictions[f"{name}_class"] >= 0
        metrics[f"{name}_accuracy"] = (
            float(
                (
                    predictions.loc[defined, f"{name}_class"]
                    == predictions.loc[defined, f"{name}_predicted_class"]
                ).mean()
            )
            if defined.any()
            else float("nan")
        )
    metrics["mean_spearman"] = float(
        np.nanmean([metrics["q_proxy_spearman"], metrics["t_proxy_spearman"]])
    )
    return metrics


def prediction_table(outputs: Mapping[str, Any], targets, image_ids: Sequence[str]) -> pd.DataFrame:
    """One batch of Student outputs + targets -> one row per image (numpy, CPU)."""
    from alce.model.student import summarize_predictions

    summary = {
        name: value.detach().float().cpu().numpy()
        for name, value in summarize_predictions(outputs).items()
    }
    counts = targets.error_counts.cpu().numpy()
    table = {
        "image_id": list(image_ids),
        "q_proxy": targets.quality.cpu().numpy(),
        "q_hat": summary["q_hat"],
        "t_proxy": np.expm1(targets.time_log1p.cpu().numpy()),
        "t50": summary["t50"],
        "t90": summary["t90"],
    }
    for index, name in enumerate(ERROR_COUNT_NAMES):
        table[name] = counts[:, index]
        table[f"{name}_hat"] = summary[f"{name}_hat"]
    table["p_fn_person"] = summary["p_fn_person"]
    for name in SCENE_CATEGORY_VALUES:
        table[f"{name}_class"] = targets.scene_classes[name].cpu().numpy()
        table[f"{name}_predicted_class"] = (
            outputs[f"{name}_logits"].detach().argmax(dim=-1).cpu().numpy()
        )
    return pd.DataFrame(table)


# ---- schedule + device helpers ---------------------------------------------------------------


def learning_rate_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Linear warm-up to 1, then cosine down to 0 at `total_steps`."""
    if warmup_steps and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def targets_to_device(targets, device):
    import torch

    def move(value):
        if isinstance(value, torch.Tensor):
            return value.to(device, non_blocking=True)
        if isinstance(value, dict):
            return {key: move(item) for key, item in value.items()}
        return value

    return replace(
        targets, **{item.name: move(getattr(targets, item.name)) for item in fields(targets)}
    )


# ---- data ------------------------------------------------------------------------------------


@dataclass
class Stage1Data:
    training_dataset: Any
    validation_dataset: Any
    normalizer: Any  # StatisticsNormalizer, fitted on the training images
    training_image_ids: list[str]
    validation_image_ids: list[str]
    images_without_features: int  # dropped (only with allow_partial_cache)


def build_stage1_data(
    yolo_predictions: pd.DataFrame,
    bdd_images: Sequence,
    image_statistics: pd.DataFrame,
    splits,
    read_features,
    cached_image_ids: set[str],
    settings: Stage1Settings,
    allow_partial_cache: bool = False,
) -> Stage1Data:
    """Datasets of stage1_ids (augmented per variant) and stage1_val_ids (never augmented).

    Every image of both splits must be in the feature cache, unless `allow_partial_cache`
    (local dry runs on a small cache), which keeps only the cached ones.
    """
    from alce.data.splits import assert_no_leak
    from alce.train.dataset import (
        SampleSettings,
        StatisticsNormalizer,
        StudentDataset,
        load_image_records,
    )

    training_ids = sorted(splits.stage1_ids)
    validation_ids = sorted(splits.stage1_val_ids)
    wanted = training_ids + validation_ids
    missing = [image_id for image_id in wanted if image_id not in cached_image_ids]
    if missing and not allow_partial_cache:
        raise KeyError(
            f"{len(missing)} of {len(wanted)} stage1 / stage1_val images are not in the feature "
            f"cache (e.g. {missing[:3]}): attach every features_shard<i>of<N>.zarr store"
        )
    training_ids = [image_id for image_id in training_ids if image_id in cached_image_ids]
    validation_ids = [image_id for image_id in validation_ids if image_id in cached_image_ids]
    if not training_ids or not validation_ids:
        raise ValueError("no cached training or validation image")
    assert_no_leak(training_ids, splits=splits, forbidden_split_names=FORBIDDEN_FOR_FITTING)

    records = load_image_records(
        yolo_predictions, bdd_images, image_statistics, training_ids + validation_ids
    )
    normalizer = StatisticsNormalizer.fit(image_statistics, training_ids)
    sample_settings = SampleSettings.from_configuration()
    training_dataset = StudentDataset(
        records,
        training_ids,
        read_features,
        normalizer,
        sample_settings,
        settings.augmentation,
        settings.seed,
    )
    validation_dataset = StudentDataset(
        records, validation_ids, read_features, normalizer, sample_settings, None, settings.seed
    )
    return Stage1Data(
        training_dataset,
        validation_dataset,
        normalizer,
        training_ids,
        validation_ids,
        len(missing),
    )


# ---- training --------------------------------------------------------------------------------


@dataclass
class Stage1Report:
    epochs_done: int
    finished: bool  # False = stopped by the time limit, resume from checkpoint_last.pt
    best_epoch: int
    best_metrics: dict[str, float]
    history: list[dict[str, float]]
    output_directory: Path


EpochCallback = Callable[[int, dict[str, float]], None]


def _write_atomically(save: Callable[[Path], None], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    save(temporary)
    temporary.replace(path)


def train_stage1(
    training_dataset,
    validation_dataset,
    settings: Stage1Settings,
    output_directory: Path,
    run_metadata: Mapping[str, Any],
    student_configuration=None,
    device: str = "cuda",
    resume_from: Path | None = None,
    time_limit_seconds: float | None = None,
    on_epoch_end: EpochCallback | None = None,
    progress: Callable[[str], None] = print,
) -> Stage1Report:
    """Train, validate after each epoch, keep the best epoch. `run_metadata` (splits sha256,
    versions, normaliser...) is stored in every model file and in metrics.json."""
    import torch
    from torch.utils.data import DataLoader

    from alce.model.losses import StudentLoss
    from alce.model.student import Student, StudentConfiguration
    from alce.train.dataset import collate_student_batch

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    use_amp = settings.mixed_precision and device.type == "cuda"
    torch.manual_seed(settings.seed)

    configuration = student_configuration or StudentConfiguration.from_configuration()
    model = Student(configuration).to(device)
    loss_function = StudentLoss(settings.loss_weights, settings.loss_settings)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    drop_last = len(training_dataset) >= settings.batch_size  # tiny dry runs keep one batch
    steps_per_epoch = (
        len(training_dataset) // settings.batch_size
        if drop_last
        else math.ceil(len(training_dataset) / settings.batch_size)
    )
    total_steps = steps_per_epoch * settings.epochs
    warmup_steps = round(settings.warmup_epochs * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_factor(step, warmup_steps, total_steps)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best_score, best_epoch = 0, -math.inf, -1
    best_metrics: dict[str, float] = {}
    history: list[dict[str, float]] = []
    if resume_from is not None:
        resume_path = Path(resume_from)
        if resume_path.is_dir():
            resume_path = resume_path / LAST_CHECKPOINT_NAME
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        if checkpoint["variant"] != settings.variant:
            raise ValueError(
                f"checkpoint is variant {checkpoint['variant']}, not {settings.variant}"
            )
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = checkpoint["epoch"] + 1
        best_score, best_epoch = checkpoint["best_score"], checkpoint["best_epoch"]
        best_metrics, history = checkpoint["best_metrics"], checkpoint["history"]
        progress(f"resumed from {resume_path.as_posix()} at epoch {start_epoch}")
        if resume_path.parent != output_directory:  # keep the best model of the earlier session
            for name in (BEST_MODEL_NAME, PREDICTIONS_FILE_NAME):
                source = resume_path.parent / name
                if source.is_file() and not (output_directory / name).is_file():
                    (output_directory / name).write_bytes(source.read_bytes())

    def loader(dataset, shuffle: bool, epoch: int) -> DataLoader:
        generator = torch.Generator().manual_seed(settings.seed * 1000 + epoch)
        return DataLoader(
            dataset,
            batch_size=settings.batch_size,
            shuffle=shuffle,
            drop_last=shuffle and drop_last,
            num_workers=settings.data_loader_workers,
            collate_fn=collate_student_batch,
            generator=generator,
            pin_memory=device.type == "cuda",
        )

    def forward(inputs):
        inputs = {name: value.to(device, non_blocking=True) for name, value in inputs.items()}
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(**inputs)
        return {name: value.float() for name, value in outputs.items()}

    started = time.monotonic()
    epoch_seconds = 0.0
    finished = True
    epochs_done = start_epoch
    for epoch in range(start_epoch, settings.epochs):
        elapsed = time.monotonic() - started
        if time_limit_seconds is not None and elapsed + 1.1 * epoch_seconds > time_limit_seconds:
            finished = False
            progress(f"time limit: stopping before epoch {epoch}; resume from checkpoint_last.pt")
            break
        epoch_started = time.monotonic()

        # train
        model.train()
        training_dataset.set_epoch(epoch)
        term_sums: dict[str, float] = {}
        loss_sum, batch_count, skipped = 0.0, 0, 0
        for inputs, targets, _ in loader(training_dataset, True, epoch):
            outputs = forward(inputs)
            result = loss_function(outputs, targets_to_device(targets, device))
            if not torch.isfinite(result.total):
                skipped += 1
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(result.total).backward()
            if settings.gradient_clip_norm:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings.gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            with warnings.catch_warnings():
                # fp16: the scaler skips the optimizer step on overflow (first steps mostly);
                # the schedule still advances, which torch reports as a wrong call order
                warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step")
                scheduler.step()
            loss_sum += float(result.total.detach())
            batch_count += 1
            for name, value in result.terms.items():
                term_sums[name] = term_sums.get(name, 0.0) + value

        # validate
        model.eval()
        tables, validation_loss, validation_batches = [], 0.0, 0
        with torch.no_grad():
            for inputs, targets, image_ids in loader(validation_dataset, False, epoch):
                outputs = forward(inputs)
                targets_on_device = targets_to_device(targets, device)
                validation_loss += float(loss_function(outputs, targets_on_device).total)
                validation_batches += 1
                tables.append(prediction_table(outputs, targets, image_ids))
        predictions = pd.concat(tables, ignore_index=True)
        metrics = stage1_metrics(predictions)
        metrics.update(
            {
                "epoch": epoch,
                "training_loss": loss_sum / max(1, batch_count),
                "validation_loss": validation_loss / max(1, validation_batches),
                "skipped_batches": skipped,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "seconds": time.monotonic() - epoch_started,
                **{
                    f"training_{name}": value / max(1, batch_count)
                    for name, value in term_sums.items()
                },
            }
        )
        history.append(metrics)
        epoch_seconds = metrics["seconds"]
        score = metrics[settings.selection_metric]
        improved = not math.isnan(score) and score > best_score
        if improved:
            best_score, best_epoch, best_metrics = score, epoch, metrics
            model_file = {
                "model_state": model.state_dict(),
                "student_configuration": asdict(configuration),
                "variant": settings.variant,
                "epoch": epoch,
                "metrics": metrics,
                "settings": settings.to_parameters(),
                **run_metadata,
            }
            _write_atomically(
                lambda path, content=model_file: torch.save(content, path),
                output_directory / BEST_MODEL_NAME,
            )
            _write_atomically(
                lambda path, table=predictions: table.to_parquet(path, index=False),
                output_directory / PREDICTIONS_FILE_NAME,
            )
        checkpoint = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "variant": settings.variant,
            "epoch": epoch,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "best_metrics": best_metrics,
            "history": history,
        }
        _write_atomically(
            lambda path, content=checkpoint: torch.save(content, path),
            output_directory / LAST_CHECKPOINT_NAME,
        )
        epochs_done = epoch + 1
        progress(
            f"epoch {epoch + 1}/{settings.epochs}  loss {metrics['training_loss']:.4f} / "
            f"val {metrics['validation_loss']:.4f}  q Spearman {metrics['q_proxy_spearman']:.3f}  "
            f"t Spearman {metrics['t_proxy_spearman']:.3f}  t MAE {metrics['t_proxy_mae']:.1f} s  "
            f"{metrics['seconds']:.0f} s" + ("  * best" if improved else "")
        )
        if on_epoch_end is not None:
            on_epoch_end(epoch, metrics)

    report = Stage1Report(
        epochs_done=epochs_done,
        finished=finished and epochs_done >= settings.epochs,
        best_epoch=best_epoch,
        best_metrics=best_metrics,
        history=history,
        output_directory=output_directory,
    )
    record = {
        "variant": settings.variant,
        "finished": report.finished,
        "epochs_done": epochs_done,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "history": history,
        "settings": settings.to_parameters(),
        **{key: value for key, value in run_metadata.items() if key != "statistics_normalizer"},
    }
    (output_directory / METRICS_FILE_NAME).write_text(
        json.dumps(record, indent=1, default=str), encoding="utf-8"
    )
    return report


# ---- summary ---------------------------------------------------------------------------------


def summarize_stage1(report: Stage1Report, a0_metrics: Mapping | None = None) -> str:
    """Best epoch on stage1_val next to A0 (outputs/a0/metrics.json), when given."""
    best = report.best_metrics
    state = "finished" if report.finished else "stopped by the time limit (resume)"
    lines = [
        f"stage 1: {report.epochs_done} epochs, {state}; best epoch {report.best_epoch + 1}",
        f"  {'':<10}{'Spearman':>10}{'MAE':>10}",
    ]
    for target in ("q_proxy", "t_proxy"):
        lines.append(
            f"  {target:<10}{best.get(f'{target}_spearman', float('nan')):>10.3f}"
            f"{best.get(f'{target}_mae', float('nan')):>10.3f}"
        )
        if a0_metrics and target in a0_metrics:
            lines.append(
                f"  {'  A0':<10}{a0_metrics[target]['spearman']:>10.3f}"
                f"{a0_metrics[target]['mae']:>10.3f}"
            )
    if best:
        lines.append(
            f"  t90 covers t_proxy on {100 * best['t_proxy_p90_coverage']:.1f}% of images; "
            + ", ".join(f"{name} MAE {best[f'{name}_mae']:.2f}" for name in ERROR_COUNT_NAMES)
        )
    return "\n".join(lines)
