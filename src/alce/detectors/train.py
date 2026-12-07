"""Fine-tune YOLO26s on detector_train, select on detector_val (PROJECT_PLAN §6.1).

The detector only ever sees detector_train / detector_val images: estimator, calibration and
test images are never written into the YOLO dataset.

Ultralytics finds a label by replacing "/images/" with "/labels/" in the image path, so the
export links (or copies) every image under <output>/images/<split>/ next to its label file.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from alce.data.schema import BDD_CLASSES

DETECTOR_SPLITS = ("detector_train", "detector_val")
YOLO_SPLIT_NAMES = {"detector_train": "train", "detector_val": "val"}


def yolo_label_lines(ground_truth: pd.DataFrame, width: int, height: int) -> list[str]:
    """class_id cx cy w h, normalized to 0-1 (boxes are already clipped)."""
    lines = []
    for row in ground_truth.itertuples():
        center_x = (row.x1 + row.x2) / 2 / width
        center_y = (row.y1 + row.y2) / 2 / height
        box_width = (row.x2 - row.x1) / width
        box_height = (row.y2 - row.y1) / height
        lines.append(
            f"{int(row.class_id)} {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}"
        )
    return lines


def _link_or_copy(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    try:
        os.symlink(source, destination)
    except OSError:
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)


def export_yolo_dataset(
    manifest: pd.DataFrame, ground_truth: pd.DataFrame, output_directory: Path
) -> Path:
    """Write images/, labels/ and data.yaml for detector_train / detector_val only."""
    output_directory = Path(output_directory)
    ground_truth_by_image = dict(tuple(ground_truth.groupby("image_id", sort=False)))
    empty = ground_truth.iloc[0:0]
    for split_name in DETECTOR_SPLITS:
        yolo_split = YOLO_SPLIT_NAMES[split_name]
        image_directory = output_directory / "images" / yolo_split
        label_directory = output_directory / "labels" / yolo_split
        image_directory.mkdir(parents=True, exist_ok=True)
        label_directory.mkdir(parents=True, exist_ok=True)
        rows = manifest[manifest["split"] == split_name]
        for row in rows.itertuples():
            source = Path(row.path)
            _link_or_copy(source, image_directory / source.name)
            lines = yolo_label_lines(
                ground_truth_by_image.get(row.image_id, empty), row.width, row.height
            )
            (label_directory / f"{source.stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
    data_file = output_directory / "data.yaml"
    data_file.write_text(
        yaml.safe_dump(
            {
                "path": str(output_directory.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": dict(enumerate(BDD_CLASSES)),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return data_file


@dataclass(frozen=True)
class DetectorTrainingSettings:
    image_size: int
    epochs: int
    batch_size: int
    seed: int
    patience: int
    workers: int
    project: str
    run_name: str
    cache_images: bool

    @classmethod
    def from_configuration(cls) -> DetectorTrainingSettings:
        from alce.configuration import load_configuration

        values = load_configuration("detector")["train"]
        return cls(
            image_size=int(values["image_size"]),
            epochs=int(values["epochs"]),
            batch_size=int(values["batch_size"]),
            seed=int(values["seed"]),
            patience=int(values["patience"]),
            workers=int(values["workers"]),
            project=str(values["project"]),
            run_name=str(values["run_name"]),
            cache_images=bool(values["cache_images"]),
        )


def device_count_of(device: str) -> int:
    """Number of GPUs in an Ultralytics device string ("0" -> 1, "0,1" -> 2, "cpu" -> 1)."""
    names = [name for name in str(device).split(",") if name.strip()]
    if not names or names[0].strip().lower() in {"cpu", "mps"}:
        return 1
    return len(names)


def train_detector(
    pretrained_weights: Path,
    data_file: Path,
    models_directory: Path,
    settings: DetectorTrainingSettings,
    device: str = "0",
    resume_from: Path | None = None,
    time_limit_hours: float | None = None,
) -> Path:
    """Fine-tune and return the best checkpoint. `resume_from` = a previous last.pt (Kaggle
    sessions end after 12 h); `time_limit_hours` stops training cleanly before that."""
    from ultralytics import YOLO

    if resume_from is not None:
        model = YOLO(str(resume_from))
        results = model.train(resume=True)
    else:
        model = YOLO(str(pretrained_weights))
        arguments = {
            "data": str(data_file),
            "imgsz": settings.image_size,
            "epochs": settings.epochs,
            # the configured batch is per GPU; Ultralytics splits the total over DDP ranks
            "batch": settings.batch_size * device_count_of(device),
            "seed": settings.seed,
            "deterministic": True,
            "patience": settings.patience,
            "workers": settings.workers,
            "project": str(Path(models_directory) / settings.project),
            "name": settings.run_name,
            "exist_ok": True,
            "cache": settings.cache_images,
            "device": device,
        }
        if time_limit_hours:
            arguments["time"] = time_limit_hours
        results = model.train(**arguments)
    save_directory = Path(getattr(results, "save_dir", None) or model.trainer.save_dir)
    return save_directory / "weights" / "best.pt"


def evaluate_detector(
    weights: Path,
    data_file: Path,
    confidence_thresholds: Sequence[float],
    image_size: int,
    device: str = "0",
) -> pd.DataFrame:
    """detector_val metrics: mAP50 / mAP50-95 per class, and precision / recall at each
    candidate pre-label confidence threshold (to lock the threshold before any estimator)."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    rows = []
    metrics = model.val(data=str(data_file), imgsz=image_size, device=device, split="val")
    # ap50 / ap are indexed by position in ap_class_index (classes present in detector_val)
    for position, class_index in enumerate(metrics.box.ap_class_index):
        rows.append(
            {
                "kind": "per_class",
                "class_name": BDD_CLASSES[int(class_index)],
                "confidence_threshold": None,
                "map50": float(metrics.box.ap50[position]),
                "map50_95": float(metrics.box.ap[position]),
            }
        )
    rows.append(
        {
            "kind": "overall",
            "class_name": "all",
            "confidence_threshold": None,
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
        }
    )
    for threshold in confidence_thresholds:
        thresholded = model.val(
            data=str(data_file), imgsz=image_size, device=device, split="val", conf=threshold
        )
        rows.append(
            {
                "kind": "threshold",
                "class_name": "all",
                "confidence_threshold": threshold,
                "precision": float(thresholded.box.mp),
                "recall": float(thresholded.box.mr),
                "map50": float(thresholded.box.map50),
                "map50_95": float(thresholded.box.map),
            }
        )
    return pd.DataFrame(rows)
