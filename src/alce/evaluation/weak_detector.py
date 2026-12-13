"""Weak-detector check of the retake (proposal section 3): a YOLO that was not fine-tuned on BDD
(the Ultralytics COCO weights) labels the same controlled good / bad images as the fine-tuned
detector, and the effort index E, true and predicted, should come out clearly higher.

COCO classes are mapped to their BDD counterparts (person -> pedestrian, stop sign -> traffic
sign); classes without one are dropped, and COCO has no rider. Offline evaluation only: GT
scores the pre-labels here, nothing feeds training, gate or policy.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from alce.data.schema import CLASS_ID_BY_NAME
from alce.detectors.infer import PredictionSettings, detector_version_of, prediction_rows

COCO_TO_BDD_CLASS_NAMES = {
    "person": "pedestrian",
    "bicycle": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "train": "train",
    "truck": "truck",
    "traffic light": "traffic light",
    "stop sign": "traffic sign",
}


def coco_to_bdd_class_ids(coco_names: dict[int, str]) -> dict[int, int]:
    """COCO class index -> BDD class id, for the COCO classes that have a BDD counterpart."""
    return {
        int(index): CLASS_ID_BY_NAME[COCO_TO_BDD_CLASS_NAMES[name]]
        for index, name in coco_names.items()
        if name in COCO_TO_BDD_CLASS_NAMES
    }


def map_detections(
    boxes_xyxy: np.ndarray,
    confidences: np.ndarray,
    coco_class_ids: np.ndarray,
    class_mapping: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the detections of mapped classes, with their BDD class ids."""
    coco_class_ids = np.asarray(coco_class_ids).astype(int)
    keep = np.array([class_id in class_mapping for class_id in coco_class_ids], dtype=bool)
    bdd_class_ids = np.array(
        [class_mapping[class_id] for class_id in coco_class_ids[keep]], dtype=np.float64
    )
    return (
        np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)[keep],
        np.asarray(confidences, dtype=np.float64)[keep],
        bdd_class_ids,
    )


class CocoMappedDetector:
    """Same call as YoloDetector (image paths, ids -> prediction rows), with the COCO weights and
    the stored prediction settings, so only the weights differ from the fine-tuned run."""

    def __init__(self, weights_path: Path, settings: PredictionSettings, device: str = "0"):
        from ultralytics import YOLO

        self.settings = settings
        self.device = device
        self.detector_version = "coco-" + detector_version_of(weights_path)
        self.model = YOLO(str(weights_path))
        self.class_mapping = coco_to_bdd_class_ids(dict(self.model.names))
        if not self.class_mapping:
            raise ValueError(f"{weights_path} has no COCO class with a BDD counterpart")

    def __call__(self, image_paths: Sequence[Path], image_ids: Sequence[str]) -> list[pd.DataFrame]:
        settings = self.settings
        results = self.model.predict(
            [str(path) for path in image_paths],
            imgsz=settings.image_size,
            conf=settings.store_confidence_threshold,
            max_det=settings.maximum_detections,
            device=self.device,
            verbose=False,
        )
        frames = []
        for image_id, result in zip(image_ids, results, strict=True):
            height, width = result.orig_shape
            boxes, confidences, class_ids = map_detections(
                result.boxes.xyxy.cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
                result.boxes.cls.cpu().numpy(),
                self.class_mapping,
            )
            frames.append(
                prediction_rows(
                    image_id,
                    boxes,
                    confidences,
                    class_ids,
                    settings.prelabel_confidence_threshold,
                    self.detector_version,
                    width,
                    height,
                )
            )
        return frames


class RecordingDetector:
    """Wraps a detector and keeps every prediction frame it returns (for scoring with GT)."""

    def __init__(self, detector):
        self.detector = detector
        self.detector_version = getattr(detector, "detector_version", "injected")
        self.frames: list[pd.DataFrame] = []

    def __call__(self, image_paths: Sequence[Path], image_ids: Sequence[str]) -> list[pd.DataFrame]:
        frames = self.detector(image_paths, image_ids)
        self.frames.extend(frames)
        return frames


def paired_mean_difference(
    first: np.ndarray, second: np.ndarray, resamples: int = 2000, seed: int = 0
) -> dict:
    """Mean of (second - first) over paired images with a percentile bootstrap 95% interval."""
    difference = np.asarray(second, dtype=np.float64) - np.asarray(first, dtype=np.float64)
    if difference.size == 0:
        return {"mean": None, "low": None, "high": None, "share_higher": None, "images": 0}
    random_generator = np.random.default_rng(seed)
    indices = random_generator.integers(0, difference.size, size=(resamples, difference.size))
    means = difference[indices].mean(axis=1)
    return {
        "mean": float(difference.mean()),
        "low": float(np.quantile(means, 0.025)),
        "high": float(np.quantile(means, 0.975)),
        "share_higher": float((difference > 0).mean()),
        "images": int(difference.size),
    }


def summarize_weak_detector(rows: pd.DataFrame, fine_tuned: str, weak: str) -> dict:
    """Per controlled set: E (true and predicted), level and route shares for each detector, and
    the paired weak - fine-tuned difference of E."""
    summary: dict = {}
    for set_name, members in rows.groupby("controlled_set"):
        by_detector = {}
        for detector, group in members.groupby("detector"):
            by_detector[detector] = {
                "images": int(len(group)),
                "prelabels_mean": float(group["n_prelabels"].mean()),
                "effort_true_mean": float(group["effort_true"].mean()),
                "effort_predicted_mean": float(group["effort_predicted"].mean()),
                "level_true_shares": group["effort_level_true"]
                .value_counts(normalize=True)
                .round(3)
                .to_dict(),
                "level_predicted_shares": group["effort_level_predicted"]
                .value_counts(normalize=True)
                .round(3)
                .to_dict(),
                "route_shares": group["route"].value_counts(normalize=True).round(3).to_dict(),
                "critical_miss_share": float(group["critical_miss"].mean()),
            }
        paired = members.pivot_table(
            index="image_id",
            columns="detector",
            values=["effort_true", "effort_predicted"],
        ).dropna()
        differences = {}
        if {fine_tuned, weak} <= set(paired.columns.get_level_values("detector")):
            for column in ("effort_true", "effort_predicted"):
                differences[column] = paired_mean_difference(
                    paired[(column, fine_tuned)].to_numpy(), paired[(column, weak)].to_numpy()
                )
        summary[str(set_name)] = {"detectors": by_detector, "weak_minus_fine_tuned": differences}
    return summary
