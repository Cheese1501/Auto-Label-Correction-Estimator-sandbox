"""Training samples for the Student (PROJECT_PLAN §9 P4-T1).

One sample = one BDD image:
  inputs   cached YOLO P3/P4/P5 + DINO tokens (P2-T1), F_box (box_tokens.py), box geometry,
           heatmap (heatmap.py), 64 image statistics (normalised)
  targets  q_proxy, log1p(t_proxy), (fp, fn, n_loc, n_cls), per-box labels, FN boxes, and,
           when the VLM teacher answered, its soft labels (attributes + distillation)

With augmentation (augment.py) the pre-label set changes, so the targets, F_box, heatmap and
the 44 box statistics are all recomputed from that set; the 20 pixel statistics and the
cached features stay. Without augmentation the recomputed values equal targets.parquet and
image_statistics.parquet (checked by a slow test).

`collate_student_batch` pads boxes / FN slots to the largest in the batch and returns
(Student inputs, StudentTargets) as torch tensors.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd

from alce.data.bdd_labels import BDDImage
from alce.data.matching import LABEL_IGNORED, MatchingParameters
from alce.data.targets import TimeCostCoefficients
from alce.features.box_tokens import ImageBoxes, compute_box_features
from alce.features.heatmap import compute_heatmap
from alce.features.image_statistics import (
    BOX_FEATURE_NAMES as BOX_STATISTICS_NAMES,
)
from alce.features.image_statistics import (
    IMAGE_STATISTICS_FEATURE_NAMES,
    compute_box_statistics,
)
from alce.train.augment import AugmentationSettings, augment_boxes, compute_targets
from alce.vlm.prompt import (
    GRID_COLUMNS,
    GRID_ROWS,
    BoxVerdictName,
    Lighting,
    OcclusionLevel,
    SceneDifficulty,
)

FEATURE_INPUT_NAMES = ("yolo_p3", "yolo_p4", "yolo_p5", "dino")
STATISTICS_CLIP = 10.0  # normalised statistics are clipped to +-10 standard deviations


def _vlm_value_names() -> dict[str, tuple[str, ...]]:
    """Category orders of the VLM answer, identical to the Student heads (model/student.py)."""
    return {
        "box_verdict": get_args(BoxVerdictName),
        "occlusion_level": get_args(OcclusionLevel),
        "scene_difficulty": get_args(SceneDifficulty),
        "lighting": get_args(Lighting),
    }


# ---- per-image records -----------------------------------------------------------------------


@dataclass
class TeacherSoftLabels:
    """VLM answers of one image averaged over its valid samples (greedy + sampled)."""

    box_verdicts: dict[int, np.ndarray]  # pre-label box_id -> (5,) verdict distribution
    missed_per_cell: np.ndarray  # (3, 3) mean missed count per cell
    attributes: dict[str, np.ndarray]  # occlusion_level / scene_difficulty / lighting -> dist.
    weight: float = 1.0  # w_i (agree_score when P2-T4 fills it)


@dataclass
class ImageRecord:
    image: BDDImage  # GT boxes, for the targets
    prelabels: ImageBoxes
    other_o2o: ImageBoxes  # o2o boxes that are not pre-labels (any class)
    o2m: ImageBoxes  # all o2m boxes (any class)
    pixel_statistics: np.ndarray  # the 20 pixel statistics of image_statistics.parquet
    teacher: TeacherSoftLabels | None = None

    @property
    def image_id(self) -> str:
        return self.image.image_id


def _mappable(boxes: ImageBoxes) -> ImageBoxes:
    return boxes.select(np.array([name is not None for name in boxes.classes], dtype=bool))


def teacher_soft_labels(
    lines: Sequence[dict], prelabel_box_ids: Sequence[int]
) -> TeacherSoftLabels | None:
    """Valid vlm_labels.jsonl lines of one image -> averaged soft labels.

    Mark k (1-based) is the k-th pre-label in box_id order (render_som.build_marks).
    """
    valid = [line["verdict"] for line in lines if line.get("valid_json") and line.get("verdict")]
    if not valid:
        return None
    names = _vlm_value_names()
    ordered_ids = sorted(int(box_id) for box_id in prelabel_box_ids)
    box_verdicts: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(len(names["box_verdict"])))
    attributes = {name: np.zeros(len(names[name])) for name in names if name != "box_verdict"}
    missed = np.zeros((GRID_ROWS, GRID_COLUMNS))
    for verdict in valid:
        for box in verdict["boxes"]:
            mark = int(box["mark"])
            if 1 <= mark <= len(ordered_ids):
                box_verdicts[ordered_ids[mark - 1]][names["box_verdict"].index(box["verdict"])] += 1
        missed += np.asarray(verdict["missed_per_cell"], dtype=np.float64)
        for name in attributes:
            attributes[name][names[name].index(verdict[name])] += 1
    return TeacherSoftLabels(
        box_verdicts={box_id: counts / counts.sum() for box_id, counts in box_verdicts.items()},
        missed_per_cell=missed / len(valid),
        attributes={name: counts / counts.sum() for name, counts in attributes.items()},
    )


def load_image_records(
    yolo_predictions: pd.DataFrame,
    images: Sequence[BDDImage],
    image_statistics: pd.DataFrame,
    image_ids: Sequence[str],
    teacher_lines: Sequence[dict] = (),
) -> dict[str, ImageRecord]:
    """Group yolo_preds rows, GT and pixel statistics per image (images without boxes too)."""
    wanted = set(image_ids)
    images_by_id = {image.image_id: image for image in images if image.image_id in wanted}
    missing = wanted - set(images_by_id)
    if missing:
        raise KeyError(f"{len(missing)} image ids have no BDD labels, e.g. {sorted(missing)[:3]}")
    statistics = image_statistics.set_index("image_id")
    pixel_names = list(IMAGE_STATISTICS_FEATURE_NAMES[len(BOX_STATISTICS_NAMES) :])
    rows_by_image = {
        image_id: rows
        for image_id, rows in yolo_predictions[yolo_predictions["image_id"].isin(wanted)].groupby(
            "image_id"
        )
    }
    lines_by_image: dict[str, list[dict]] = defaultdict(list)
    for line in teacher_lines:
        if line["image_id"] in wanted:
            lines_by_image[line["image_id"]].append(line)

    records = {}
    for image_id in image_ids:
        rows = rows_by_image.get(image_id)
        if rows is None:
            prelabels = other_o2o = o2m = ImageBoxes.empty()
        else:
            o2o = rows[rows["head"] == "o2o"]
            prelabels = ImageBoxes.from_frame(o2o[o2o["is_prelabel"]])
            other_o2o = ImageBoxes.from_frame(o2o[~o2o["is_prelabel"]])
            o2m = ImageBoxes.from_frame(rows[rows["head"] == "o2m"])
        records[image_id] = ImageRecord(
            image=images_by_id[image_id],
            prelabels=prelabels,
            other_o2o=other_o2o,
            o2m=o2m,
            pixel_statistics=statistics.loc[image_id, pixel_names].to_numpy(np.float64),
            teacher=teacher_soft_labels(lines_by_image[image_id], prelabels.box_ids)
            if lines_by_image.get(image_id)
            else None,
        )
    return records


def image_statistics_for(
    prelabels: ImageBoxes,
    other_o2o: ImageBoxes,
    o2m: ImageBoxes,
    pixel_statistics: np.ndarray,
    tau_pre: float,
    iou_match_threshold: float,
) -> np.ndarray:
    """The 64 statistics (44 box + 20 pixel) for any pre-label set."""
    frame = pd.concat(
        [
            prelabels.to_frame("o2o", True),
            other_o2o.to_frame("o2o", False),
            o2m.to_frame("o2m", False),
        ],
        ignore_index=True,
    )
    box_statistics = compute_box_statistics(frame, tau_pre, iou_match_threshold)
    return np.concatenate([box_statistics, pixel_statistics])


@dataclass(frozen=True)
class StatisticsNormalizer:
    """z-score of the 64 statistics with the training-split mean / standard deviation.

    Saved with the model (P4-T4) so the service normalises the same way.
    """

    mean: np.ndarray
    standard_deviation: np.ndarray

    @classmethod
    def fit(cls, image_statistics: pd.DataFrame, image_ids: Sequence[str]) -> StatisticsNormalizer:
        values = (
            image_statistics.set_index("image_id")
            .loc[list(image_ids), list(IMAGE_STATISTICS_FEATURE_NAMES)]
            .to_numpy(np.float64)
        )
        deviation = values.std(axis=0)
        return cls(values.mean(axis=0), np.where(deviation > 1e-6, deviation, 1.0))

    def __call__(self, statistics: np.ndarray) -> np.ndarray:
        normalized = (statistics - self.mean) / self.standard_deviation
        return np.clip(normalized, -STATISTICS_CLIP, STATISTICS_CLIP).astype(np.float32)

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "standard_deviation": self.standard_deviation.tolist()}

    @classmethod
    def from_dict(cls, values: Mapping) -> StatisticsNormalizer:
        return cls(np.asarray(values["mean"]), np.asarray(values["standard_deviation"]))


# ---- features from the cache -----------------------------------------------------------------

FeatureReader = Callable[[str], Mapping[str, np.ndarray]]


class FeatureCacheCollection:
    """All shard stores of the feature cache (P2-T1) behind one image_id lookup."""

    def __init__(self, store_paths: Sequence[Path]) -> None:
        from alce.features.feature_cache import FeatureCacheStore

        self.stores = [FeatureCacheStore.open(Path(path)) for path in store_paths]
        self.store_by_image_id = {
            image_id: store for store in self.stores for image_id in store.image_ids
        }

    @classmethod
    def from_directory(cls, directory: Path, pattern: str = "features_shard*.zarr"):
        paths = sorted(directory.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"no feature cache store {pattern} in {directory}")
        return cls(paths)

    def __call__(self, image_id: str) -> dict[str, np.ndarray]:
        return self.store_by_image_id[image_id].read(image_id)


# ---- dataset ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class SampleSettings:
    tau_pre: float
    maximum_boxes: int
    matching: MatchingParameters
    time_cost: TimeCostCoefficients

    @classmethod
    def from_configuration(cls) -> SampleSettings:
        from alce.configuration import load_configuration

        return cls(
            tau_pre=float(load_configuration("data")["tau_pre"]),
            maximum_boxes=int(load_configuration("student")["maximum_boxes"]),
            matching=MatchingParameters.from_configuration(),
            time_cost=TimeCostCoefficients.from_configuration(),
        )


def build_sample(
    record: ImageRecord,
    features: Mapping[str, np.ndarray],
    settings: SampleSettings,
    normalizer: StatisticsNormalizer,
    augmentation: AugmentationSettings | None,
    random: np.random.Generator,
) -> dict:
    prelabels, other_o2o, changed = record.prelabels, record.other_o2o, False
    if augmentation is not None:
        augmented = augment_boxes(prelabels, other_o2o, augmentation, random)
        prelabels, other_o2o, changed = augmented.prelabels, augmented.other_o2o, augmented.changed
    if len(prelabels) > settings.maximum_boxes:  # never seen on BDD val (max 29)
        prelabels = prelabels.select(
            np.argsort(-prelabels.confidence, kind="stable")[: settings.maximum_boxes]
        )
    targets = compute_targets(prelabels, record.image, settings.matching, settings.time_cost)
    mappable_o2m = _mappable(record.o2m)
    statistics = image_statistics_for(
        prelabels,
        other_o2o,
        record.o2m,
        record.pixel_statistics,
        settings.tau_pre,
        settings.matching.iou_match_threshold,
    )
    box_mask = np.array([label != LABEL_IGNORED for label in targets.box_labels], dtype=bool)
    matched = targets.box_is_true_positive
    sample = {
        "image_id": record.image_id,
        "augmented": changed,
        **{name: np.asarray(features[name], dtype=np.float32) for name in FEATURE_INPUT_NAMES},
        "box_features": compute_box_features(prelabels, mappable_o2m),
        "box_geometry": prelabels.geometry.astype(np.float32),
        "heatmap": compute_heatmap(prelabels, _mappable(other_o2o), mappable_o2m),
        "image_statistics": normalizer(statistics),
        "quality": np.float32(targets.q_proxy),
        "time_log1p": np.float32(np.log1p(targets.t_proxy)),
        "error_counts": np.array(
            [targets.fp, targets.fn, targets.n_loc, targets.n_cls], dtype=np.float32
        ),
        "box_true_positive": matched.astype(np.float32),
        "box_iou": np.where(matched, targets.box_ious, 0.0).astype(np.float32),
        "box_class_swapped": targets.box_class_swapped.astype(np.float32),
        "box_mask": box_mask,
        "box_matched_mask": matched & box_mask,
        "false_negative_boxes": targets.false_negative_boxes.astype(np.float32),
        "false_negative_classes": targets.false_negative_classes,
    }
    teacher = record.teacher
    if teacher is not None:
        verdict_count = len(_vlm_value_names()["box_verdict"])
        # after augmentation only boxes the teacher saw unchanged keep its verdict, and its
        # missed-object counts no longer describe the shown set: no distillation then
        verdicts = [
            teacher.box_verdicts.get(int(box_id), np.zeros(verdict_count))
            for box_id in prelabels.box_ids
        ]
        sample["box_verdict_distribution"] = (
            np.stack(verdicts).astype(np.float32)
            if verdicts
            else np.zeros((0, verdict_count), np.float32)
        )
        sample["missed_per_cell"] = teacher.missed_per_cell.astype(np.float32)
        sample["attributes"] = {
            name: value.astype(np.float32) for name, value in teacher.attributes.items()
        }
        sample["distillation_weight"] = np.float32(0.0 if changed else teacher.weight)
    return sample


class StudentDataset:
    """Map-style dataset (torch DataLoader compatible). `set_epoch` changes augmentations."""

    def __init__(
        self,
        records: Mapping[str, ImageRecord],
        image_ids: Sequence[str],
        read_features: FeatureReader,
        normalizer: StatisticsNormalizer,
        settings: SampleSettings,
        augmentation: AugmentationSettings | None = None,
        seed: int = 0,
    ) -> None:
        self.records = records
        self.image_ids = list(image_ids)
        self.read_features = read_features
        self.normalizer = normalizer
        self.settings = settings
        self.augmentation = augmentation
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> dict:
        image_id = self.image_ids[index]
        random = np.random.default_rng([self.seed, self.epoch, index])
        return build_sample(
            self.records[image_id],
            self.read_features(image_id),
            self.settings,
            self.normalizer,
            self.augmentation,
            random,
        )


# ---- batching --------------------------------------------------------------------------------


def _pad(arrays: Sequence[np.ndarray], length: int, fill: float = 0.0) -> np.ndarray:
    shape = (len(arrays), length, *arrays[0].shape[1:])
    padded = np.full(shape, fill, dtype=arrays[0].dtype)
    for row, array in enumerate(arrays):
        padded[row, : len(array)] = array
    return padded


def collate_student_batch(samples: Sequence[dict]):
    """-> (inputs dict for Student.forward, StudentTargets, image_ids)."""
    import torch

    from alce.model.losses import StudentTargets

    def tensor(values) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(values))

    box_count = max(1, max(len(sample["box_geometry"]) for sample in samples))
    false_negative_count = max(1, max(len(sample["false_negative_boxes"]) for sample in samples))
    box_lengths = [len(sample["box_geometry"]) for sample in samples]
    padding_mask = np.ones((len(samples), box_count), dtype=bool)
    for row, length in enumerate(box_lengths):
        padding_mask[row, :length] = False
    inputs = {
        **{
            name: tensor(np.stack([sample[name] for sample in samples]))
            for name in FEATURE_INPUT_NAMES
        },
        "box_features": tensor(_pad([s["box_features"] for s in samples], box_count)),
        # padded slots get a valid small box so geometry code never sees zeros
        "box_geometry": tensor(_pad([s["box_geometry"] for s in samples], box_count, 0.5)),
        "box_padding_mask": tensor(padding_mask),
        "heatmap": tensor(np.stack([sample["heatmap"] for sample in samples])),
        "image_statistics": tensor(np.stack([sample["image_statistics"] for sample in samples])),
    }

    def per_box(name: str) -> torch.Tensor:
        return tensor(_pad([sample[name] for sample in samples], box_count))

    slot_mask = np.zeros((len(samples), false_negative_count), dtype=bool)
    for row, sample in enumerate(samples):
        slot_mask[row, : len(sample["false_negative_boxes"])] = True
    targets = StudentTargets(
        quality=tensor(np.array([sample["quality"] for sample in samples])),
        time_log1p=tensor(np.array([sample["time_log1p"] for sample in samples])),
        error_counts=tensor(np.stack([sample["error_counts"] for sample in samples])),
        box_true_positive=per_box("box_true_positive"),
        box_iou=per_box("box_iou"),
        box_class_swapped=per_box("box_class_swapped"),
        box_mask=per_box("box_mask"),
        box_matched_mask=per_box("box_matched_mask"),
        false_negative_boxes=tensor(
            _pad([s["false_negative_boxes"].reshape(-1, 4) for s in samples], false_negative_count)
        ),
        false_negative_classes=tensor(
            _pad([s["false_negative_classes"] for s in samples], false_negative_count)
        ),
        false_negative_slot_mask=tensor(slot_mask),
    )
    with_teacher = [sample for sample in samples if "attributes" in sample]
    if with_teacher:
        has_teacher = np.array(["attributes" in sample for sample in samples])
        reference = with_teacher[0]
        targets.attributes = {
            name: tensor(
                np.stack(
                    [
                        sample["attributes"][name]
                        if "attributes" in sample
                        else np.zeros_like(reference["attributes"][name])
                        for sample in samples
                    ]
                )
            )
            for name in reference["attributes"]
        }
        targets.attribute_mask = tensor(has_teacher)
        verdict_count = reference["box_verdict_distribution"].shape[-1]
        targets.box_verdict_distribution = tensor(
            _pad(
                [
                    sample.get(
                        "box_verdict_distribution",
                        np.zeros((len(sample["box_geometry"]), verdict_count), np.float32),
                    )
                    for sample in samples
                ],
                box_count,
            )
        )
        targets.missed_per_cell = tensor(
            np.stack(
                [
                    sample.get("missed_per_cell", np.zeros((GRID_ROWS, GRID_COLUMNS), np.float32))
                    for sample in samples
                ]
            )
        )
        targets.distillation_weight = tensor(
            np.array([sample.get("distillation_weight", 0.0) for sample in samples], np.float32)
        )
    return inputs, targets, [sample["image_id"] for sample in samples]
