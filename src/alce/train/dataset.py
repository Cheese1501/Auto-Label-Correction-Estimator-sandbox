"""Training samples for the Student (PROJECT_PLAN §9 P4-T1).

One sample = one BDD image:
  inputs   cached YOLO P3/P4/P5 + DINO tokens (P2-T1), F_box (box_tokens.py), box geometry,
           heatmap (heatmap.py), 64 image statistics (normalised)
  targets  q_proxy, log1p(t_proxy), (fp, fn, n_loc, n_cls), per-box labels, FN boxes, and,
           and the scene context targets read from the BDD labels (scene_attributes.py)

With augmentation (augment.py) the pre-label set changes, so the targets, F_box, heatmap and
the 44 box statistics are all recomputed from that set; the 20 pixel statistics and the
cached features stay. Without augmentation the recomputed values equal targets.parquet and
image_statistics.parquet (checked by a slow test).

`collate_student_batch` pads boxes / FN slots to the largest in the batch and returns
(Student inputs, StudentTargets) as torch tensors.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from alce.data.bdd_labels import BDDImage
from alce.data.matching import LABEL_IGNORED, MatchingParameters
from alce.data.scene_attributes import SCENE_CATEGORY_VALUES, scene_attribute_targets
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

FEATURE_INPUT_NAMES = ("yolo_p3", "yolo_p4", "yolo_p5", "dino")
STATISTICS_CLIP = 10.0  # normalised statistics are clipped to +-10 standard deviations


# ---- per-image records -----------------------------------------------------------------------


@dataclass
class ImageRecord:
    image: BDDImage  # GT boxes, for the targets
    prelabels: ImageBoxes
    other_o2o: ImageBoxes  # o2o boxes that are not pre-labels (any class)
    o2m: ImageBoxes  # all o2m boxes (any class)
    pixel_statistics: np.ndarray  # the 20 pixel statistics of image_statistics.parquet

    @property
    def image_id(self) -> str:
        return self.image.image_id


def _mappable(boxes: ImageBoxes) -> ImageBoxes:
    return boxes.select(np.array([name is not None for name in boxes.classes], dtype=bool))


def load_image_records(
    yolo_predictions: pd.DataFrame,
    images: Sequence[BDDImage],
    image_statistics: pd.DataFrame,
    image_ids: Sequence[str],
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


FEATURE_STORE_PATTERN = "features_shard*.zarr"


def find_feature_stores(roots: Sequence[Path], maximum_depth: int = 6) -> list[Path]:
    """Every `features_shard*.zarr` store under the roots (Kaggle mounts datasets and notebook
    outputs at owner-dependent depths). Never walks into a store, nor deeper than
    `maximum_depth`, so a mounted BDD image folder is not listed file by file."""
    import fnmatch
    import os

    found = []
    for root in roots:
        root = Path(root)
        if fnmatch.fnmatch(root.name, FEATURE_STORE_PATTERN):
            found.append(root)
            continue
        for directory, subdirectories, _ in os.walk(root):
            depth = len(Path(directory).relative_to(root).parts)
            stores = [
                name for name in subdirectories if fnmatch.fnmatch(name, FEATURE_STORE_PATTERN)
            ]
            found.extend(Path(directory) / name for name in stores)
            subdirectories[:] = (
                []
                if depth >= maximum_depth
                else [name for name in subdirectories if not name.endswith(".zarr")]
            )
    return sorted(set(found))


class FeatureCacheCollection:
    """All shard stores of the feature cache (P2-T1) behind one image_id lookup.

    An image found in two stores (the same shard attached twice) is read from the first;
    `duplicate_image_ids` counts them. Pickles as its store paths, so DataLoader workers
    reopen the stores themselves.
    """

    def __init__(self, store_paths: Sequence[Path]) -> None:
        from alce.features.feature_cache import FeatureCacheStore

        self.store_paths = [Path(path) for path in store_paths]
        self.stores = [FeatureCacheStore.open(path) for path in self.store_paths]
        self.store_by_image_id = {}
        self.duplicate_image_ids = 0
        for store in self.stores:
            for image_id in store.image_ids:
                if image_id in self.store_by_image_id:
                    self.duplicate_image_ids += 1
                else:
                    self.store_by_image_id[image_id] = store

    @classmethod
    def from_directory(cls, directory: Path, pattern: str = FEATURE_STORE_PATTERN):
        paths = sorted(directory.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"no feature cache store {pattern} in {directory}")
        return cls(paths)

    @property
    def image_ids(self) -> set[str]:
        return set(self.store_by_image_id)

    def __getstate__(self) -> dict:
        return {"store_paths": self.store_paths}

    def __setstate__(self, state: dict) -> None:
        self.__init__(state["store_paths"])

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
    # scene context from BDD: the image is unchanged by label augmentation, so are these
    scene = scene_attribute_targets(record.image, settings.matching.minimum_side_pixels)
    sample["scene_classes"] = np.array(
        [scene.category_classes[name] for name in SCENE_CATEGORY_VALUES], dtype=np.int64
    )
    sample["occluded_fraction"] = np.float32(
        np.nan if scene.occluded_fraction is None else scene.occluded_fraction
    )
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
    scene_classes = np.stack([sample["scene_classes"] for sample in samples])
    targets.scene_classes = {
        name: tensor(scene_classes[:, column]) for column, name in enumerate(SCENE_CATEGORY_VALUES)
    }
    occluded = np.array([sample["occluded_fraction"] for sample in samples], dtype=np.float32)
    targets.occluded_fraction = tensor(occluded)
    targets.occluded_fraction_mask = tensor(~np.isnan(occluded))
    return inputs, targets, [sample["image_id"] for sample in samples]
