"""Frozen-backbone feature cache: YOLO26 P3/P4/P5 + DINOv3 tokens, fp16 zarr (§7; P2-T1).

One zarr v3 group per image shard (`--shard i/N`, same round-robin split as the VLM teacher):
  yolo_p3 (N, 128, 48, 80)   yolo_p4 (N, 256, 24, 40)   yolo_p5 (N, 512, 12, 20)
  dino    (N, 881, 384)      [CLS, 880 patch tokens]
  written (N,) bool          block finished (resume after a crash / session end)
Rows follow `image_ids` in the manifest (group attributes + manifest.json next to it).
Chunks hold one image; a zarr *shard* file holds `block_images` images, and the cache is
written one whole block at a time, so a 5,000-image store is ~80 files instead of 20,000
(Kaggle Datasets handle few large files better).

Features are computed in fp32 and rounded to fp16 only when stored (spike S2: |error| ~1e-3).
YOLO features come from the same YoloRunner (letterbox, unfused weights, sha256) as
yolo_preds.parquet; DINO from DinoRunner (pinned revision + sha256). Images are decoded once
with OpenCV for both networks.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from alce.configuration import load_configuration
from alce.data.schemas import SCHEMA_VERSION

FEATURE_CACHE_VERSION = "v1"
FEATURE_NAMES = ("yolo_p3", "yolo_p4", "yolo_p5", "dino")
WRITTEN_ARRAY = "written"
MANIFEST_FILE_NAME = "manifest.json"


@dataclass(frozen=True)
class FeatureCacheParameters:
    batch_size: int = 16
    block_images: int = 256
    reader_threads: int = 8

    @classmethod
    def from_configuration(cls) -> FeatureCacheParameters:
        return cls(**load_configuration("features")["cache"])


FeatureExtractor = Callable[[Sequence[np.ndarray]], dict[str, np.ndarray]]


def read_images(paths: Sequence[Path], thread_count: int) -> list[np.ndarray]:
    import cv2

    def read(path: Path) -> np.ndarray:
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"cannot read image {path}")
        return image

    with ThreadPoolExecutor(max_workers=thread_count) as pool:
        return list(pool.map(read, paths))


class FeatureCacheStore:
    def __init__(self, group, path: Path) -> None:
        self.group = group
        self.path = path
        self.image_ids: list[str] = list(group.attrs["image_ids"])
        self.index_by_image_id = {image_id: index for index, image_id in enumerate(self.image_ids)}

    @property
    def manifest(self) -> dict:
        return dict(self.group.attrs)

    @classmethod
    def create(
        cls,
        path: Path,
        image_ids: Sequence[str],
        feature_shapes: dict[str, tuple[int, ...]],
        block_images: int,
        metadata: dict,
    ) -> FeatureCacheStore:
        import zarr

        if path.exists():
            raise FileExistsError(f"{path} exists; open it to resume")
        group = zarr.open_group(str(path), mode="w")
        count = len(image_ids)
        for name in FEATURE_NAMES:
            shape = tuple(feature_shapes[name])
            group.create_array(
                name,
                shape=(count, *shape),
                chunks=(1, *shape),
                shards=(min(block_images, count), *shape),
                dtype="float16",
                fill_value=0,
            )
        group.create_array(
            WRITTEN_ARRAY, shape=(count,), chunks=(count,), dtype="bool", fill_value=False
        )
        manifest = {
            **metadata,
            "image_ids": list(image_ids),
            "feature_shapes": {name: list(feature_shapes[name]) for name in FEATURE_NAMES},
            "dtype": "float16",
            "block_images": block_images,
            "feature_cache_version": FEATURE_CACHE_VERSION,
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        group.attrs.update(manifest)
        (path / MANIFEST_FILE_NAME).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        return cls(group, path)

    @classmethod
    def open(cls, path: Path, mode: str = "r") -> FeatureCacheStore:
        import zarr

        return cls(zarr.open_group(str(path), mode=mode), path)

    def written_mask(self) -> np.ndarray:
        return np.asarray(self.group[WRITTEN_ARRAY][:])

    def pending_blocks(self) -> list[tuple[int, int]]:
        block_images = int(self.group.attrs["block_images"])
        written = self.written_mask()
        return [
            (start, min(start + block_images, len(self.image_ids)))
            for start in range(0, len(self.image_ids), block_images)
            if not written[start : start + block_images].all()
        ]

    def write_block(self, start: int, features: dict[str, np.ndarray]) -> None:
        count = len(next(iter(features.values())))
        for name in FEATURE_NAMES:
            self.group[name][start : start + count] = features[name].astype(np.float16)
        written = self.group[WRITTEN_ARRAY]
        written[start : start + count] = True  # flag last: a crash mid-block redoes the block

    def read(self, image_id: str) -> dict[str, np.ndarray]:
        index = self.index_by_image_id[image_id]
        if not self.group[WRITTEN_ARRAY][index]:
            raise KeyError(f"{image_id} is not written yet in {self.path}")
        return {name: np.asarray(self.group[name][index]) for name in FEATURE_NAMES}


def make_feature_extractor(yolo_runner, dino_runner) -> FeatureExtractor:
    """YoloRunner (neck features) + DinoRunner -> one fp32 dict per batch of BGR images."""

    def extract(images_bgr: Sequence[np.ndarray]) -> dict[str, np.ndarray]:
        predictions = yolo_runner(images_bgr, return_neck_features=True)
        features = {
            f"yolo_{level.lower()}": np.stack(
                [prediction.neck_features[level] for prediction in predictions]
            )
            for level in ("P3", "P4", "P5")
        }
        features["dino"] = dino_runner(images_bgr)
        return features

    return extract


def compute_block(
    image_paths: Sequence[Path],
    extract: FeatureExtractor,
    batch_size: int,
    reader_threads: int,
) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {name: [] for name in FEATURE_NAMES}
    for start in range(0, len(image_paths), batch_size):
        images = read_images(image_paths[start : start + batch_size], reader_threads)
        for name, values in extract(images).items():
            parts[name].append(values.astype(np.float16))
    return {name: np.concatenate(values) for name, values in parts.items()}


@dataclass
class CacheBuildReport:
    blocks_written: int
    images_written: int
    blocks_left: int
    seconds: float


def build_feature_cache(
    store_path: Path,
    image_ids: Sequence[str],
    images_directory: Path,
    extract: FeatureExtractor,
    parameters: FeatureCacheParameters,
    metadata: dict,
    time_limit_seconds: float | None = None,
    progress: Callable[[str], None] = print,
) -> CacheBuildReport:
    """Create (or resume) the store and fill every pending block.

    A resumed store must hold the same image ids and model checksums; the first block is
    computed before the store exists so the feature shapes come from the real networks.
    """
    start_time = time.perf_counter()
    store = None
    if store_path.exists():
        store = FeatureCacheStore.open(store_path, mode="a")
        if store.image_ids != list(image_ids):
            raise ValueError(f"{store_path} holds another image list; use a new store path")
        for key, value in metadata.items():
            if store.manifest.get(key) != value:
                raise ValueError(f"{store_path}: {key} {store.manifest.get(key)!r} != {value!r}")
        blocks = store.pending_blocks()
    else:
        blocks = [
            (start, min(start + parameters.block_images, len(image_ids)))
            for start in range(0, len(image_ids), parameters.block_images)
        ]
    written_blocks = written_images = 0
    for block_number, (start, end) in enumerate(blocks):
        elapsed = time.perf_counter() - start_time
        if block_number and time_limit_seconds is not None and elapsed > time_limit_seconds:
            break
        paths = [images_directory / f"{image_id}.jpg" for image_id in image_ids[start:end]]
        features = compute_block(paths, extract, parameters.batch_size, parameters.reader_threads)
        if store is None:
            shapes = {name: values.shape[1:] for name, values in features.items()}
            store = FeatureCacheStore.create(
                store_path, image_ids, shapes, parameters.block_images, metadata
            )
        store.write_block(start, features)
        written_blocks += 1
        written_images += end - start
        elapsed = time.perf_counter() - start_time
        progress(
            f"block {start}-{end}: {written_images} images in {elapsed:.0f} s "
            f"({written_images / elapsed:.1f} images/s), {len(blocks) - written_blocks} blocks left"
        )
    return CacheBuildReport(
        blocks_written=written_blocks,
        images_written=written_images,
        blocks_left=len(blocks) - written_blocks,
        seconds=time.perf_counter() - start_time,
    )


@dataclass
class VerificationReport:
    image_count: int
    maximum_absolute_difference: dict[str, float]
    maximum_relative_difference: dict[str, float]
    passed: bool


def verify_feature_cache(
    store: FeatureCacheStore,
    images_directory: Path,
    extract: FeatureExtractor,
    sample_count: int,
    seed: int,
    relative_tolerance: float = 2e-3,
    absolute_tolerance: float = 2e-3,
) -> VerificationReport:
    """P2-V1 'done when': random written images read back == recomputed directly (fp16 error).

    Recomputed one image at a time (another batch size than the cache) on purpose.
    """
    written = store.written_mask()
    candidates = [image_id for image_id, done in zip(store.image_ids, written, strict=True) if done]
    if not candidates:
        raise ValueError(f"{store.path}: nothing written yet")
    random_generator = np.random.default_rng(seed)
    chosen = random_generator.choice(
        candidates, size=min(sample_count, len(candidates)), replace=False
    )
    absolute = dict.fromkeys(FEATURE_NAMES, 0.0)
    relative = dict.fromkeys(FEATURE_NAMES, 0.0)
    passed = True
    for image_id in chosen:
        cached = store.read(image_id)
        image = read_images([images_directory / f"{image_id}.jpg"], 1)
        recomputed = extract(image)
        for name in FEATURE_NAMES:
            expected = recomputed[name][0].astype(np.float32)
            actual = cached[name].astype(np.float32)
            difference = np.abs(actual - expected)
            absolute[name] = max(absolute[name], float(difference.max()))
            relative[name] = max(
                relative[name], float((difference / (np.abs(expected) + 1e-3)).max())
            )
            passed &= bool(
                np.allclose(actual, expected, rtol=relative_tolerance, atol=absolute_tolerance)
            )
    return VerificationReport(len(chosen), absolute, relative, passed)
