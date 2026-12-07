"""P2-T1: fp16 zarr feature cache (fake extractor, no GPU)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("zarr")

from alce.features.cache_dino import preprocess_for_dino  # noqa: E402
from alce.features.feature_cache import (  # noqa: E402
    FEATURE_NAMES,
    FeatureCacheParameters,
    FeatureCacheStore,
    build_feature_cache,
    verify_feature_cache,
)

SHAPES = {"yolo_p3": (2, 3, 4), "yolo_p4": (3, 2, 2), "yolo_p5": (4, 1, 1), "dino": (5, 6)}
PARAMETERS = FeatureCacheParameters(batch_size=2, block_images=3, reader_threads=2)
METADATA = {"yolo_sha256": "a", "dino_sha256": "b"}


def make_images(directory: Path, count: int) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    image_ids = []
    for index in range(count):
        image = np.full((8, 8, 3), index * 20, dtype=np.uint8)
        cv2.imwrite(str(directory / f"image{index:02d}.png"), image)
        (directory / f"image{index:02d}.png").rename(directory / f"image{index:02d}.jpg")
        image_ids.append(f"image{index:02d}")
    return image_ids


class FakeExtractor:
    """Features derived from the pixel value, so each image has its own values."""

    def __init__(self, noise: float = 0.0):
        self.noise = noise
        self.images_seen = 0

    def __call__(self, images_bgr):
        self.images_seen += len(images_bgr)
        values = np.array([image.mean() / 100.0 for image in images_bgr], dtype=np.float32)
        return {
            name: (
                np.ones((len(images_bgr), *shape), np.float32)
                * values.reshape(-1, *[1] * len(shape))
                + self.noise
            )
            for name, shape in SHAPES.items()
        }


def build(tmp_path, image_ids, extractor, **keywords):
    return build_feature_cache(
        tmp_path / "features.zarr",
        image_ids,
        tmp_path / "images",
        extractor,
        PARAMETERS,
        METADATA,
        progress=lambda _: None,
        **keywords,
    )


def test_build_writes_every_image_with_manifest(tmp_path):
    image_ids = make_images(tmp_path / "images", 7)
    report = build(tmp_path, image_ids, FakeExtractor())
    assert report.images_written == 7 and report.blocks_left == 0
    store = FeatureCacheStore.open(tmp_path / "features.zarr")
    assert store.written_mask().all()
    assert store.manifest["image_ids"] == image_ids
    assert store.manifest["yolo_sha256"] == "a"
    assert (tmp_path / "features.zarr" / "manifest.json").is_file()
    features = store.read("image03")
    assert set(features) == set(FEATURE_NAMES)
    assert features["dino"].dtype == np.float16 and features["dino"].shape == (5, 6)
    assert features["dino"][0, 0] == pytest.approx(0.6, abs=1e-3)  # pixel 60 / 100


def test_resume_only_computes_pending_blocks(tmp_path):
    image_ids = make_images(tmp_path / "images", 7)
    first = build(tmp_path, image_ids, FakeExtractor(), time_limit_seconds=0.0)
    assert first.blocks_written == 1 and first.blocks_left == 2  # first block always runs
    extractor = FakeExtractor()
    second = build(tmp_path, image_ids, extractor)
    assert second.blocks_written == 2 and extractor.images_seen == 4
    assert FeatureCacheStore.open(tmp_path / "features.zarr").written_mask().all()


def test_unwritten_image_cannot_be_read(tmp_path):
    image_ids = make_images(tmp_path / "images", 7)
    build(tmp_path, image_ids, FakeExtractor(), time_limit_seconds=0.0)
    store = FeatureCacheStore.open(tmp_path / "features.zarr")
    with pytest.raises(KeyError):
        store.read("image05")


def test_resume_refuses_other_images_or_models(tmp_path):
    image_ids = make_images(tmp_path / "images", 4)
    build(tmp_path, image_ids, FakeExtractor())
    with pytest.raises(ValueError, match="another image list"):
        build(tmp_path, image_ids[:3], FakeExtractor())
    with pytest.raises(ValueError, match="yolo_sha256"):
        build_feature_cache(
            tmp_path / "features.zarr",
            image_ids,
            tmp_path / "images",
            FakeExtractor(),
            PARAMETERS,
            {**METADATA, "yolo_sha256": "changed"},
            progress=lambda _: None,
        )


def test_verify_passes_on_fp16_rounding_and_fails_on_real_drift(tmp_path):
    image_ids = make_images(tmp_path / "images", 5)
    build(tmp_path, image_ids, FakeExtractor())
    store = FeatureCacheStore.open(tmp_path / "features.zarr")
    passed = verify_feature_cache(store, tmp_path / "images", FakeExtractor(), 3, seed=0)
    assert passed.passed and passed.image_count == 3
    drifted = verify_feature_cache(store, tmp_path / "images", FakeExtractor(0.05), 3, seed=0)
    assert not drifted.passed
    assert drifted.maximum_absolute_difference["dino"] == pytest.approx(0.05, abs=1e-3)


def test_dino_preprocessing_shape_and_normalisation():
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    image[..., 2] = 255  # pure red in BGR
    tensor = preprocess_for_dino(image, 640, 352)
    assert tensor.shape == (3, 352, 640) and tensor.dtype == np.float32
    assert tensor[0, 0, 0] == pytest.approx((1.0 - 0.485) / 0.229, rel=1e-5)  # red channel
    assert tensor[2, 0, 0] == pytest.approx((0.0 - 0.406) / 0.225, rel=1e-5)  # blue channel
