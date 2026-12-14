"""Feature extraction stage -> features parquet parts (PROJECT_PLAN §7.1 step 5).

Resumable: the image list is cut into parts; a part file is written atomically and skipped on
restart. Each row: image_id, feature_version, handcrafted columns, and (when enabled) DINOv3
global + dense columns. Features never read GT or targets.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as parquet
from PIL import Image

from alce.features.dense_pooling import dense_column_names, dense_features
from alce.features.dinov3 import global_column_names, global_features
from alce.features.handcrafted import HANDCRAFTED_FEATURE_VERSION, build_handcrafted_features
from alce.features.prelabel_context import build_prelabel_context_frame

FEATURE_GROUPS = (
    "yolo_confidence",
    "box_geometry",
    "image_statistics",
    "prelabel_context",
    "dinov3_global",
    "dinov3_dense",
    "second_opinion",  # 1280 px YOLO run vs the 640 px pre-label (features/second_opinion.py)
    "flip_opinion",  # mirrored-image YOLO run vs the pre-label (same module, TTA)
    "metadata",
    "base",  # out-of-fold base estimator outputs (fusion only)
    "jev",  # normalized Jev judgments (fusion only)
)


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def dinov3_feature_frame(
    manifest_rows: pd.DataFrame,
    prelabels: pd.DataFrame,
    runner: Callable[[list[np.ndarray]], tuple[np.ndarray, np.ndarray]],
    batch_size: int,
    with_dense: bool,
    context_ring_patches: int,
    worker_count: int = 8,
) -> pd.DataFrame:
    """`runner(images)` -> (cls (B, D), patches (B, rows, columns, D))."""
    boxes_by_image = {
        image_id: rows[["x1", "y1", "x2", "y2"]].to_numpy(np.float64)
        for image_id, rows in prelabels.groupby("image_id", sort=False)
    }
    rows = list(manifest_rows.itertuples())
    vectors = []
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : start + batch_size]
            images = list(executor.map(lambda row: load_rgb(Path(row.path)), batch_rows))
            cls_tokens, patch_grids = runner(images)
            for row, cls_token, patches in zip(batch_rows, cls_tokens, patch_grids, strict=True):
                parts = [global_features(cls_token, patches.reshape(-1, patches.shape[-1]))]
                if with_dense:
                    parts.append(
                        dense_features(
                            patches,
                            boxes_by_image.get(row.image_id, np.zeros((0, 4))),
                            row.width,
                            row.height,
                            context_ring_patches,
                        )
                    )
                vectors.append(np.concatenate(parts))
    # global = 2D + 4 values, dense = 9 + D values
    if vectors:
        embedding_size = (len(vectors[0]) - 13) // 3 if with_dense else (len(vectors[0]) - 4) // 2
    else:
        embedding_size = 0
    names = global_column_names(embedding_size) + (
        dense_column_names(embedding_size) if with_dense else []
    )
    frame = pd.DataFrame(
        np.vstack(vectors) if vectors else np.zeros((0, len(names))), columns=names
    )
    frame.insert(0, "image_id", [row.image_id for row in rows])
    return frame.astype({name: np.float32 for name in names})


def build_feature_frame(
    manifest_rows: pd.DataFrame,
    predictions: pd.DataFrame,
    prelabel_threshold: float,
    include_metadata: bool = False,
    dinov3_runner: Callable | None = None,
    dinov3_batch_size: int = 16,
    with_dense: bool = True,
    context_ring_patches: int = 1,
    second_opinion_predictions: pd.DataFrame | None = None,
    second_opinion_settings=None,
    opinion_predictions: Mapping[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Feature rows of some images: the one definition shared by `extract-features` and the
    serving API, so a served image gets exactly the columns the estimator was trained on.
    `opinion_predictions` maps an opinion kind (`second`: 1280 px, `flip`: mirrored image) to
    that run's predictions and adds its feature group; `second_opinion_predictions` is the
    same as kind `second` (with optional `second_opinion_settings`)."""
    frame = build_handcrafted_features(
        manifest_rows, predictions, prelabel_threshold, include_metadata
    )
    context_frame = build_prelabel_context_frame(manifest_rows, predictions, prelabel_threshold)
    frame = frame.merge(context_frame, on="image_id", how="left", validate="one_to_one")
    opinions = dict(opinion_predictions or {})
    if second_opinion_predictions is not None:
        opinions["second"] = second_opinion_predictions
    if opinions:
        from alce.features.second_opinion import (
            OPINION_KINDS,
            SecondOpinionSettings,
            build_second_opinion_features,
        )

        for kind in OPINION_KINDS:  # fixed order: the same columns whatever the mapping order
            if kind not in opinions:
                continue
            settings = (
                second_opinion_settings
                if kind == "second" and second_opinion_settings is not None
                else SecondOpinionSettings.from_configuration(kind)
            )
            opinion = build_second_opinion_features(
                manifest_rows["image_id"],
                predictions,
                opinions[kind],
                prelabel_threshold,
                settings,
            )
            frame = frame.merge(opinion, on="image_id", how="left", validate="one_to_one")
    if dinov3_runner is not None:
        prelabels = predictions[predictions["confidence"] >= prelabel_threshold]
        dinov3_frame = dinov3_feature_frame(
            manifest_rows,
            prelabels,
            dinov3_runner,
            dinov3_batch_size,
            with_dense,
            context_ring_patches,
        )
        frame = frame.merge(dinov3_frame, on="image_id", how="left", validate="one_to_one")
    return frame


def feature_version_of(dinov3_cache_key: str, with_dinov3: bool, with_dense: bool) -> str:
    if not with_dinov3:
        return HANDCRAFTED_FEATURE_VERSION
    return HANDCRAFTED_FEATURE_VERSION + f"+{dinov3_cache_key}" + ("+dense" if with_dense else "")


def extract_features(
    manifest_rows: pd.DataFrame,
    predictions: pd.DataFrame,
    prelabel_threshold: float,
    output_directory: Path,
    rows_per_part: int,
    include_metadata: bool = False,
    dinov3_runner: Callable | None = None,
    dinov3_cache_key: str = "",
    dinov3_batch_size: int = 16,
    with_dense: bool = True,
    context_ring_patches: int = 1,
    show_progress: bool = False,
) -> list[Path]:
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    manifest_rows = manifest_rows.sort_values("image_id").reset_index(drop=True)
    feature_version = feature_version_of(dinov3_cache_key, dinov3_runner is not None, with_dense)
    part_files = []
    stable_predictions = (
        predictions.sort_values(["image_id", "pred_id"])
        if "pred_id" in predictions
        else predictions
    )
    hashes_by_image = pd.util.hash_pandas_object(stable_predictions, index=False).to_numpy()
    hashes_by_image = pd.Series(hashes_by_image, index=stable_predictions["image_id"])
    for part_index, start in enumerate(range(0, len(manifest_rows), rows_per_part)):
        part_rows = manifest_rows.iloc[start : start + rows_per_part]
        manifest_columns = [
            name
            for name in ("image_id", "sha256", "width", "height", "scene", "weather", "time_of_day")
            if name in part_rows
        ]
        source = hashlib.sha256(
            pd.util.hash_pandas_object(part_rows[manifest_columns], index=False)
            .to_numpy()
            .tobytes()
        )
        source.update(
            hashes_by_image[hashes_by_image.index.isin(part_rows.image_id)].to_numpy().tobytes()
        )
        source.update(
            json.dumps([prelabel_threshold, include_metadata, context_ring_patches]).encode()
        )
        fingerprint = source.hexdigest()
        part_file = output_directory / f"part-{part_index:05d}.parquet"
        part_files.append(part_file)
        if part_file.exists():
            metadata = parquet.read_schema(part_file).metadata or {}
            if (
                metadata.get(b"feature_version") != feature_version.encode()
                or metadata.get(b"input_fingerprint") != fingerprint.encode()
            ):
                raise ValueError(
                    f"{part_file}: incompatible feature cache; choose a new output directory"
                )
            continue
        frame = build_feature_frame(
            part_rows,
            predictions,
            prelabel_threshold,
            include_metadata,
            dinov3_runner,
            dinov3_batch_size,
            with_dense,
            context_ring_patches,
        )
        frame.insert(1, "feature_version", feature_version)
        table = pa.Table.from_pandas(frame, preserve_index=False)
        table = table.replace_schema_metadata(
            {
                "feature_version": feature_version,
                "input_fingerprint": fingerprint,
            }
        )
        temporary = part_file.with_suffix(".tmp")
        parquet.write_table(table, temporary)
        temporary.replace(part_file)
        if show_progress:
            print(f"features {min(start + rows_per_part, len(manifest_rows))}/{len(manifest_rows)}")
    return part_files


def extract_second_opinion_features(
    image_ids,
    predictions: pd.DataFrame,
    second_predictions: pd.DataFrame,
    prelabel_threshold: float,
    settings,
    output_directory: Path,
    show_progress: bool = False,
) -> list[Path]:
    """Second-opinion feature parts (resumable, atomic writes, one version per directory)."""
    from alce.features.second_opinion import (
        SECOND_OPINION_FEATURE_VERSION,
        build_second_opinion_features,
    )

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    image_ids = sorted(image_ids)
    version = (
        f"{SECOND_OPINION_FEATURE_VERSION}+{settings.group}+{settings.image_size}"
        f"+{'flip' if settings.horizontal_flip else 'plain'}+{prelabel_threshold:g}"
    )
    part_files = []
    for part_index, start in enumerate(range(0, len(image_ids), settings.rows_per_part)):
        part_file = output_directory / f"part-{part_index:05d}.parquet"
        part_files.append(part_file)
        part_ids = image_ids[start : start + settings.rows_per_part]
        if part_file.exists():
            metadata = parquet.read_schema(part_file).metadata or {}
            if metadata.get(b"feature_version") != version.encode():
                raise ValueError(f"{part_file}: other second-opinion version; use a new directory")
            continue
        frame = build_second_opinion_features(
            part_ids,
            predictions[predictions["image_id"].isin(part_ids)],
            second_predictions[second_predictions["image_id"].isin(part_ids)],
            prelabel_threshold,
            settings,
        )
        frame.insert(1, "feature_version", version)
        table = pa.Table.from_pandas(frame, preserve_index=False)
        table = table.replace_schema_metadata({"feature_version": version})
        temporary = part_file.with_suffix(".tmp")
        parquet.write_table(table, temporary)
        temporary.replace(part_file)
        if show_progress:
            done = min(start + settings.rows_per_part, len(image_ids))
            print(f"second-opinion features {done}/{len(image_ids)}")
    return part_files


def read_features(directory: Path) -> pd.DataFrame:
    files = sorted(Path(directory).glob("part-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no feature parts in {directory}")
    frame = pd.concat([parquet.read_table(file).to_pandas() for file in files], ignore_index=True)
    if frame["image_id"].duplicated().any():
        raise ValueError(f"duplicated image ids in {directory}")
    if frame["feature_version"].isna().any() or frame["feature_version"].nunique() != 1:
        raise ValueError(f"mixed or missing feature versions in {directory}")
    return frame


def columns_of_groups(columns, groups) -> list[str]:
    unknown = set(groups) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups {sorted(unknown)}")
    return [name for name in columns if name.split("__", 1)[0] in set(groups)]
