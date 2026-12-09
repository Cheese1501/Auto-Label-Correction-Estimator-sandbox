"""Inventory BDD100K images and labels -> manifest rows + normalized GT (PROJECT_PLAN §3.2).

Checks: every labelled image exists and is readable, boxes are clipped to the image and
degenerate boxes (zero width or height after clipping) are dropped and counted, image ids are
unique across the official splits. Images without any valid box are kept: an empty image is not
a missing label. GT counts and attributes never become inference features here.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from alce.data.bdd_labels import BDDImage
from alce.data.schema import CLASS_ID_BY_NAME, GROUND_TRUTH_SCHEMA


@dataclass
class PreparationReport:
    images_per_official_split: dict[str, int] = field(default_factory=dict)
    image_files_found_per_official_split: dict[str, int] = field(default_factory=dict)
    file_names_in_several_folders: int = 0
    missing_image_files: list[str] = field(default_factory=list)
    clipped_boxes: int = 0
    dropped_degenerate_boxes: int = 0
    images_without_boxes: int = 0
    boxes_per_class: dict[str, int] = field(default_factory=dict)

    def missing_fraction(self) -> float:
        labelled = sum(self.images_per_official_split.values())
        return len(self.missing_image_files) / labelled if labelled else 0.0

    def summary(self) -> str:
        lines = [
            "images per official split: "
            + ", ".join(
                f"{name} {count}" for name, count in self.images_per_official_split.items()
            ),
            "image files found on disk: "
            + ", ".join(
                f"{name} {count}"
                for name, count in self.image_files_found_per_official_split.items()
            ),
            f"labelled file names found in several folders: {self.file_names_in_several_folders}",
            f"missing image files (skipped): {len(self.missing_image_files)}"
            + (f", e.g. {self.missing_image_files[:3]}" if self.missing_image_files else ""),
            f"boxes clipped to the image: {self.clipped_boxes}",
            f"degenerate boxes dropped: {self.dropped_degenerate_boxes}",
            f"images without any valid box (kept): {self.images_without_boxes}",
            "boxes per class: "
            + ", ".join(f"{name} {count}" for name, count in self.boxes_per_class.items()),
        ]
        return "\n".join(lines)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_image_information(path: Path) -> tuple[str, int, int]:
    """(sha256, width, height); raises if the file is not a readable image."""
    with Image.open(path) as image:
        width, height = image.size
        image.verify()
    return file_sha256(path), int(width), int(height)


def clean_boxes(image: BDDImage, width: int, height: int, report: PreparationReport) -> list[dict]:
    rows = []
    for box_index, box in enumerate(image.boxes):
        original = np.array([box.x1, box.y1, box.x2, box.y2], dtype=np.float64)
        if not np.isfinite(original).all():
            report.dropped_degenerate_boxes += 1
            continue
        clipped = original.copy()
        clipped[[0, 2]] = clipped[[0, 2]].clip(0, width)
        clipped[[1, 3]] = clipped[[1, 3]].clip(0, height)
        if not np.allclose(clipped, original):
            report.clipped_boxes += 1
        if clipped[2] - clipped[0] <= 0 or clipped[3] - clipped[1] <= 0:
            report.dropped_degenerate_boxes += 1
            continue
        rows.append(
            {
                "image_id": image.image_id,
                "box_index": box_index,
                "x1": clipped[0],
                "y1": clipped[1],
                "x2": clipped[2],
                "y2": clipped[3],
                "class_id": CLASS_ID_BY_NAME[box.category],
                "occluded": box.occluded,
                "truncated": box.truncated,
            }
        )
    return rows


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def index_image_files(directory: Path) -> dict[str, list[Path]]:
    """File name -> every path of that name under `directory`, subfolders included.

    Labels only carry the file name, and some BDD100K copies rearrange the folders: the
    Kaggle copy solesensei_bdd100k spreads train images over train/, test/trainA, test/trainB
    and others. Point bdd_images_* at the common root and the index finds them all.
    """
    import os

    index: dict[str, list[Path]] = {}
    for folder, _, names in os.walk(directory):
        for name in names:
            if name.lower().endswith(IMAGE_SUFFIXES):
                index.setdefault(name, []).append(Path(folder) / name)
    return index


def choose_image_path(paths: Sequence[Path], official_split: str) -> Path:
    """Among files of the same name, prefer one inside a folder named after the official
    split (train / val), then one inside a folder starting with it (trainA), then the first
    in sorted order, so the choice is deterministic."""
    ordered = sorted(paths, key=str)
    for path in ordered:
        if official_split in path.parent.parts:
            return path
    for path in ordered:
        if any(part.startswith(official_split) for part in path.parent.parts):
            return path
    return ordered[0]


def build_manifest_and_ground_truth(
    images_by_official_split: Mapping[str, Sequence[BDDImage]],
    image_directories: Mapping[str, Path],
    worker_count: int = 8,
    show_progress: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, PreparationReport]:
    """Manifest rows without `split` / `group_id` (added by splits.py) and the GT table."""
    report = PreparationReport()
    seen_ids: set[str] = set()
    jobs: list[tuple[str, BDDImage, Path | None]] = []
    indexes: dict[Path, dict[str, list[Path]]] = {}
    for official_split, images in images_by_official_split.items():
        directory = Path(image_directories[official_split])
        if directory not in indexes:  # train and val may share one root folder
            indexes[directory] = index_image_files(directory)
        files = indexes[directory]
        report.image_files_found_per_official_split[official_split] = len(files)
        report.images_per_official_split[official_split] = len(images)
        for image in images:
            if image.image_id in seen_ids:
                raise ValueError(f"image id {image.image_id} appears in two official splits")
            seen_ids.add(image.image_id)
            candidates = files.get(image.file_name)
            if candidates and len(candidates) > 1:
                report.file_names_in_several_folders += 1
            chosen = choose_image_path(candidates, official_split) if candidates else None
            jobs.append((official_split, image, chosen))

    def inspect(job):
        _, image, path = job
        if path is None:
            return None
        return read_image_information(path)

    manifest_rows, ground_truth_rows = [], []
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        for index, (job, information) in enumerate(
            zip(jobs, executor.map(inspect, jobs), strict=True), start=1
        ):
            official_split, image, image_path = job
            if show_progress and (index % 5000 == 0 or index == len(jobs)):
                print(f"inspected {index}/{len(jobs)} images", flush=True)
            if information is None:
                report.missing_image_files.append(image.file_name)
                continue
            sha256, width, height = information
            boxes = clean_boxes(image, width, height, report)
            if not boxes:
                report.images_without_boxes += 1
            ground_truth_rows.extend(boxes)
            manifest_rows.append(
                {
                    "image_id": image.image_id,
                    "path": str(image_path),
                    "official_split": official_split,
                    "width": width,
                    "height": height,
                    "weather": image.weather,
                    "scene": image.scene,
                    "time_of_day": image.time_of_day,
                    "sha256": sha256,
                }
            )
    manifest = pd.DataFrame(manifest_rows)
    ground_truth = pd.DataFrame(ground_truth_rows, columns=GROUND_TRUTH_SCHEMA.names)
    class_counts = Counter(ground_truth["class_id"].tolist())
    report.boxes_per_class = {
        name: class_counts.get(class_id, 0) for name, class_id in CLASS_ID_BY_NAME.items()
    }
    return manifest, ground_truth, report


def ground_truth_count_per_image(manifest: pd.DataFrame, ground_truth: pd.DataFrame) -> pd.Series:
    counts = ground_truth.groupby("image_id").size()
    return counts.reindex(manifest["image_id"], fill_value=0).set_axis(manifest.index)


def relocate_image_paths(
    manifest: pd.DataFrame, image_directory_by_official_split: Mapping[str, Path]
) -> pd.DataFrame:
    """Point `path` at the image folders of the current environment.

    The manifest stores the paths seen by `prepare` (often /kaggle/input/...). BDD images sit
    flat in one folder per official split, so a path is rebuilt as <folder>/<file name>. Paths
    whose folder exists here are kept as they are; the image identity is still checked by
    sha256 wherever an image is read for a model.
    """
    relocated = manifest.copy()
    stored = relocated["path"].astype(str)
    # PurePosixPath and PureWindowsPath both split "/"; Windows also splits "\"
    folders = stored.map(lambda value: str(_pure_path(value).parent))
    names = stored.map(lambda value: _pure_path(value).name)
    folder_exists = {folder: Path(folder).is_dir() for folder in folders.unique()}
    for official_split, directory in image_directory_by_official_split.items():
        rows = (relocated["official_split"] == official_split) & ~folders.map(folder_exists)
        if not rows.any():
            continue
        rebuilt = [Path(directory) / name for name in names[rows]]
        if Path(directory).is_dir() and not all(path.is_file() for path in rebuilt[:20]):
            index = index_image_files(Path(directory))  # images sit in subfolders here
            rebuilt = [
                choose_image_path(index[path.name], official_split) if path.name in index else path
                for path in rebuilt
            ]
        relocated.loc[rows, "path"] = [str(path) for path in rebuilt]
    return relocated


def _pure_path(value: str):
    from pathlib import PurePosixPath, PureWindowsPath

    return PureWindowsPath(value) if "\\" in value else PurePosixPath(value)
