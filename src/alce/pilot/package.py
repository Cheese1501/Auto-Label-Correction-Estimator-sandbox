"""Per-annotator pilot package, built by the lead and sent to each member (P3-T2).

Members need neither the BDD dataset nor yolo_preds.parquet. A package folder holds:
  warmup/ correct/ manual/   images renamed "<order:04d>_<image_id>.jpg", so CVAT's
                             lexicographical sorting reproduces the manifest order
  prelabels.json             {image_id: [[cx, cy, w, h, bdd_cls], ...]} (normalised), for
                             the warm-up and correct images only (manual starts empty)
  manifest.csv               this annotator's manifest rows
  package.json               annotator, images per job, CVAT version, manifest sha256
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa

from alce.pilot.manifest import compute_manifest_checksum

TASK_KINDS = ("warmup", "correct", "manual")
PRELABELS_FILE_NAME = "prelabels.json"
PACKAGE_FILE_NAME = "package.json"
MANIFEST_FILE_NAME = "manifest.csv"


@dataclass(frozen=True)
class PackageInformation:
    annotator: str
    images_per_job: int
    cvat_server_version: str
    manifest_sha256: str
    image_counts: dict[str, int]


def task_kind(split: str, branch: str) -> str:
    return "warmup" if split == "warmup" else branch


def packaged_file_name(order: int, image_id: str) -> str:
    return f"{int(order):04d}_{image_id}.jpg"


def image_id_from_packaged_file_name(file_name: str) -> str:
    return Path(file_name).stem.split("_", 1)[1]


def collect_prelabels(yolo_predictions: pa.Table, image_ids: set[str]) -> dict[str, list]:
    predictions = yolo_predictions.to_pandas()
    prelabels = predictions[predictions["is_prelabel"] & predictions["image_id"].isin(image_ids)]
    boxes: dict[str, list] = {image_id: [] for image_id in sorted(image_ids)}
    for row in prelabels.sort_values(["image_id", "box_id"]).itertuples():
        boxes[row.image_id].append(
            [
                round(float(row.cx), 6),
                round(float(row.cy), 6),
                round(float(row.w), 6),
                round(float(row.h), 6),
                row.bdd_cls,
            ]
        )
    return boxes


def build_annotator_package(
    manifest: pd.DataFrame,
    annotator: str,
    images_directory: Path,
    yolo_predictions: pa.Table,
    output_directory: Path,
    images_per_job: int,
    cvat_server_version: str,
) -> Path:
    """Write the package folder `<output_directory>/<annotator>` and return its path."""
    rows = manifest[manifest["annotator"] == annotator]
    if rows.empty:
        raise ValueError(f"annotator '{annotator}' has no rows in the manifest")
    package_directory = Path(output_directory) / annotator
    if package_directory.exists():
        raise FileExistsError(f"{package_directory} exists; remove it to rebuild")

    image_counts = {}
    for kind in TASK_KINDS:
        kind_rows = rows[
            [
                task_kind(split, branch) == kind
                for split, branch in zip(rows["split"], rows["branch"], strict=True)
            ]
        ]
        image_counts[kind] = len(kind_rows)
        target = package_directory / kind
        target.mkdir(parents=True, exist_ok=True)
        for row in kind_rows.itertuples():
            source = Path(images_directory) / f"{row.image_id}.jpg"
            if not source.is_file():
                raise FileNotFoundError(source)
            shutil.copy2(source, target / packaged_file_name(row.order, row.image_id))

    prelabel_image_ids = set(rows[rows["branch"] == "correct"]["image_id"])
    prelabels = collect_prelabels(yolo_predictions, prelabel_image_ids)
    (package_directory / PRELABELS_FILE_NAME).write_text(json.dumps(prelabels), encoding="utf-8")
    rows.to_csv(package_directory / MANIFEST_FILE_NAME, index=False, lineterminator="\n")
    information = PackageInformation(
        annotator=annotator,
        images_per_job=images_per_job,
        cvat_server_version=cvat_server_version,
        manifest_sha256=compute_manifest_checksum(manifest),
        image_counts=image_counts,
    )
    (package_directory / PACKAGE_FILE_NAME).write_text(
        json.dumps(information.__dict__, indent=1), encoding="utf-8"
    )
    return package_directory


def read_package_information(package_directory: Path) -> PackageInformation:
    values = json.loads((Path(package_directory) / PACKAGE_FILE_NAME).read_text(encoding="utf-8"))
    return PackageInformation(**values)


def zip_package(package_directory: Path) -> Path:
    package_directory = Path(package_directory)
    archive = shutil.make_archive(
        str(package_directory),
        "zip",
        root_dir=package_directory.parent,
        base_dir=package_directory.name,
    )
    return Path(archive)
