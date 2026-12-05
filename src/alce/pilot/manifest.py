"""pilot_manifest.csv: who measures which pilot image, in which branch and order (P3-T2).

Decisions P0-T7 (PROJECT_PLAN §3, §13):
  * every pilot image gets one primary measurement: 75% correct / 25% manual, the
    ratio held separately inside pilot_train and pilot_test;
  * 15% of images are measured twice in the same branch by two annotators (is_double);
  * 10% of correct images are also measured manual by ANOTHER annotator (is_both_branch);
  * a 20-image warm-up shared by every annotator, drawn from stage1_ids (never the
    pilot, I2), branch correct, split "warmup", not counted;
  * workload balanced per branch across annotators;
  * `order` is the position inside one annotator's task (warm-up / correct / manual);
    CVAT jobs are consecutive blocks of `images_per_job` images.

The file is written once and frozen by sha256, like splits.json.
"""

from __future__ import annotations

import hashlib
import io
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

from alce.configuration import configuration_directory, load_configuration
from alce.data.splits import Splits

MANIFEST_COLUMNS = (
    "image_id",
    "branch",
    "annotator",
    "order",
    "is_double",
    "is_both_branch",
    "split",
)
MANIFEST_FILE_NAME = "pilot_manifest.csv"
BRANCHES = ("correct", "manual")
SPLIT_VALUES = ("pilot_train", "pilot_test", "warmup")

_FROM_CONFIGURATION = object()


@dataclass(frozen=True)
class PilotParameters:
    seed: int
    annotators: tuple[str, ...]
    manual_fraction: float
    double_fraction: float
    both_branch_fraction: float
    warmup_image_count: int
    images_per_job: int
    cvat_server_version: str
    expected_sha256: str | None

    @classmethod
    def from_configuration(cls) -> PilotParameters:
        values = dict(load_configuration("data")["pilot"])
        values["annotators"] = tuple(values["annotators"])
        values["cvat_server_version"] = str(values["cvat_server_version"])
        return cls(**{field.name: values[field.name] for field in fields(cls)})


def job_number(order: int, images_per_job: int) -> int:
    return (int(order) - 1) // images_per_job + 1


def _hash_key(*parts: object) -> str:
    return hashlib.sha256(":".join(str(part) for part in parts).encode()).hexdigest()


def _choose(
    image_ids: Sequence[str], count: int, random_generator: np.random.Generator
) -> list[str]:
    image_ids = sorted(image_ids)
    if count > len(image_ids):
        raise ValueError(f"cannot choose {count} of {len(image_ids)} images")
    positions = random_generator.choice(len(image_ids), size=count, replace=False)
    return sorted(image_ids[position] for position in positions)


def build_pilot_manifest(
    splits: Splits,
    parameters: PilotParameters,
    warmup_candidate_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Rows = measurements. `warmup_candidate_ids` restricts the warm-up draw (must be
    inside stage1_ids); default: all stage1_ids."""
    random_generator = np.random.default_rng(parameters.seed)
    split_by_image: dict[str, str] = {}
    primary_branch: dict[str, str] = {}
    both_branch_images: set[str] = set()
    double_images: set[str] = set()

    for split_name, image_ids in (
        ("pilot_train", splits.pilot_train_ids),
        ("pilot_test", splits.pilot_test_ids),
    ):
        size = len(image_ids)
        split_by_image.update(dict.fromkeys(image_ids, split_name))
        manual = set(_choose(image_ids, round(size * parameters.manual_fraction), random_generator))
        primary_branch.update(
            {image_id: "manual" if image_id in manual else "correct" for image_id in image_ids}
        )
        correct = [image_id for image_id in image_ids if image_id not in manual]
        both = set(
            _choose(correct, round(size * parameters.both_branch_fraction), random_generator)
        )
        both_branch_images |= both
        not_both = [image_id for image_id in image_ids if image_id not in both]
        double_images |= set(
            _choose(not_both, round(size * parameters.double_fraction), random_generator)
        )

    # measurements: (image_id, branch, is_constrained); constrained rows need an annotator
    # different from the image's first measurement, so they are assigned first.
    first_rows, constrained_rows = [], []
    for image_id in sorted(primary_branch):
        branch = primary_branch[image_id]
        first_rows.append((image_id, branch))
        if image_id in double_images:
            constrained_rows.append((image_id, branch))
        if image_id in both_branch_images:
            constrained_rows.append((image_id, "manual"))

    annotators = list(parameters.annotators)
    load = {branch: dict.fromkeys(annotators, 0) for branch in BRANCHES}
    annotators_of_image: dict[str, set[str]] = defaultdict(set)
    assignments: list[tuple[str, str, str]] = []

    def assign(image_id: str, branch: str) -> None:
        eligible = [name for name in annotators if name not in annotators_of_image[image_id]]
        if not eligible:
            raise ValueError(f"no annotator left for {image_id}")
        lowest = min(load[branch][name] for name in eligible)
        candidates = [name for name in eligible if load[branch][name] == lowest]
        chosen = candidates[int(random_generator.integers(len(candidates)))]
        load[branch][chosen] += 1
        annotators_of_image[image_id].add(chosen)
        assignments.append((image_id, branch, chosen))

    # pairs first (both rows of a constrained image) while loads are still even,
    # then the free single rows even the loads out.
    paired_images = double_images | both_branch_images
    paired_rows = [row for row in first_rows if row[0] in paired_images]
    single_rows = [row for row in first_rows if row[0] not in paired_images]
    for rows in (paired_rows, constrained_rows, single_rows):
        for position in random_generator.permutation(len(rows)):
            assign(*rows[position])

    records = [
        {
            "image_id": image_id,
            "branch": branch,
            "annotator": annotator,
            "is_double": image_id in double_images,
            "is_both_branch": image_id in both_branch_images,
            "split": split_by_image[image_id],
        }
        for image_id, branch, annotator in assignments
    ]

    candidates = sorted(warmup_candidate_ids or splits.stage1_ids)
    if not set(candidates) <= set(splits.stage1_ids):
        raise ValueError("warm-up candidates must come from stage1_ids")
    warmup_ids = _choose(candidates, parameters.warmup_image_count, random_generator)
    records += [
        {
            "image_id": image_id,
            "branch": "correct",
            "annotator": annotator,
            "is_double": False,
            "is_both_branch": False,
            "split": "warmup",
        }
        for annotator in annotators
        for image_id in warmup_ids
    ]

    manifest = pd.DataFrame.from_records(records)
    is_warmup = manifest["split"].eq("warmup")
    # warm-up order is the same for everyone (comparable calibration round)
    manifest["order_key"] = [
        _hash_key(parameters.seed, "warmup", image_id)
        if warmup
        else _hash_key(parameters.seed, annotator, branch, image_id)
        for image_id, annotator, branch, warmup in zip(
            manifest["image_id"], manifest["annotator"], manifest["branch"], is_warmup, strict=True
        )
    ]
    manifest["task_rank"] = np.where(is_warmup, 0, np.where(manifest["branch"] == "correct", 1, 2))
    manifest = manifest.sort_values(["annotator", "task_rank", "order_key"], kind="stable")
    manifest["order"] = manifest.groupby(["annotator", "task_rank"]).cumcount() + 1
    manifest = manifest[list(MANIFEST_COLUMNS)].reset_index(drop=True)
    validate_pilot_manifest(manifest, splits, parameters)
    return manifest


def validate_pilot_manifest(
    manifest: pd.DataFrame, splits: Splits, parameters: PilotParameters
) -> None:
    """Raise ValueError if the manifest breaks a P0-T7 rule or touches the wrong split."""
    if list(manifest.columns) != list(MANIFEST_COLUMNS):
        raise ValueError(f"columns {list(manifest.columns)} != {list(MANIFEST_COLUMNS)}")
    if not set(manifest["branch"]) <= set(BRANCHES):
        raise ValueError("unknown branch")
    if not set(manifest["split"]) <= set(SPLIT_VALUES):
        raise ValueError("unknown split")
    if not set(manifest["annotator"]) <= set(parameters.annotators):
        raise ValueError("unknown annotator")

    expected_split = dict.fromkeys(splits.pilot_train_ids, "pilot_train")
    expected_split.update(dict.fromkeys(splits.pilot_test_ids, "pilot_test"))
    stage1 = set(splits.stage1_ids)
    for image_id, split_name in zip(manifest["image_id"], manifest["split"], strict=True):
        if split_name == "warmup":
            if image_id not in stage1:
                raise ValueError(f"warm-up image {image_id} is not in stage1_ids")
        elif expected_split.get(image_id) != split_name:
            raise ValueError(f"{image_id} is not in {split_name}")

    pilot = manifest[manifest["split"] != "warmup"]
    if set(pilot["image_id"]) != set(expected_split):
        raise ValueError("pilot rows do not cover exactly the pilot images")
    if pilot.duplicated(["image_id", "annotator"]).any():
        raise ValueError("an annotator measures the same pilot image twice")
    for image_id, rows in pilot.groupby("image_id"):
        is_double = bool(rows["is_double"].iloc[0])
        is_both = bool(rows["is_both_branch"].iloc[0])
        if rows["is_double"].nunique() > 1 or rows["is_both_branch"].nunique() > 1:
            raise ValueError(f"{image_id}: inconsistent flags")
        if is_double and is_both:
            raise ValueError(f"{image_id}: both double and both-branch")
        expected_rows = 2 if (is_double or is_both) else 1
        if len(rows) != expected_rows:
            raise ValueError(f"{image_id}: {len(rows)} rows, expected {expected_rows}")
        if is_double and rows["branch"].nunique() != 1:
            raise ValueError(f"{image_id}: double measurement across branches")
        if is_both and sorted(rows["branch"]) != ["correct", "manual"]:
            raise ValueError(f"{image_id}: both-branch needs one correct + one manual row")

    warmup = manifest[manifest["split"] == "warmup"]
    warmup_sets = [set(rows["image_id"]) for _, rows in warmup.groupby("annotator")]
    if warmup_sets and any(images != warmup_sets[0] for images in warmup_sets):
        raise ValueError("warm-up images differ between annotators")

    tasks = manifest.assign(is_warmup=manifest["split"].eq("warmup"))
    for key, rows in tasks.groupby(["annotator", "is_warmup", "branch"]):
        if sorted(rows["order"]) != list(range(1, len(rows) + 1)):
            raise ValueError(f"order of task {key} is not 1..{len(rows)}")


def _canonical_csv(manifest: pd.DataFrame) -> str:
    return manifest.to_csv(index=False, lineterminator="\n")


def compute_manifest_checksum(manifest: pd.DataFrame) -> str:
    return hashlib.sha256(_canonical_csv(manifest).encode("utf-8")).hexdigest()


def default_manifest_path() -> Path:
    return configuration_directory() / MANIFEST_FILE_NAME


def write_pilot_manifest(manifest: pd.DataFrame, path: Path) -> str:
    """Write once (never overwrites); returns the sha256 to freeze in configs/data.yaml."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; pilot_manifest.csv is created once")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_canonical_csv(manifest), encoding="utf-8", newline="\n")
    return compute_manifest_checksum(manifest)


def read_manifest_csv(text: str) -> pd.DataFrame:
    return pd.read_csv(
        io.StringIO(text),
        dtype={"image_id": str, "branch": str, "annotator": str, "order": int, "split": str},
        keep_default_na=False,
    ).astype({"is_double": bool, "is_both_branch": bool})


def load_pilot_manifest(
    path: Path | None = None, expected_sha256: object = _FROM_CONFIGURATION
) -> pd.DataFrame:
    """Read the manifest; checksum is computed on the parsed table, so line endings
    changed by git on Windows do not matter."""
    path = Path(path) if path else default_manifest_path()
    manifest = read_manifest_csv(path.read_text(encoding="utf-8"))
    if expected_sha256 is _FROM_CONFIGURATION:
        expected_sha256 = PilotParameters.from_configuration().expected_sha256
    checksum = compute_manifest_checksum(manifest)
    if expected_sha256 is not None and checksum != expected_sha256:
        raise ValueError(f"{path}: sha256 {checksum} != frozen sha256 {expected_sha256}")
    return manifest


def summarize_pilot_manifest(manifest: pd.DataFrame, images_per_job: int) -> str:
    pilot = manifest[manifest["split"] != "warmup"]
    lines = [
        f"pilot images {pilot['image_id'].nunique()}, measurements {len(pilot)} "
        f"(double images {pilot[pilot['is_double']]['image_id'].nunique()}, "
        f"both-branch images {pilot[pilot['is_both_branch']]['image_id'].nunique()}); "
        f"warm-up images {manifest[manifest['split'] == 'warmup']['image_id'].nunique()} (shared)",
        f"  {'annotator':<10}{'correct':>9}{'manual':>8}{'train':>7}{'test':>6}{'jobs':>6}",
    ]
    for annotator, rows in pilot.groupby("annotator"):
        branch_counts = rows["branch"].value_counts()
        split_counts = rows["split"].value_counts()
        job_count = sum(-(-int(count) // images_per_job) for count in branch_counts.to_numpy())
        lines.append(
            f"  {annotator:<10}{branch_counts.get('correct', 0):>9}"
            f"{branch_counts.get('manual', 0):>8}{split_counts.get('pilot_train', 0):>7}"
            f"{split_counts.get('pilot_test', 0):>6}{job_count:>6}"
        )
    return "\n".join(lines)
