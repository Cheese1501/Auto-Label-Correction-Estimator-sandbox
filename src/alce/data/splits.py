"""splits.json: create once, verify, and guard against leakage (PROJECT_PLAN §2 I1-I3, §7).

The five id sets are pairwise disjoint and together cover every labelled image:
pilot (pilot_train + pilot_test), calib, then stage1_val and stage1 from the rest.
`sha256` covers the sorted id lists only (not `created_at`); the frozen value is also
recorded in configs/data.yaml so a re-created or edited file is rejected.

Every train / calibration script must call `assert_no_leak()` before it runs (I3).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow as pa

from alce.configuration import configuration_directory, load_configuration
from alce.data.bdd_labels import BDDImage
from alce.pilot.sample import STRATUM_SEPARATOR, assign_strata, stratified_sample

SPLIT_NAMES = ("stage1_ids", "stage1_val_ids", "pilot_train_ids", "pilot_test_ids", "calib_ids")
SPLITS_FILE_NAME = "splits.json"
STRATUM_COMPONENT_NAMES = ("time of day", "weather", "density (n_gt tertile)")

_FROM_CONFIGURATION = object()


class LeakError(Exception):
    """Image sets that must stay apart share images (I2)."""


@dataclass(frozen=True)
class SplitParameters:
    seed: int
    pilot_image_count: int
    pilot_test_fraction: float
    calibration_image_count: int
    stage1_validation_fraction: float
    expected_sha256: str | None  # frozen checksum of the committed splits.json

    @classmethod
    def from_configuration(cls) -> SplitParameters:
        values = load_configuration("data")["splits"]
        return cls(**{field.name: values[field.name] for field in fields(cls)})


@dataclass(frozen=True)
class Splits:
    stage1_ids: tuple[str, ...]
    stage1_val_ids: tuple[str, ...]
    pilot_train_ids: tuple[str, ...]
    pilot_test_ids: tuple[str, ...]
    calib_ids: tuple[str, ...]
    created_at: str
    sha256: str

    @classmethod
    def from_id_lists(
        cls, id_lists: Mapping[str, Iterable[str]], created_at: str | None = None
    ) -> Splits:
        sorted_lists = {name: tuple(sorted(id_lists[name])) for name in SPLIT_NAMES}
        return cls(
            **sorted_lists,
            created_at=created_at or datetime.now(UTC).isoformat(timespec="seconds"),
            sha256=compute_splits_checksum(sorted_lists),
        )

    def id_lists(self) -> dict[str, tuple[str, ...]]:
        return {name: getattr(self, name) for name in SPLIT_NAMES}

    def all_image_ids(self) -> set[str]:
        return {image_id for ids in self.id_lists().values() for image_id in ids}


def compute_splits_checksum(id_lists: Mapping[str, Iterable[str]]) -> str:
    canonical = json.dumps(
        {name: sorted(id_lists[name]) for name in SPLIT_NAMES},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_splits(splits: Splits) -> None:
    """Raise LeakError on duplicated / shared ids, ValueError on a checksum mismatch."""
    id_lists = splits.id_lists()
    for name, ids in id_lists.items():
        if len(set(ids)) != len(ids):
            raise LeakError(f"{name} contains duplicated image ids")
    for first_name, second_name in combinations(SPLIT_NAMES, 2):
        shared = set(id_lists[first_name]) & set(id_lists[second_name])
        if shared:
            raise LeakError(
                f"{first_name} and {second_name} share {len(shared)} images, "
                f"e.g. {sorted(shared)[:3]}"
            )
    actual_checksum = compute_splits_checksum(id_lists)
    if actual_checksum != splits.sha256:
        raise ValueError(f"splits sha256 {splits.sha256} != content sha256 {actual_checksum}")


def build_strata(images: Sequence[BDDImage], targets: pa.Table) -> dict[str, str]:
    """image_id -> stratum from BDD attributes and `n_gt` of targets.parquet."""
    ground_truth_count_by_image = dict(
        zip(targets["image_id"].to_pylist(), targets["n_gt"].to_pylist(), strict=True)
    )
    labelled_image_ids = {image.image_id for image in images}
    if set(ground_truth_count_by_image) != labelled_image_ids:
        raise ValueError("targets.parquet does not cover exactly the labelled images")
    return assign_strata(
        [image.image_id for image in images],
        [image.time_of_day for image in images],
        [image.weather for image in images],
        [ground_truth_count_by_image[image.image_id] for image in images],
    )


def create_splits(
    strata: Mapping[str, str], parameters: SplitParameters, created_at: str | None = None
) -> Splits:
    """Stratified partition of every image in `strata` (image_id -> stratum)."""
    random_generator = np.random.default_rng(parameters.seed)
    remaining = set(strata)

    pilot_ids = stratified_sample(
        sorted(remaining), strata, parameters.pilot_image_count, random_generator
    )
    pilot_test_count = round(parameters.pilot_image_count * parameters.pilot_test_fraction)
    pilot_test_ids = stratified_sample(pilot_ids, strata, pilot_test_count, random_generator)
    pilot_train_ids = sorted(set(pilot_ids) - set(pilot_test_ids))
    remaining -= set(pilot_ids)

    calib_ids = stratified_sample(
        sorted(remaining), strata, parameters.calibration_image_count, random_generator
    )
    remaining -= set(calib_ids)

    stage1_val_count = round(len(remaining) * parameters.stage1_validation_fraction)
    stage1_val_ids = stratified_sample(
        sorted(remaining), strata, stage1_val_count, random_generator
    )
    stage1_ids = sorted(remaining - set(stage1_val_ids))

    splits = Splits.from_id_lists(
        {
            "stage1_ids": stage1_ids,
            "stage1_val_ids": stage1_val_ids,
            "pilot_train_ids": pilot_train_ids,
            "pilot_test_ids": pilot_test_ids,
            "calib_ids": calib_ids,
        },
        created_at=created_at,
    )
    validate_splits(splits)
    return splits


def default_splits_path() -> Path:
    return configuration_directory() / SPLITS_FILE_NAME


def write_splits(splits: Splits, path: Path) -> None:
    """Write splits.json; never overwrites (I1: created once)."""
    validate_splits(splits)
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; splits.json is created once (I1)")
    content = {name: list(ids) for name, ids in splits.id_lists().items()}
    content["created_at"] = splits.created_at
    content["sha256"] = splits.sha256
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(content, file, indent=1)
        file.write("\n")


def load_splits(path: Path | None = None, expected_sha256: object = _FROM_CONFIGURATION) -> Splits:
    """Read and validate splits.json. `expected_sha256` defaults to the frozen value in
    configs/data.yaml; pass None to skip that check (tests, first creation)."""
    path = Path(path) if path else default_splits_path()
    with path.open(encoding="utf-8") as file:
        content = json.load(file)
    splits = Splits(
        **{name: tuple(content[name]) for name in SPLIT_NAMES},
        created_at=content["created_at"],
        sha256=content["sha256"],
    )
    validate_splits(splits)
    if expected_sha256 is _FROM_CONFIGURATION:
        expected_sha256 = SplitParameters.from_configuration().expected_sha256
    if expected_sha256 is not None and splits.sha256 != expected_sha256:
        raise ValueError(f"{path}: sha256 {splits.sha256} != frozen sha256 {expected_sha256} (I1)")
    return splits


def assert_no_leak(
    fitting_image_ids: Iterable[str],
    splits: Splits | None = None,
    forbidden_split_names: Sequence[str] = ("pilot_test_ids",),
) -> None:
    """Raise LeakError if any image used for fitting (training, hyperparameters,
    coefficients, calibration, thresholds) lies in a forbidden split (I2, I3).
    Without `splits`, the committed splits.json is loaded and checked against its
    frozen sha256."""
    unknown = set(forbidden_split_names) - set(SPLIT_NAMES)
    if unknown:
        raise ValueError(f"unknown split names {sorted(unknown)}; expected {SPLIT_NAMES}")
    splits = splits if splits is not None else load_splits()
    validate_splits(splits)
    fitting_image_ids = set(fitting_image_ids)
    for name in forbidden_split_names:
        leaked = fitting_image_ids & set(getattr(splits, name))
        if leaked:
            raise LeakError(
                f"{len(leaked)} fitting images are in {name}, e.g. {sorted(leaked)[:3]} (I2)"
            )


def summarize_splits(splits: Splits, strata: Mapping[str, str]) -> str:
    """Sizes and stratum-component shares per split vs the whole set (P1-T4 'done' check)."""
    groups = {"all": sorted(strata)}
    groups["pilot"] = sorted((*splits.pilot_train_ids, *splits.pilot_test_ids))
    groups.update(splits.id_lists())
    column_names = list(groups)
    lines = [f"sha256: {splits.sha256}  created_at: {splits.created_at}"]
    lines.append("sizes: " + "  ".join(f"{name} {len(ids)}" for name, ids in groups.items()))

    for component_index, component_name in enumerate(STRATUM_COMPONENT_NAMES):
        shares = {
            name: _component_shares(ids, strata, component_index) for name, ids in groups.items()
        }
        values = sorted(shares["all"], key=lambda value: -shares["all"][value])
        lines.append(f"{component_name} (% of images):")
        lines.append(f"  {'':<14}" + "".join(f"{name[:15]:>16}" for name in column_names))
        for value in values:
            lines.append(
                f"  {value[:14]:<14}"
                + "".join(f"{100 * shares[name].get(value, 0.0):>16.1f}" for name in column_names)
            )
        largest_gap = max(
            abs(shares["pilot"].get(value, 0.0) - shares["all"][value]) for value in values
        )
        lines.append(f"  largest pilot vs all gap: {100 * largest_gap:.2f} percentage points")

    population_shares = _stratum_shares(groups["all"], strata)
    pilot_shares = _stratum_shares(groups["pilot"], strata)
    total_variation = 0.5 * sum(
        abs(pilot_shares.get(stratum, 0.0) - share) for stratum, share in population_shares.items()
    )
    lines.append(
        f"full strata: {len(population_shares)} in all, {len(pilot_shares)} in pilot; "
        f"total variation distance pilot vs all = {total_variation:.3f}"
    )
    return "\n".join(lines)


def _component_shares(
    image_ids: Sequence[str], strata: Mapping[str, str], component_index: int
) -> dict[str, float]:
    counts = Counter(
        strata[image_id].split(STRATUM_SEPARATOR)[component_index] for image_id in image_ids
    )
    return {value: count / len(image_ids) for value, count in counts.items()}


def _stratum_shares(image_ids: Sequence[str], strata: Mapping[str, str]) -> dict[str, float]:
    counts = Counter(strata[image_id] for image_id in image_ids)
    return {stratum: count / len(image_ids) for stratum, count in counts.items()}
