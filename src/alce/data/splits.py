"""Leakage-safe split assignment (PROJECT_PLAN §3.1).

* official val -> final_test (internal test, never reported as the official benchmark);
* official train -> detector_train / detector_val / estimator_train / estimator_val /
  calibration by configured shares;
* a group (recording session = image-name prefix, merged with byte-identical files) never
  crosses splits; train groups that touch a final_test group are excluded;
* group-level stratified allocation over weather x time of day x scene x density tertile;
* MVP: `subset_fraction` < 1 keeps that share of groups in every split, the rest is "unused".

The assignment is deterministic for a seed; its sha256 can be frozen in configs/dataset.yaml.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alce.configuration import load_configuration
from alce.data.schema import SPLIT_NAMES

EXCLUDED_SPLIT = "excluded"  # train image sharing a group or file with the final test
UNUSED_SPLIT = "unused"  # outside the MVP subset
ALL_SPLIT_VALUES = (*SPLIT_NAMES, EXCLUDED_SPLIT, UNUSED_SPLIT)
DENSITY_TERTILE_NAMES = ("low", "mid", "high")


class LeakError(Exception):
    """Image sets that must stay apart share images, groups or files."""


@dataclass(frozen=True)
class SplitParameters:
    seed: int
    official_train_shares: dict[str, float]
    subset_fraction: float
    stratify_by: tuple[str, ...]
    expected_split_sha256: str | None
    group_separator: str

    @classmethod
    def from_configuration(cls) -> SplitParameters:
        dataset = load_configuration("dataset")
        splits = dataset["splits"]
        return cls(
            seed=int(splits["seed"]),
            official_train_shares={k: float(v) for k, v in splits["official_train_shares"].items()},
            subset_fraction=float(splits["subset_fraction"]),
            stratify_by=tuple(splits["stratify_by"]),
            expected_split_sha256=splits.get("expected_split_sha256"),
            group_separator=str(dataset["group_separator"]),
        )


class _UnionFind:
    def __init__(self, items: Iterable[str]):
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, first: str, second: str) -> None:
        first_root, second_root = self.find(first), self.find(second)
        if first_root != second_root:
            # smallest name wins: the group id does not depend on input order
            low, high = sorted((first_root, second_root))
            self.parent[high] = low


def assign_group_ids(image_ids: Sequence[str], sha256s: Sequence[str], separator: str) -> list[str]:
    """Session prefix groups, merged when two images have identical bytes."""
    prefixes = [image_id.split(separator)[0] for image_id in image_ids]
    union_find = _UnionFind(set(prefixes))
    first_prefix_by_hash: dict[str, str] = {}
    for prefix, sha256 in zip(prefixes, sha256s, strict=True):
        if sha256 in first_prefix_by_hash:
            union_find.union(first_prefix_by_hash[sha256], prefix)
        else:
            first_prefix_by_hash[sha256] = prefix
    return [union_find.find(prefix) for prefix in prefixes]


def density_tertiles(ground_truth_counts: Sequence[int]) -> list[str]:
    values = np.asarray(ground_truth_counts, dtype=np.float64)
    if len(values) == 0:
        return []
    lower, upper = np.quantile(values, [1 / 3, 2 / 3])
    return np.where(
        values <= lower,
        DENSITY_TERTILE_NAMES[0],
        np.where(values <= upper, DENSITY_TERTILE_NAMES[1], DENSITY_TERTILE_NAMES[2]),
    ).tolist()


def _allocate_groups(
    groups: pd.DataFrame, shares: Mapping[str, float], random_generator: np.random.Generator
) -> dict[str, str]:
    """groups: columns group_id, stratum, size. Greedy largest-deficit allocation per stratum,
    groups shuffled first, so each split gets ~its share of every stratum in images."""
    split_names = list(shares)
    share_values = np.array([shares[name] for name in split_names], dtype=np.float64)
    if share_values.min() < 0 or not np.isclose(share_values.sum(), 1.0, atol=1e-4):
        raise ValueError(f"split shares must be non-negative and sum to 1, got {dict(shares)}")
    share_values = share_values / share_values.sum()
    assignment = {}
    for _, stratum_groups in groups.sort_values("group_id").groupby("stratum", sort=True):
        order = random_generator.permutation(len(stratum_groups))
        counts = np.zeros(len(split_names))
        for position in order:
            group = stratum_groups.iloc[position]
            total = counts.sum() + group["size"]
            deficit = share_values * total - counts
            chosen = int(np.argmax(deficit))
            counts[chosen] += group["size"]
            assignment[group["group_id"]] = split_names[chosen]
    return assignment


def assign_splits(
    manifest: pd.DataFrame, ground_truth_counts: Sequence[int], parameters: SplitParameters
) -> pd.DataFrame:
    """Return a copy of the manifest with `group_id` and `split` columns."""
    manifest = manifest.copy()
    manifest["group_id"] = assign_group_ids(
        manifest["image_id"].tolist(), manifest["sha256"].tolist(), parameters.group_separator
    )
    attribute_columns = [name for name in parameters.stratify_by if name != "density"]
    strata = manifest[attribute_columns].astype(str).agg("|".join, axis=1)
    if "density" in parameters.stratify_by:
        density = pd.Series(index=manifest.index, dtype=object)
        for _, rows in manifest.groupby("official_split"):
            density.loc[rows.index] = density_tertiles(
                np.asarray(ground_truth_counts)[manifest.index.get_indexer(rows.index)]
            )
        strata = strata + "|" + density.astype(str)
    manifest["_stratum"] = strata
    random_generator = np.random.default_rng(parameters.seed)

    test_mask = manifest["official_split"] == "val"
    test_groups = set(manifest.loc[test_mask, "group_id"])
    manifest["split"] = None
    leaked = ~test_mask & manifest["group_id"].isin(test_groups)
    manifest.loc[leaked, "split"] = EXCLUDED_SPLIT

    fraction = parameters.subset_fraction
    if not 0 < fraction <= 1:
        raise ValueError("subset_fraction must be in (0, 1]")
    pools = {
        "test": (test_mask, {"final_test": fraction}),
        "train": (
            ~test_mask & ~leaked,
            {name: share * fraction for name, share in parameters.official_train_shares.items()},
        ),
    }
    for pool_mask, shares in pools.values():
        if fraction < 1:
            shares = {**shares, UNUSED_SPLIT: 1 - sum(shares.values())}
        rows = manifest[pool_mask]
        if rows.empty:
            continue
        groups = (
            rows.sort_values("image_id")
            .groupby("group_id", sort=True)
            .agg(stratum=("_stratum", "first"), size=("image_id", "size"))
            .reset_index()
        )
        allocation = _allocate_groups(groups, shares, random_generator)
        manifest.loc[pool_mask, "split"] = rows["group_id"].map(allocation)
    manifest = manifest.drop(columns="_stratum")
    check_split_integrity(manifest)
    return manifest


def split_assignment_sha256(manifest: pd.DataFrame) -> str:
    lines = sorted(f"{row.image_id}\t{row.split}" for row in manifest.itertuples())
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def check_split_integrity(manifest: pd.DataFrame) -> None:
    """Raise LeakError if an image, group or identical file spans two used splits."""
    unknown = set(manifest["split"].dropna()) - set(ALL_SPLIT_VALUES)
    if unknown or manifest["split"].isna().any():
        raise ValueError(f"invalid split values: {sorted(map(str, unknown))} or missing")
    if manifest["image_id"].duplicated().any():
        raise LeakError("duplicated image ids in the manifest")
    used = manifest[manifest["split"].isin(SPLIT_NAMES)]
    for column in ("group_id", "sha256"):
        splits_per_value = used.groupby(column)["split"].nunique()
        crossing = splits_per_value[splits_per_value > 1]
        if len(crossing):
            raise LeakError(
                f"{len(crossing)} {column} values span several splits, e.g. "
                f"{crossing.index[:3].tolist()}"
            )


def image_ids_of(manifest: pd.DataFrame, split_name: str) -> list[str]:
    if split_name not in SPLIT_NAMES:
        raise ValueError(f"unknown split '{split_name}'; expected one of {SPLIT_NAMES}")
    return sorted(manifest.loc[manifest["split"] == split_name, "image_id"])


def assert_no_leak(
    fitting_image_ids: Iterable[str], manifest: pd.DataFrame, forbidden_splits: Sequence[str]
) -> None:
    """Raise LeakError if any image used for fitting lies in a forbidden split."""
    split_by_image = dict(zip(manifest["image_id"], manifest["split"], strict=True))
    fitting = set(fitting_image_ids)
    unknown = fitting - set(split_by_image)
    if unknown:
        raise LeakError(f"{len(unknown)} fitting images are not in the manifest")
    leaked = [image_id for image_id in fitting if split_by_image[image_id] in forbidden_splits]
    if leaked:
        raise LeakError(
            f"{len(leaked)} fitting images are in forbidden splits {list(forbidden_splits)}, "
            f"e.g. {sorted(leaked)[:3]}"
        )


def summarize_splits(manifest: pd.DataFrame) -> str:
    lines = [f"split sha256: {split_assignment_sha256(manifest)}"]
    counts = manifest["split"].value_counts()
    lines.append(
        "images: " + ", ".join(f"{name} {int(counts.get(name, 0))}" for name in ALL_SPLIT_VALUES)
    )
    for attribute in ("time_of_day", "weather"):
        shares = defaultdict(dict)
        for split_name, rows in manifest.groupby("split"):
            for value, share in rows[attribute].value_counts(normalize=True).items():
                shares[value][split_name] = share
        lines.append(f"{attribute} (% of images per split):")
        for value in sorted(shares):
            cells = "  ".join(
                f"{name} {100 * shares[value].get(name, 0.0):5.1f}"
                for name in SPLIT_NAMES
                if name in counts
            )
            lines.append(f"  {value:<14} {cells}")
    return "\n".join(lines)
