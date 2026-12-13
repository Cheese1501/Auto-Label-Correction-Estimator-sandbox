"""Controlled test sets of the retake: good / bad images and corrupted variants.

Offline evaluation only: GT picks the images (per-image F1 of the YOLO pre-label) and scores
the corrupted variants. Nothing here feeds features, gate, policy or decide.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alce.configuration import load_configuration
from alce.data.schema import TARGETS_SCHEMA
from alce.matching.taxonomy import MatchingParameters
from alce.simulator.corruption import BOX_COLUMNS
from alce.simulator.cost import CostProfile
from alce.simulator.targets import build_image_targets, hidden_flags

SET_GOOD = "good"
SET_BAD = "bad"
CONDITION_COLUMNS = ["weather", "time_of_day", "scene"]


@dataclass(frozen=True)
class SelectionParameters:
    good_minimum_f1: float = 0.9
    bad_maximum_f1: float = 0.4
    images_per_set: int = 200
    object_count_strata: int = 3
    seed: int = 42

    def __post_init__(self):
        if not 0.0 <= self.bad_maximum_f1 < self.good_minimum_f1 <= 1.0:
            raise ValueError("need 0 <= bad_maximum_f1 < good_minimum_f1 <= 1")
        if self.images_per_set < 1 or self.object_count_strata < 1:
            raise ValueError("images_per_set and object_count_strata must be >= 1")

    @classmethod
    def from_configuration(cls) -> SelectionParameters:
        values = load_configuration("controlled_sets")["selection"]
        return cls(
            good_minimum_f1=float(values["good_minimum_f1"]),
            bad_maximum_f1=float(values["bad_maximum_f1"]),
            images_per_set=int(values["images_per_set"]),
            object_count_strata=int(values["object_count_strata"]),
            seed=int(values["seed"]),
        )


def stratified_sample(
    candidates: pd.DataFrame, count: int, strata: int, generator: np.random.Generator
) -> pd.DataFrame:
    """Up to `count` rows spread evenly over object-count quantile strata (n_gt)."""
    if len(candidates) <= count:
        return candidates
    ranks = candidates["n_gt"].rank(method="first")
    stratum = np.minimum((ranks - 1) * strata // len(candidates), strata - 1).astype(int)
    per_stratum = [count // strata + (index < count % strata) for index in range(strata)]
    picked = []
    leftover = []
    for index in range(strata):
        members = candidates.index[stratum == index].to_numpy().copy()
        generator.shuffle(members)
        picked.extend(members[: per_stratum[index]])
        leftover.extend(members[per_stratum[index] :])
    shortfall = count - len(picked)
    if shortfall > 0:
        generator.shuffle(leftover)
        picked.extend(leftover[:shortfall])
    return candidates.loc[sorted(picked)]


def select_controlled_images(
    targets: pd.DataFrame, manifest: pd.DataFrame, parameters: SelectionParameters
) -> pd.DataFrame:
    """Good (f1_50 >= good_minimum_f1) and bad (f1_50 <= bad_maximum_f1) images with GT.

    Good images are spread over object-count strata so that crowded scenes are present; bad
    images are drawn at random and keep their weather / time / scene for the report."""
    generator = np.random.default_rng(parameters.seed)
    with_objects = targets[targets["n_gt"] > 0]
    good = stratified_sample(
        with_objects[with_objects["f1_50"] >= parameters.good_minimum_f1],
        parameters.images_per_set,
        parameters.object_count_strata,
        generator,
    ).assign(controlled_set=SET_GOOD)
    bad = stratified_sample(
        with_objects[with_objects["f1_50"] <= parameters.bad_maximum_f1],
        parameters.images_per_set,
        1,
        generator,
    ).assign(controlled_set=SET_BAD)
    selected = pd.concat([good, bad], ignore_index=True)
    columns = ["image_id", "controlled_set", "f1_50", "n_gt", "n_pred", "effort", "effort_level"]
    conditions = [name for name in CONDITION_COLUMNS if name in manifest.columns]
    return selected[columns].merge(
        manifest[["image_id", "width", "height", *conditions]], on="image_id", how="left"
    )


def build_corrupted_targets(
    corrupted: pd.DataFrame,
    variants: pd.DataFrame,
    ground_truth: pd.DataFrame,
    parameters: MatchingParameters,
    profile: CostProfile,
) -> pd.DataFrame:
    """Targets of every corrupted variant against the GT of its source image."""
    boxes_by_variant = dict(tuple(corrupted.groupby("variant_id", sort=False)))
    ground_truth_by_image = dict(tuple(ground_truth.groupby("image_id", sort=False)))
    empty_boxes, empty_ground_truth = corrupted.iloc[0:0], ground_truth.iloc[0:0]
    target_columns = [name for name in TARGETS_SCHEMA.names if name != "image_id"]
    rows = []
    for variant in variants.itertuples(index=False):
        boxes = boxes_by_variant.get(variant.variant_id, empty_boxes)
        image_ground_truth = ground_truth_by_image.get(variant.image_id, empty_ground_truth)
        target = build_image_targets(
            boxes[BOX_COLUMNS].to_numpy(np.float64),
            boxes["class_id"].to_numpy(int).tolist(),
            image_ground_truth[BOX_COLUMNS].to_numpy(np.float64),
            image_ground_truth["class_id"].to_numpy(int).tolist(),
            parameters,
            profile,
            ground_truth_hidden=hidden_flags(image_ground_truth),
        )
        rows.append({**variant._asdict(), **{name: target[name] for name in target_columns}})
    return pd.DataFrame(rows, columns=[*variants.columns, *target_columns])
