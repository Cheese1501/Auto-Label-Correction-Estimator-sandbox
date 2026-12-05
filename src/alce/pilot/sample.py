"""Stratified sampling for the pilot and the other splits (PROJECT_PLAN §9 P1-T4).

Stratum = time of day x weather x box-density tertile. Density is `n_gt` from
targets.parquet (GT excluding ignore regions; decision 2026-12-06).
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

DENSITY_TERTILE_NAMES = ("low", "mid", "high")
STRATUM_SEPARATOR = "|"


def compute_density_tertiles(ground_truth_counts: Sequence[int]) -> list[str]:
    """Label each value low / mid / high by the 1/3 and 2/3 quantiles (ties stay together)."""
    values = np.asarray(ground_truth_counts, dtype=np.float64)
    lower_threshold, upper_threshold = np.quantile(values, [1 / 3, 2 / 3])
    labels = np.where(
        values <= lower_threshold,
        DENSITY_TERTILE_NAMES[0],
        np.where(values <= upper_threshold, DENSITY_TERTILE_NAMES[1], DENSITY_TERTILE_NAMES[2]),
    )
    return labels.tolist()


def assign_strata(
    image_ids: Sequence[str],
    times_of_day: Sequence[str],
    weathers: Sequence[str],
    ground_truth_counts: Sequence[int],
) -> dict[str, str]:
    """image_id -> "timeofday|weather|density"."""
    density_tertiles = compute_density_tertiles(ground_truth_counts)
    return {
        image_id: STRATUM_SEPARATOR.join((time_of_day, weather, density))
        for image_id, time_of_day, weather, density in zip(
            image_ids, times_of_day, weathers, density_tertiles, strict=True
        )
    }


def stratified_sample(
    image_ids: Sequence[str],
    strata: Mapping[str, str],
    count: int,
    random_generator: np.random.Generator,
) -> list[str]:
    """Draw `count` ids with per-stratum sizes proportional to the population
    (largest remainder; ties broken at random). Result is sorted and does not
    depend on the order of `image_ids`."""
    members_by_stratum: dict[str, list[str]] = defaultdict(list)
    for image_id in sorted(set(image_ids)):
        members_by_stratum[strata[image_id]].append(image_id)
    total = sum(len(members) for members in members_by_stratum.values())
    if not 0 <= count <= total:
        raise ValueError(f"cannot draw {count} images from {total}")

    stratum_names = sorted(members_by_stratum)
    stratum_sizes = np.array([len(members_by_stratum[name]) for name in stratum_names])
    quotas = stratum_sizes * count / total
    allocation = np.floor(quotas).astype(int)
    remainders = quotas - allocation
    tie_breakers = random_generator.random(len(stratum_names))
    largest_remainder_first = np.lexsort((tie_breakers, -remainders))
    allocation[largest_remainder_first[: count - int(allocation.sum())]] += 1

    selected: list[str] = []
    for stratum_name, stratum_count in zip(stratum_names, allocation, strict=True):
        members = members_by_stratum[stratum_name]
        chosen_positions = random_generator.choice(len(members), size=stratum_count, replace=False)
        selected.extend(members[position] for position in chosen_positions)
    return sorted(selected)


def pilot_measurement_order(pilot_image_ids: Sequence[str], seed: int) -> list[str]:
    """Random measurement order for the single pilot wave (§3): stopping early (>= 600)
    still leaves a random subset. Hash-based so it never depends on library versions."""
    return sorted(
        set(pilot_image_ids),
        key=lambda image_id: hashlib.sha256(f"{seed}:{image_id}".encode()).hexdigest(),
    )
