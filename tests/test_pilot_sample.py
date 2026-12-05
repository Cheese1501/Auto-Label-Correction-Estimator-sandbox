"""P1-T4: stratified sampling helpers (PROJECT_PLAN §9 P1-T4)."""

from collections import Counter

import numpy as np
import pytest

from alce.pilot.sample import (
    assign_strata,
    compute_density_tertiles,
    pilot_measurement_order,
    stratified_sample,
)


def test_density_tertiles_split_by_quantiles():
    labels = compute_density_tertiles([0, 1, 2, 3, 4, 5, 6, 7, 8])
    assert labels == ["low"] * 3 + ["mid"] * 3 + ["high"] * 3


def test_density_tertiles_with_ties_keep_equal_values_together():
    labels = compute_density_tertiles([2, 2, 2, 2, 5, 9])
    assert len(set(labels[:4])) == 1
    assert labels[-1] == "high"


def test_assign_strata_combines_attributes():
    strata = assign_strata(
        image_ids=["a", "b", "c"],
        times_of_day=["daytime", "night", "daytime"],
        weathers=["clear", "rainy", "clear"],
        ground_truth_counts=[1, 5, 9],
    )
    assert strata == {"a": "daytime|clear|low", "b": "night|rainy|mid", "c": "daytime|clear|high"}


def _make_strata(sizes: dict[str, int]) -> dict[str, str]:
    return {
        f"{stratum}-{index:04d}": stratum
        for stratum, size in sizes.items()
        for index in range(size)
    }


def test_stratified_sample_is_proportional():
    strata = _make_strata({"a": 60, "b": 30, "c": 10})
    selected = stratified_sample(list(strata), strata, 10, np.random.default_rng(0))
    assert Counter(strata[image_id] for image_id in selected) == {"a": 6, "b": 3, "c": 1}


def test_stratified_sample_largest_remainder_hits_exact_count():
    strata = _make_strata({"a": 7, "b": 7, "c": 7})
    selected = stratified_sample(list(strata), strata, 10, np.random.default_rng(0))
    counts = Counter(strata[image_id] for image_id in selected)
    assert len(selected) == len(set(selected)) == 10
    assert sorted(counts.values()) == [3, 3, 4]


def test_stratified_sample_is_deterministic_and_independent_of_input_order():
    strata = _make_strata({"a": 50, "b": 20})
    image_ids = list(strata)
    first = stratified_sample(image_ids, strata, 15, np.random.default_rng(3))
    second = stratified_sample(image_ids[::-1], strata, 15, np.random.default_rng(3))
    assert first == second


def test_stratified_sample_rejects_too_large_count():
    strata = _make_strata({"a": 3})
    with pytest.raises(ValueError):
        stratified_sample(list(strata), strata, 4, np.random.default_rng(0))


def test_pilot_measurement_order_is_deterministic_permutation():
    image_ids = [f"image-{index}" for index in range(50)]
    order = pilot_measurement_order(image_ids, seed=0)
    assert sorted(order) == sorted(image_ids)
    assert order != sorted(image_ids)
    assert order == pilot_measurement_order(list(reversed(image_ids)), seed=0)
    assert order != pilot_measurement_order(image_ids, seed=1)
