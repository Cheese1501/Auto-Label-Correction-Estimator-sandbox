"""P1-T4: splits.json creation, checksum and leak checks (PROJECT_PLAN §2 I1-I3, §11)."""

import json
from collections import Counter
from dataclasses import replace

import pytest

from alce import configuration
from alce.data.splits import (
    SPLIT_NAMES,
    LeakError,
    SplitParameters,
    Splits,
    assert_no_leak,
    compute_splits_checksum,
    create_splits,
    load_splits,
    validate_splits,
    write_splits,
)

PARAMETERS = SplitParameters(
    seed=0,
    pilot_image_count=100,
    pilot_test_fraction=0.3,
    calibration_image_count=200,
    stage1_validation_fraction=0.1,
    expected_sha256=None,
)


def _make_strata() -> dict[str, str]:
    sizes = {"daytime|clear|low": 400, "night|clear|mid": 300, "daytime|rainy|high": 200}
    sizes["dawn/dusk|foggy|low"] = 100
    return {
        f"{stratum}#{index:04d}": stratum
        for stratum, size in sizes.items()
        for index in range(size)
    }


STRATA = _make_strata()


def _small_splits() -> Splits:
    return Splits.from_id_lists(
        {
            "stage1_ids": ["a", "b"],
            "stage1_val_ids": ["c"],
            "pilot_train_ids": ["d", "e"],
            "pilot_test_ids": ["f"],
            "calib_ids": ["g"],
        },
        created_at="2026-12-06T00:00:00+00:00",
    )


# --- assert_no_leak (I2, I3) ---------------------------------------------------------------------


def test_assert_no_leak_raises_when_fitting_ids_touch_pilot_test():
    with pytest.raises(LeakError, match="pilot_test_ids"):
        assert_no_leak(["a", "b", "f"], splits=_small_splits())


def test_assert_no_leak_passes_for_disjoint_fitting_ids():
    assert_no_leak(["a", "b", "c", "d", "e", "g"], splits=_small_splits())


def test_assert_no_leak_checks_every_forbidden_split():
    with pytest.raises(LeakError, match="calib_ids"):
        assert_no_leak(
            ["a", "g"],
            splits=_small_splits(),
            forbidden_split_names=("pilot_test_ids", "calib_ids"),
        )


def test_assert_no_leak_rejects_unknown_split_name():
    with pytest.raises(ValueError):
        assert_no_leak(["a"], splits=_small_splits(), forbidden_split_names=("test_ids",))


def test_assert_no_leak_rejects_splits_with_overlapping_sets():
    splits = _small_splits()
    overlapping = replace(splits, pilot_train_ids=(*splits.pilot_train_ids, "f"))
    with pytest.raises(LeakError):
        assert_no_leak(["a"], splits=overlapping)


# --- validation + checksum -----------------------------------------------------------------------


def test_validate_splits_raises_on_overlap_between_sets():
    id_lists = {name: list(getattr(_small_splits(), name)) for name in SPLIT_NAMES}
    id_lists["calib_ids"].append("a")
    splits = Splits(
        **{name: tuple(ids) for name, ids in id_lists.items()},
        created_at="x",
        sha256=compute_splits_checksum(id_lists),
    )
    with pytest.raises(LeakError, match="stage1_ids.*calib_ids"):
        validate_splits(splits)


def test_validate_splits_raises_on_checksum_mismatch():
    splits = replace(_small_splits(), sha256="0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        validate_splits(splits)


def test_checksum_ignores_id_order_but_not_membership():
    id_lists = {name: list(getattr(_small_splits(), name)) for name in SPLIT_NAMES}
    reordered = {name: list(reversed(ids)) for name, ids in id_lists.items()}
    assert compute_splits_checksum(id_lists) == compute_splits_checksum(reordered)
    moved = dict(id_lists, stage1_ids=["a"], stage1_val_ids=["b", "c"])
    assert compute_splits_checksum(id_lists) != compute_splits_checksum(moved)


# --- file round trip -----------------------------------------------------------------------------


def test_write_and_load_round_trip(tmp_path):
    path = tmp_path / "splits.json"
    splits = _small_splits()
    write_splits(splits, path)
    assert load_splits(path, expected_sha256=splits.sha256) == splits
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert set(stored) == {*SPLIT_NAMES, "created_at", "sha256"}


def test_write_refuses_to_overwrite(tmp_path):
    path = tmp_path / "splits.json"
    write_splits(_small_splits(), path)
    with pytest.raises(FileExistsError):
        write_splits(_small_splits(), path)


def test_load_detects_tampered_file(tmp_path):
    path = tmp_path / "splits.json"
    write_splits(_small_splits(), path)
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["stage1_ids"].append("f")
    stored["pilot_test_ids"] = []
    path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        load_splits(path, expected_sha256=None)


def test_load_detects_unexpected_frozen_checksum(tmp_path):
    path = tmp_path / "splits.json"
    write_splits(_small_splits(), path)
    with pytest.raises(ValueError, match="frozen"):
        load_splits(path, expected_sha256="1" * 64)


# --- create_splits -------------------------------------------------------------------------------


def test_create_splits_sizes_and_partition():
    splits = create_splits(STRATA, PARAMETERS, created_at="t")
    validate_splits(splits)
    assert len(splits.pilot_train_ids) == 70
    assert len(splits.pilot_test_ids) == 30
    assert len(splits.calib_ids) == 200
    assert len(splits.stage1_val_ids) == 70  # 10% of the 700 remaining
    assert len(splits.stage1_ids) == 630
    all_ids = [image_id for name in SPLIT_NAMES for image_id in getattr(splits, name)]
    assert sorted(all_ids) == sorted(STRATA)


def test_create_splits_is_deterministic_per_seed():
    first = create_splits(STRATA, PARAMETERS, created_at="t")
    assert create_splits(STRATA, PARAMETERS, created_at="other time").sha256 == first.sha256
    assert create_splits(STRATA, replace(PARAMETERS, seed=1), created_at="t").sha256 != first.sha256


def test_create_splits_pilot_follows_population_strata():
    splits = create_splits(STRATA, PARAMETERS, created_at="t")
    pilot = (*splits.pilot_train_ids, *splits.pilot_test_ids)
    pilot_counts = Counter(STRATA[image_id] for image_id in pilot)
    population_counts = Counter(STRATA.values())
    for stratum, population_count in population_counts.items():
        expected = population_count * len(pilot) / len(STRATA)
        assert abs(pilot_counts[stratum] - expected) <= 1


def test_create_splits_rejects_too_small_population():
    with pytest.raises(ValueError):
        create_splits(dict(list(STRATA.items())[:250]), PARAMETERS, created_at="t")


def test_build_strata_uses_attributes_and_n_gt():
    import pyarrow as pa

    from alce.data.bdd_labels import BDDImage
    from alce.data.splits import build_strata

    images = [
        BDDImage("a", "a.jpg", "daytime", "clear", "city street", ()),
        BDDImage("b", "b.jpg", "night", "rainy", "highway", ()),
        BDDImage("c", "c.jpg", "daytime", "clear", "highway", ()),
    ]
    targets = pa.table({"image_id": ["c", "a", "b"], "n_gt": [9, 1, 5]})
    assert build_strata(images, targets) == {
        "a": "daytime|clear|low",
        "b": "night|rainy|mid",
        "c": "daytime|clear|high",
    }
    with pytest.raises(ValueError):
        build_strata(images[:2], targets)


# --- committed splits.json (I1)------------------------------------------------------------------


@pytest.mark.slow
def test_committed_splits_match_frozen_checksum_and_labels():
    path = configuration.configuration_directory() / "splits.json"
    if not path.is_file():
        pytest.skip("configs/splits.json not created yet")
    splits = load_splits(path)
    assert splits.sha256 == SplitParameters.from_configuration().expected_sha256
    labels_path = configuration.resolve_path("bdd_labels")
    if not labels_path.is_file():
        pytest.skip("BDD labels not available")
    from alce.data.bdd_labels import load_bdd_labels

    labelled_ids = {image.image_id for image in load_bdd_labels(labels_path)}
    assert splits.all_image_ids() == labelled_ids
