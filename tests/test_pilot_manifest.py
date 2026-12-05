"""P3-T2: pilot_manifest.csv (decisions P0-T7, PROJECT_PLAN §3, §7)."""

from collections import Counter
from dataclasses import replace

import pandas as pd
import pytest

from alce.data.splits import Splits
from alce.pilot.manifest import (
    MANIFEST_COLUMNS,
    PilotParameters,
    build_pilot_manifest,
    compute_manifest_checksum,
    job_number,
    load_pilot_manifest,
    validate_pilot_manifest,
    write_pilot_manifest,
)

ANNOTATORS = ("hieu", "huy", "chi", "ducanh", "khai")
PARAMETERS = PilotParameters(
    seed=0,
    annotators=ANNOTATORS,
    manual_fraction=0.25,
    double_fraction=0.15,
    both_branch_fraction=0.10,
    warmup_image_count=20,
    images_per_job=50,
    cvat_server_version="2.74.1",
    expected_sha256=None,
)


def _splits() -> Splits:
    image_ids = [f"image-{index:05d}" for index in range(3000)]
    return Splits.from_id_lists(
        {
            "stage1_ids": image_ids[:1600],
            "stage1_val_ids": image_ids[1600:1800],
            "pilot_train_ids": image_ids[1800:2500],
            "pilot_test_ids": image_ids[2500:2800],
            "calib_ids": image_ids[2800:],
        },
        created_at="t",
    )


SPLITS = _splits()


def _primary_rows(manifest: pd.DataFrame) -> pd.DataFrame:
    """One row per pilot image: its primary measurement (both-branch images: correct)."""
    pilot = manifest[manifest["split"] != "warmup"]
    pilot = pilot[~(pilot["is_both_branch"] & (pilot["branch"] == "manual"))]
    return pilot.drop_duplicates("image_id")


@pytest.fixture(scope="module")
def manifest() -> pd.DataFrame:
    return build_pilot_manifest(SPLITS, PARAMETERS)


def test_columns_and_validation(manifest):
    assert list(manifest.columns) == list(MANIFEST_COLUMNS)
    validate_pilot_manifest(manifest, SPLITS, PARAMETERS)


def test_every_pilot_image_has_exactly_one_primary_measurement(manifest):
    primary = _primary_rows(manifest)
    assert sorted(primary["image_id"]) == sorted((*SPLITS.pilot_train_ids, *SPLITS.pilot_test_ids))


def test_measurement_counts(manifest):
    pilot = manifest[manifest["split"] != "warmup"]
    assert len(pilot) == 1000 + 150 + 100
    primary = _primary_rows(manifest)
    assert Counter(primary["branch"]) == {"correct": 750, "manual": 250}
    assert pilot[pilot["is_double"]]["image_id"].nunique() == 150
    assert pilot[pilot["is_both_branch"]]["image_id"].nunique() == 100


def test_branch_ratio_holds_in_train_and_test(manifest):
    primary = _primary_rows(manifest)
    for split_name, size in (("pilot_train", 700), ("pilot_test", 300)):
        rows = primary[primary["split"] == split_name]
        assert len(rows) == size
        assert (rows["branch"] == "manual").sum() == round(size * 0.25)


def test_double_measurements_use_two_annotators_same_branch(manifest):
    pilot = manifest[manifest["split"] != "warmup"]
    for _, rows in pilot[pilot["is_double"]].groupby("image_id"):
        assert len(rows) == 2
        assert rows["annotator"].nunique() == 2
        assert rows["branch"].nunique() == 1


def test_both_branch_manual_is_done_by_another_annotator(manifest):
    pilot = manifest[manifest["split"] != "warmup"]
    for _, rows in pilot[pilot["is_both_branch"]].groupby("image_id"):
        assert sorted(rows["branch"]) == ["correct", "manual"]
        assert rows["annotator"].nunique() == 2
        assert not rows["is_double"].any()


def test_workload_is_balanced_per_branch(manifest):
    pilot = manifest[manifest["split"] != "warmup"]
    for branch in ("correct", "manual"):
        counts = Counter(pilot[pilot["branch"] == branch]["annotator"])
        assert set(counts) == set(ANNOTATORS)
        assert max(counts.values()) - min(counts.values()) <= 1


def test_warmup_is_shared_and_outside_the_pilot(manifest):
    warmup = manifest[manifest["split"] == "warmup"]
    assert len(warmup) == 20 * len(ANNOTATORS)
    image_sets = {
        annotator: set(rows["image_id"]) for annotator, rows in warmup.groupby("annotator")
    }
    first = next(iter(image_sets.values()))
    assert all(images == first for images in image_sets.values())
    assert first <= set(SPLITS.stage1_ids)
    assert set(warmup["branch"]) == {"correct"}


def test_order_is_a_permutation_per_annotator_task(manifest):
    tasks = manifest.assign(is_warmup=manifest["split"].eq("warmup"))
    for _, rows in tasks.groupby(["annotator", "is_warmup", "branch"]):
        assert sorted(rows["order"]) == list(range(1, len(rows) + 1))


def test_manifest_is_deterministic_per_seed(manifest):
    pd.testing.assert_frame_equal(manifest, build_pilot_manifest(SPLITS, PARAMETERS))
    other = build_pilot_manifest(SPLITS, replace(PARAMETERS, seed=1))
    assert compute_manifest_checksum(other) != compute_manifest_checksum(manifest)


def test_validation_rejects_pilot_test_leak_into_warmup(manifest):
    broken = manifest.copy()
    warmup_index = broken.index[broken["split"] == "warmup"][0]
    broken.loc[warmup_index, "image_id"] = SPLITS.pilot_test_ids[0]
    with pytest.raises(ValueError):
        validate_pilot_manifest(broken, SPLITS, PARAMETERS)


def test_validation_rejects_same_annotator_for_both_branches(manifest):
    broken = manifest.copy()
    image_id = broken[broken["is_both_branch"]]["image_id"].iloc[0]
    rows = broken.index[broken["image_id"] == image_id]
    broken.loc[rows, "annotator"] = broken.loc[rows[0], "annotator"]
    with pytest.raises(ValueError):
        validate_pilot_manifest(broken, SPLITS, PARAMETERS)


def test_job_number():
    assert [job_number(order, 50) for order in (1, 50, 51, 100, 101)] == [1, 1, 2, 2, 3]


def test_write_once_and_load_with_checksum(tmp_path, manifest):
    path = tmp_path / "pilot_manifest.csv"
    checksum = write_pilot_manifest(manifest, path)
    with pytest.raises(FileExistsError):
        write_pilot_manifest(manifest, path)
    loaded = load_pilot_manifest(path, expected_sha256=checksum)
    pd.testing.assert_frame_equal(loaded, manifest)
    with pytest.raises(ValueError, match="frozen"):
        load_pilot_manifest(path, expected_sha256="0" * 64)
