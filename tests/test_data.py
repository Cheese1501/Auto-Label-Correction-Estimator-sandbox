"""Preparation, YOLO export and leakage-safe splits (PROJECT_PLAN §3)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alce.data.bdd_labels import load_bdd_labels
from alce.data.prepare import build_manifest_and_ground_truth, ground_truth_count_per_image
from alce.data.schema import SPLIT_NAMES
from alce.data.splits import (
    EXCLUDED_SPLIT,
    UNUSED_SPLIT,
    LeakError,
    SplitParameters,
    assert_no_leak,
    assign_group_ids,
    assign_splits,
    check_split_integrity,
    split_assignment_sha256,
)
from alce.detectors.train import export_yolo_dataset, yolo_label_lines

FIXTURE_DIRECTORY = Path(__file__).parent / "fixtures" / "bdd"
SHARES = {
    "detector_train": 0.642857,
    "detector_val": 0.071429,
    "estimator_train": 0.171429,
    "estimator_val": 0.057143,
    "calibration": 0.057142,
}


def parameters(**changes) -> SplitParameters:
    values = {
        "seed": 42,
        "official_train_shares": SHARES,
        "subset_fraction": 1.0,
        "stratify_by": ("weather", "time_of_day", "scene", "density"),
        "expected_split_sha256": None,
        "group_separator": "-",
    }
    return SplitParameters(**(values | changes))


def synthetic_manifest(train_count=600, test_count=100, seed=0) -> pd.DataFrame:
    random_generator = np.random.default_rng(seed)
    rows = []
    for official_split, count in (("train", train_count), ("val", test_count)):
        for index in range(count):
            session = f"{official_split}{index // 3:04d}"  # three images per session
            rows.append(
                {
                    "image_id": f"{session}-{index:05d}",
                    "path": f"/x/{official_split}/{index}.jpg",
                    "official_split": official_split,
                    "width": 1280,
                    "height": 720,
                    "weather": random_generator.choice(["clear", "rainy"]),
                    "scene": "city street",
                    "time_of_day": random_generator.choice(["daytime", "night"]),
                    "sha256": f"{official_split}-{index}",
                }
            )
    return pd.DataFrame(rows)


def test_prepare_fixture_images():
    images = load_bdd_labels(FIXTURE_DIRECTORY / "labels.json")
    manifest, ground_truth, report = build_manifest_and_ground_truth(
        {"val": images}, {"val": FIXTURE_DIRECTORY / "images"}, worker_count=2
    )
    assert len(manifest) == 20 and not report.missing_image_files
    assert set(manifest[["width", "height"]].itertuples(index=False)) == {(1280, 720)}
    assert manifest["sha256"].str.len().eq(64).all()
    assert (ground_truth["x2"] > ground_truth["x1"]).all()
    assert (ground_truth[["x1", "x2"]] <= 1280).all().all()
    counts = ground_truth_count_per_image(manifest, ground_truth)
    assert counts.sum() == len(ground_truth)


def test_missing_image_file_is_reported(tmp_path):
    images = load_bdd_labels(FIXTURE_DIRECTORY / "labels.json")[:2]
    manifest, _, report = build_manifest_and_ground_truth({"val": images}, {"val": tmp_path})
    assert manifest.empty and len(report.missing_image_files) == 2


def test_group_ids_merge_identical_files():
    groups = assign_group_ids(["a-1", "a-2", "b-1", "c-1"], ["h1", "h2", "h1", "h3"], "-")
    assert groups[0] == groups[1] == groups[2] == "a"
    assert groups[3] == "c"


def test_splits_are_group_disjoint_and_deterministic():
    manifest = synthetic_manifest()
    counts = np.random.default_rng(1).integers(0, 30, len(manifest))
    first = assign_splits(manifest, counts, parameters())
    order = np.random.default_rng(3).permutation(len(manifest))
    second = assign_splits(manifest.iloc[order].reset_index(drop=True), counts[order], parameters())
    assert split_assignment_sha256(first) == split_assignment_sha256(second)
    assert (first.loc[first["official_split"] == "val", "split"] == "final_test").all()
    assert first.groupby("group_id")["split"].nunique().max() == 1
    train = first[first["official_split"] == "train"]
    shares = train["split"].value_counts(normalize=True)
    for name, share in SHARES.items():
        assert abs(shares[name] - share) < 0.05, (name, shares[name])


def test_train_group_touching_test_is_excluded():
    manifest = synthetic_manifest(train_count=30, test_count=6)
    manifest.loc[0, "sha256"] = manifest.loc[manifest["official_split"] == "val", "sha256"].iloc[0]
    result = assign_splits(manifest, np.zeros(len(manifest), int), parameters())
    excluded = result[result["split"] == EXCLUDED_SPLIT]
    assert len(excluded) == 3  # the whole three-image session of the duplicated file
    check_split_integrity(result)


def test_subset_keeps_proportions_and_marks_the_rest_unused():
    manifest = synthetic_manifest()
    result = assign_splits(manifest, np.zeros(len(manifest), int), parameters(subset_fraction=0.5))
    used = result["split"].isin(SPLIT_NAMES)
    assert 0.4 < used.mean() < 0.6
    assert set(result.loc[~used, "split"]) == {UNUSED_SPLIT}


def test_integrity_check_and_leak_guard():
    manifest = assign_splits(synthetic_manifest(60, 12), np.zeros(72, int), parameters())
    broken = manifest.copy()
    first_group_rows = broken.index[broken["group_id"] == broken["group_id"].iloc[0]]
    broken.loc[first_group_rows[0], "split"] = "final_test"
    broken.loc[first_group_rows[1], "split"] = "detector_train"
    with pytest.raises(LeakError):
        check_split_integrity(broken)
    test_ids = manifest.loc[manifest["split"] == "final_test", "image_id"]
    with pytest.raises(LeakError, match="forbidden"):
        assert_no_leak(test_ids, manifest, ["final_test"])
    assert_no_leak(manifest.loc[manifest["split"] == "estimator_train", "image_id"], manifest,
                   ["final_test", "calibration"])  # fmt: skip


def test_yolo_export_only_detector_splits(tmp_path):
    images = load_bdd_labels(FIXTURE_DIRECTORY / "labels.json")
    manifest, ground_truth, _ = build_manifest_and_ground_truth(
        {"val": images}, {"val": FIXTURE_DIRECTORY / "images"}, worker_count=2
    )
    manifest["split"] = ["detector_train"] * 10 + ["detector_val"] * 5 + ["final_test"] * 5
    data_file = export_yolo_dataset(manifest, ground_truth, tmp_path)
    assert data_file.is_file()
    assert len(list((tmp_path / "labels" / "train").glob("*.txt"))) == 10
    assert len(list((tmp_path / "images" / "val").glob("*.jpg"))) == 5
    exported = {path.stem for path in (tmp_path / "labels").rglob("*.txt")}
    assert not exported & set(manifest.loc[manifest["split"] == "final_test", "image_id"])


def test_yolo_label_line_is_normalized():
    frame = pd.DataFrame({"x1": [0.0], "y1": [0.0], "x2": [640.0], "y2": [360.0], "class_id": [2]})
    assert yolo_label_lines(frame, 1280, 720) == ["2 0.250000 0.250000 0.500000 0.500000"]


def test_relocate_image_paths_moves_missing_folders_only(tmp_path):
    from alce.data.prepare import relocate_image_paths

    local_train = tmp_path / "train"
    local_train.mkdir()
    existing_folder = tmp_path / "already_here"
    existing_folder.mkdir()
    manifest = pd.DataFrame(
        {
            "image_id": ["a", "b", "c"],
            "official_split": ["train", "val", "val"],
            "path": [
                "/kaggle/input/bdd/images/100k/train/a.jpg",
                "/kaggle/input/bdd/images/100k/val/b.jpg",
                str(existing_folder / "c.jpg"),
            ],
        }
    )
    relocated = relocate_image_paths(
        manifest, {"train": local_train, "val": tmp_path / "val"}
    ).set_index("image_id")["path"]
    assert relocated["a"] == str(local_train / "a.jpg")
    assert relocated["b"] == str(tmp_path / "val" / "b.jpg")
    assert relocated["c"] == str(existing_folder / "c.jpg")  # folder exists here: kept
    assert manifest["path"].iloc[0].startswith("/kaggle")  # input left untouched


def test_relocate_image_paths_reads_windows_paths(tmp_path):
    from alce.data.prepare import relocate_image_paths

    manifest = pd.DataFrame(
        {"image_id": ["a"], "official_split": ["val"], "path": ["D:\\bdd\\val\\a.jpg"]}
    )
    relocated = relocate_image_paths(manifest, {"val": tmp_path})
    assert relocated["path"].iloc[0] == str(tmp_path / "a.jpg")


def test_images_spread_over_subfolders_are_found_under_a_shared_root(tmp_path):
    """Layout of the Kaggle copy: train images also under test/trainA, test/trainB."""
    import shutil

    from alce.data.prepare import choose_image_path, index_image_files

    images = load_bdd_labels(FIXTURE_DIRECTORY / "labels.json")[:6]
    source = FIXTURE_DIRECTORY / "images"
    root = tmp_path / "100k"
    folders = ["train", "test/trainA", "test/trainB", "val", "test/trainA", "train"]
    for image, folder in zip(images, folders, strict=True):
        (root / folder).mkdir(parents=True, exist_ok=True)
        shutil.copy(source / image.file_name, root / folder / image.file_name)
    # the same file also copied into val: the train folder copy must win for train labels
    shutil.copy(source / images[0].file_name, root / "val" / images[0].file_name)

    manifest, _, report = build_manifest_and_ground_truth(
        {"train": images[:3] + images[4:], "val": images[3:4]}, {"train": root, "val": root}
    )
    assert report.missing_image_files == []
    assert report.file_names_in_several_folders == 1
    paths = manifest.set_index("image_id")["path"]
    assert Path(paths[images[0].image_id]).parent == root / "train"
    assert Path(paths[images[1].image_id]).parent == root / "test" / "trainA"
    assert Path(paths[images[3].image_id]).parent == root / "val"

    index = index_image_files(root)
    assert len(index[images[0].file_name]) == 2
    assert choose_image_path(index[images[0].file_name], "val").parent == root / "val"


def test_missing_fraction_counts_labelled_images_without_files(tmp_path):
    images = load_bdd_labels(FIXTURE_DIRECTORY / "labels.json")[:4]
    _, _, report = build_manifest_and_ground_truth({"train": images}, {"train": tmp_path})
    assert report.missing_fraction() == 1.0
    assert "image files found on disk: train 0" in report.summary()
