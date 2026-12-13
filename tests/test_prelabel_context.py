"""Unit tests for `prelabel_context` features (no torch, no real data)."""

import numpy as np
import pandas as pd
import pytest

from alce.data.schema import CLASS_ID_BY_NAME
from alce.features.extract import FEATURE_GROUPS, columns_of_groups
from alce.features.prelabel_context import (
    CLASS_GROUPS,
    DEFAULT_SIMILAR_CLASS_GROUPS,
    PRELABEL_CONTEXT_GROUP,
    PRELABEL_CONTEXT_NAMES,
    PRELABEL_CONTEXT_VERSION,
    build_prelabel_context_frame,
    compute_prelabel_context,
)


def detections_frame(rows: list[list[float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["x1", "y1", "x2", "y2", "class_id", "confidence"])


def named_context(
    rows: list[list[float]],
    width: int = 1280,
    height: int = 720,
    prelabel_threshold: float = 0.25,
    similar_class_groups=DEFAULT_SIMILAR_CLASS_GROUPS,
) -> dict[str, float]:
    values = compute_prelabel_context(
        detections_frame(rows),
        width,
        height,
        prelabel_threshold,
        similar_class_groups=similar_class_groups,
    )
    assert values.dtype == np.float64
    assert len(values) == len(PRELABEL_CONTEXT_NAMES)
    return dict(zip(PRELABEL_CONTEXT_NAMES, values, strict=True))


def test_empty_image_returns_zeros_and_nan_statistics():
    context = named_context([])
    nan_names = {
        *(f"{group}_confidence_minimum" for group in CLASS_GROUPS),
        *(f"{group}_uncovered_candidate_confidence_maximum" for group in CLASS_GROUPS),
        "relabel_hint_confidence_maximum",
        *(f"lowest_confidence_{rank}" for rank in range(1, 6)),
        "uncovered_candidate_bottom_half_fraction",
        "person_uncovered_candidate_top_2_confidence",
        "person_uncovered_candidate_top_3_confidence",
        "person_candidate_boxed_as_other_confidence_maximum",
        "uncovered_candidate_confidence_maximum",
    }
    for name, value in context.items():
        if name in nan_names:
            assert np.isnan(value), name
        else:
            assert value == 0.0, name


def test_candidates_only_treats_every_candidate_as_uncovered():
    context = named_context(
        [
            [0, 0, 20, 20, CLASS_ID_BY_NAME["pedestrian"], 0.15],
            [100, 600, 200, 700, CLASS_ID_BY_NAME["rider"], 0.20],
            [300, 700, 310, 720, CLASS_ID_BY_NAME["traffic sign"], 0.10],
        ],
        width=1000,
        height=1000,
    )
    assert context["person_prelabel_count"] == 0.0
    assert np.isnan(context["person_confidence_minimum"])
    assert context["person_uncovered_candidate_count"] == 2.0
    assert context["person_uncovered_candidate_confidence_maximum"] == pytest.approx(0.20)
    assert context["person_uncovered_candidate_confidence_sum"] == pytest.approx(0.35)
    assert context["person_uncovered_candidate_small_count"] == 1.0
    assert context["traffic_control_uncovered_candidate_count"] == 1.0
    assert context["traffic_control_uncovered_candidate_confidence_maximum"] == pytest.approx(0.10)
    assert context["traffic_control_uncovered_candidate_confidence_sum"] == pytest.approx(0.10)
    assert context["traffic_control_uncovered_candidate_small_count"] == 1.0
    assert context["vehicle_uncovered_candidate_count"] == 0.0
    assert np.isnan(context["vehicle_uncovered_candidate_confidence_maximum"])
    assert context["relabel_hint_count"] == 0.0
    assert np.isnan(context["relabel_hint_confidence_maximum"])
    assert context["localization_hint_count"] == 0.0
    assert context["neighbour_count_maximum"] == 0.0
    assert np.isnan(context["lowest_confidence_1"])
    expected_area = (400 + 10_000 + 200) / 1_000_000
    assert context["uncovered_candidate_area_fraction_sum"] == pytest.approx(expected_area)
    assert context["uncovered_candidate_bottom_half_fraction"] == pytest.approx(2 / 3)


def test_duplicate_pair_and_single_box_edge_case():
    car = CLASS_ID_BY_NAME["car"]
    single = named_context([[10, 10, 110, 110, car, 0.8]])
    assert single["duplicate_pair_count"] == 0.0
    assert single["neighbour_count_maximum"] == 0.0
    assert single["lowest_confidence_1"] == pytest.approx(0.8)
    assert np.isnan(single["lowest_confidence_2"])

    context = named_context(
        [
            [0, 0, 100, 100, car, 0.9],
            [0, 0, 100, 95, car, 0.8],
            [500, 0, 600, 100, car, 0.7],
            [525, 0, 625, 100, car, 0.6],
        ]
    )
    assert context["duplicate_pair_count"] == 1.0
    assert context["similar_class_overlap_pair_count"] == 0.0
    assert context["cross_class_overlap_pair_count"] == 0.0
    assert context["neighbour_count_maximum"] == 1.0


def test_car_truck_overlap_is_similar_not_cross():
    rows = [
        [0, 0, 100, 100, CLASS_ID_BY_NAME["car"], 0.9],
        [10, 0, 110, 100, CLASS_ID_BY_NAME["truck"], 0.7],
        [300, 0, 400, 100, CLASS_ID_BY_NAME["bicycle"], 0.6],
        [310, 0, 410, 100, CLASS_ID_BY_NAME["motorcycle"], 0.5],
        [600, 0, 700, 100, CLASS_ID_BY_NAME["car"], 0.8],
        [610, 0, 710, 100, CLASS_ID_BY_NAME["pedestrian"], 0.6],
    ]
    context = named_context(rows)
    assert context["duplicate_pair_count"] == 0.0
    assert context["similar_class_overlap_pair_count"] == 2.0
    assert context["cross_class_overlap_pair_count"] == 1.0

    without_similar = named_context(rows, similar_class_groups=())
    assert without_similar["similar_class_overlap_pair_count"] == 0.0
    assert without_similar["cross_class_overlap_pair_count"] == 3.0


def test_person_candidate_uncovered_versus_covered():
    context = named_context(
        [
            [0, 0, 100, 100, CLASS_ID_BY_NAME["car"], 0.8],
            [5, 5, 100, 100, CLASS_ID_BY_NAME["rider"], 0.20],
            [500, 500, 520, 530, CLASS_ID_BY_NAME["pedestrian"], 0.12],
        ]
    )
    assert context["person_prelabel_count"] == 0.0
    assert context["person_uncovered_candidate_count"] == 1.0
    assert context["person_uncovered_candidate_confidence_maximum"] == pytest.approx(0.12)
    assert context["person_uncovered_candidate_confidence_sum"] == pytest.approx(0.12)
    assert context["person_uncovered_candidate_small_count"] == 1.0


def test_relabel_hint_and_localization_hint():
    car = CLASS_ID_BY_NAME["car"]
    truck = CLASS_ID_BY_NAME["truck"]
    pedestrian = CLASS_ID_BY_NAME["pedestrian"]
    context = named_context(
        [
            [0, 0, 100, 100, car, 0.40],
            [300, 0, 400, 100, car, 0.80],
            [600, 0, 700, 100, pedestrian, 0.60],
            [0, 0, 100, 100, truck, 0.22],
            [300, 0, 400, 100, truck, 0.20],
            [630, 0, 730, 100, pedestrian, 0.18],
            [600, 0, 700, 100, pedestrian, 0.15],
        ]
    )
    assert context["relabel_hint_count"] == 1.0
    assert context["relabel_hint_confidence_maximum"] == pytest.approx(0.22)
    assert context["localization_hint_count"] == 1.0


def test_lowest_confidence_padding_and_confidence_bins():
    car = CLASS_ID_BY_NAME["car"]
    truck = CLASS_ID_BY_NAME["truck"]
    bus = CLASS_ID_BY_NAME["bus"]
    context = named_context(
        [
            [0, 0, 20, 20, car, 0.30],
            [200, 0, 300, 100, truck, 0.85],
            [400, 0, 500, 100, bus, 0.50],
        ]
    )
    assert context["vehicle_prelabel_count"] == 3.0
    assert context["vehicle_low_confidence_count"] == 1.0
    assert context["vehicle_confidence_minimum"] == pytest.approx(0.30)
    assert context["vehicle_small_count"] == 1.0
    assert context["confidence_bin_25_35_count"] == 1.0
    assert context["confidence_bin_35_50_count"] == 0.0
    assert context["confidence_bin_50_70_count"] == 1.0
    assert context["confidence_bin_70_100_count"] == 1.0
    assert context["lowest_confidence_1"] == pytest.approx(0.30)
    assert context["lowest_confidence_2"] == pytest.approx(0.50)
    assert context["lowest_confidence_3"] == pytest.approx(0.85)
    assert np.isnan(context["lowest_confidence_4"])
    assert np.isnan(context["lowest_confidence_5"])

    full = named_context(
        [
            [0, 0, 50, 50, car, 0.95],
            [100, 0, 150, 50, car, 0.25],
            [200, 0, 250, 50, car, 0.35],
            [300, 0, 350, 50, car, 0.49],
            [400, 0, 450, 50, car, 0.70],
            [500, 0, 550, 50, car, 1.0],
        ]
    )
    assert full["confidence_bin_25_35_count"] == 1.0
    assert full["confidence_bin_35_50_count"] == 2.0
    assert full["confidence_bin_50_70_count"] == 0.0
    assert full["confidence_bin_70_100_count"] == 3.0
    lowest = [full[f"lowest_confidence_{rank}"] for rank in range(1, 6)]
    assert lowest == pytest.approx([0.25, 0.35, 0.49, 0.70, 0.95])


def test_frame_builder_preserves_order_types_and_group_selection():
    assert PRELABEL_CONTEXT_GROUP in FEATURE_GROUPS
    manifest = pd.DataFrame(
        [
            {"image_id": "image_c", "width": 1280, "height": 720},
            {"image_id": "image_a", "width": 1280, "height": 720},
            {"image_id": "image_b", "width": 640, "height": 360},
        ]
    )
    predictions = pd.DataFrame(
        [
            {
                "image_id": "image_a",
                "x1": 10.0,
                "y1": 10.0,
                "x2": 110.0,
                "y2": 110.0,
                "class_id": CLASS_ID_BY_NAME["car"],
                "confidence": 0.75,
            },
            {
                "image_id": "image_c",
                "x1": 20.0,
                "y1": 400.0,
                "x2": 50.0,
                "y2": 440.0,
                "class_id": CLASS_ID_BY_NAME["pedestrian"],
                "confidence": 0.15,
            },
        ]
    )
    frame = build_prelabel_context_frame(manifest, predictions, prelabel_threshold=0.25)
    expected_columns = [f"{PRELABEL_CONTEXT_GROUP}__{name}" for name in PRELABEL_CONTEXT_NAMES]
    assert len(frame) == 3
    assert frame["image_id"].tolist() == ["image_c", "image_a", "image_b"]
    assert list(frame.columns) == ["image_id", *expected_columns]
    assert all(frame[column].dtype == np.float32 for column in expected_columns)
    assert columns_of_groups(frame.columns, ["prelabel_context"]) == expected_columns
    assert frame.loc[0, "prelabel_context__person_uncovered_candidate_count"] == 1.0
    assert frame.loc[1, "prelabel_context__vehicle_prelabel_count"] == 1.0
    assert frame.loc[2, "prelabel_context__vehicle_prelabel_count"] == 0.0
    assert np.isnan(frame.loc[2, "prelabel_context__lowest_confidence_1"])

    empty_frame = build_prelabel_context_frame(
        manifest.iloc[0:0], predictions, prelabel_threshold=0.25
    )
    assert len(empty_frame) == 0
    assert list(empty_frame.columns) == ["image_id", *expected_columns]
    assert all(empty_frame[column].dtype == np.float32 for column in expected_columns)


def test_person_uncovered_critical_size_and_top_confidence_padding():
    pedestrian = CLASS_ID_BY_NAME["pedestrian"]
    rider = CLASS_ID_BY_NAME["rider"]

    single = named_context([[0, 0, 20, 30, pedestrian, 0.18]])
    assert single["person_uncovered_candidate_critical_size_count"] == 1.0
    assert single["person_uncovered_candidate_critical_size_confidence_sum"] == pytest.approx(0.18)
    assert np.isnan(single["person_uncovered_candidate_top_2_confidence"])
    assert np.isnan(single["person_uncovered_candidate_top_3_confidence"])

    two_candidates = named_context(
        [
            [0, 0, 20, 30, pedestrian, 0.18],
            [200, 0, 210, 25, rider, 0.12],
        ]
    )
    assert two_candidates["person_uncovered_candidate_critical_size_count"] == 1.0
    two_critical_sum = two_candidates["person_uncovered_candidate_critical_size_confidence_sum"]
    assert two_critical_sum == pytest.approx(0.18)
    assert two_candidates["person_uncovered_candidate_top_2_confidence"] == pytest.approx(0.12)
    assert np.isnan(two_candidates["person_uncovered_candidate_top_3_confidence"])
    assert two_candidates["person_uncovered_candidate_confidence_10_count"] == 2.0
    assert two_candidates["person_uncovered_candidate_confidence_15_count"] == 1.0

    four_candidates = named_context(
        [
            [0, 0, 16, 16, pedestrian, 0.08],
            [100, 0, 115, 15, pedestrian, 0.11],
            [200, 0, 220, 25, rider, 0.22],
            [300, 0, 330, 30, pedestrian, 0.16],
        ]
    )
    assert four_candidates["person_uncovered_candidate_critical_size_count"] == 3.0
    four_critical_sum = four_candidates["person_uncovered_candidate_critical_size_confidence_sum"]
    assert four_critical_sum == pytest.approx(0.46)
    assert four_candidates["person_uncovered_candidate_top_2_confidence"] == pytest.approx(0.16)
    assert four_candidates["person_uncovered_candidate_top_3_confidence"] == pytest.approx(0.11)
    assert four_candidates["person_uncovered_candidate_confidence_10_count"] == 3.0
    assert four_candidates["person_uncovered_candidate_confidence_15_count"] == 2.0


def test_person_boxed_as_other_and_poor_localization():
    car = CLASS_ID_BY_NAME["car"]
    pedestrian = CLASS_ID_BY_NAME["pedestrian"]
    rider = CLASS_ID_BY_NAME["rider"]
    context = named_context(
        [
            [0, 0, 100, 100, car, 0.80],
            [300, 0, 400, 100, pedestrian, 0.70],
            [600, 0, 700, 100, rider, 0.60],
            [0, 0, 100, 100, pedestrian, 0.19],
            [10, 0, 110, 100, rider, 0.14],
            [340, 0, 440, 100, pedestrian, 0.17],
            [600, 0, 700, 100, pedestrian, 0.21],
            [360, 0, 460, 100, pedestrian, 0.11],
            [40, 0, 140, 100, pedestrian, 0.13],
        ]
    )
    assert context["person_candidate_boxed_as_other_count"] == 2.0
    assert context["person_candidate_boxed_as_other_confidence_maximum"] == pytest.approx(0.19)
    assert context["person_candidate_poor_localization_count"] == 1.0
    assert context["uncovered_candidate_loose_count"] == 1.0
    assert context["uncovered_candidate_loose_confidence_sum"] == pytest.approx(0.11)
    assert context["uncovered_candidate_confidence_maximum"] == pytest.approx(0.17)
    assert context["uncovered_candidate_count_confidence_15"] == 1.0


def test_person_prelabel_and_severe_size_features():
    car = CLASS_ID_BY_NAME["car"]
    pedestrian = CLASS_ID_BY_NAME["pedestrian"]
    rider = CLASS_ID_BY_NAME["rider"]
    context = named_context(
        [
            [0, 0, 12, 20, pedestrian, 0.30],
            [100, 0, 120, 30, pedestrian, 0.35],
            [200, 0, 220, 30, rider, 0.60],
            [200, 0, 220, 30, car, 0.70],
            [400, 0, 440, 40, car, 0.32],
            [500, 0, 520, 20, car, 0.30],
            [600, 0, 640, 40, car, 0.80],
            [0, 400, 20, 430, pedestrian, 0.18],
            [100, 400, 110, 420, pedestrian, 0.14],
            [200, 400, 232, 440, car, 0.21],
            [300, 400, 325, 430, car, 0.19],
        ]
    )
    assert context["person_prelabel_tiny_count"] == 1.0
    assert context["person_prelabel_critical_size_low_confidence_count"] == 1.0
    assert context["person_prelabel_overlapping_other_class_count"] == 1.0
    assert context["prelabel_severe_size_low_confidence_count"] == 2.0
    assert context["uncovered_candidate_severe_size_count"] == 2.0
    assert context["uncovered_candidate_severe_size_confidence_sum"] == pytest.approx(0.39)


def test_uncovered_candidate_loose_versus_normal_and_cluster_maximum():
    car = CLASS_ID_BY_NAME["car"]
    pedestrian = CLASS_ID_BY_NAME["pedestrian"]
    rider = CLASS_ID_BY_NAME["rider"]

    single = named_context([[500, 0, 600, 100, car, 0.15]])
    assert single["uncovered_candidate_cluster_maximum"] == 0.0

    disjoint = named_context(
        [
            [0, 0, 100, 100, car, 0.15],
            [500, 0, 600, 100, car, 0.14],
        ]
    )
    assert disjoint["uncovered_candidate_cluster_maximum"] == 0.0

    clustered = named_context(
        [
            [0, 0, 100, 100, car, 0.80],
            [40, 0, 140, 100, car, 0.20],
            [500, 0, 600, 100, car, 0.15],
            [510, 0, 610, 100, pedestrian, 0.12],
            [520, 0, 620, 100, rider, 0.11],
            [0, 0, 100, 100, car, 0.19],
        ]
    )
    assert clustered["vehicle_uncovered_candidate_count"] == 2.0
    assert clustered["person_uncovered_candidate_count"] == 2.0
    assert clustered["uncovered_candidate_loose_count"] == 3.0
    assert clustered["uncovered_candidate_loose_confidence_sum"] == pytest.approx(0.38)
    assert clustered["uncovered_candidate_confidence_maximum"] == pytest.approx(0.20)
    assert clustered["uncovered_candidate_count_confidence_15"] == 2.0
    assert clustered["uncovered_candidate_cluster_maximum"] == 2.0


def test_context_version_one_prefix_unchanged():
    assert PRELABEL_CONTEXT_VERSION == "context-v2"
    assert len(PRELABEL_CONTEXT_NAMES) == 70

    rows = [
        [0, 0, 100, 100, CLASS_ID_BY_NAME["car"], 0.80],
        [500, 600, 520, 620, CLASS_ID_BY_NAME["pedestrian"], 0.30],
        [800, 600, 820, 620, CLASS_ID_BY_NAME["pedestrian"], 0.18],
    ]
    values = compute_prelabel_context(
        detections_frame(rows),
        width=1000,
        height=1000,
        prelabel_threshold=0.25,
    )
    expected_version_one = np.array(
        [
            1.0,
            1.0,
            0.30,
            1.0,
            1.0,
            0.18,
            0.18,
            1.0,
            1.0,
            0.0,
            0.80,
            0.0,
            0.0,
            np.nan,
            0.0,
            0.0,
            0.0,
            0.0,
            np.nan,
            0.0,
            0.0,
            np.nan,
            0.0,
            0.0,
            0.0,
            0.0,
            np.nan,
            0.0,
            0.0,
            np.nan,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            np.nan,
            0.0,
            1.0,
            0.0,
            0.0,
            1.0,
            0.30,
            0.80,
            np.nan,
            np.nan,
            np.nan,
            0.0004,
            1.0,
            0.0,
        ],
        dtype=np.float64,
    )
    assert len(expected_version_one) == 50
    np.testing.assert_allclose(values[:50], expected_version_one, equal_nan=True)
