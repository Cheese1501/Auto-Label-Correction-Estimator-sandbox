"""Unit tests for the VLM judge dataset builder (src/alce/judges/vlm_judge_data.py)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from alce.configuration import load_configuration
from alce.data.schema import BDD_CLASSES, CLASS_ID_BY_NAME
from alce.evaluation.controlled_sets import build_corrupted_targets
from alce.judges.vlm_judge_data import (
    OUTPUT_COLUMNS,
    SOURCE_CORRUPTED_GROUND_TRUTH,
    SOURCE_CORRUPTED_PRELABEL,
    SOURCE_PRELABEL,
    box_verdicts,
    build_vlm_judge_samples,
    format_prompt,
    format_target,
    parse_judge_answer,
)
from alce.matching.taxonomy import MatchingParameters
from alce.simulator.corruption import CORRUPTED_COLUMNS, variant_identifier
from alce.simulator.cost import load_cost_profile
from alce.simulator.targets import build_targets_table


def _synthetic_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    image_sizes = pd.DataFrame(
        [
            {"image_id": "scene_alpha", "width": 1280, "height": 720},
            {"image_id": "scene_beta", "width": 1280, "height": 720},
        ]
    )
    ground_truth = pd.DataFrame(
        [
            {
                "image_id": "scene_alpha",
                "box_index": 0,
                "x1": 100.0,
                "y1": 200.0,
                "x2": 220.0,
                "y2": 320.0,
                "class_id": CLASS_ID_BY_NAME["car"],
                "occluded": False,
                "truncated": False,
            },
            {
                "image_id": "scene_alpha",
                "box_index": 1,
                "x1": 500.0,
                "y1": 200.0,
                "x2": 620.0,
                "y2": 320.0,
                "class_id": CLASS_ID_BY_NAME["truck"],
                "occluded": False,
                "truncated": False,
            },
            {
                "image_id": "scene_beta",
                "box_index": 0,
                "x1": 900.0,
                "y1": 300.0,
                "x2": 960.0,
                "y2": 420.0,
                "class_id": CLASS_ID_BY_NAME["pedestrian"],
                "occluded": False,
                "truncated": False,
            },
        ]
    )
    predictions = pd.DataFrame(
        [
            {
                "image_id": "scene_alpha",
                "pred_id": 0,
                "x1": 500.0,
                "y1": 200.0,
                "x2": 620.0,
                "y2": 320.0,
                "class_id": CLASS_ID_BY_NAME["car"],
                "confidence": 0.9,
                "is_prelabel": True,
                "detector_version": "yolo_test",
            },
            {
                "image_id": "scene_alpha",
                "pred_id": 1,
                "x1": 100.0,
                "y1": 200.0,
                "x2": 220.0,
                "y2": 320.0,
                "class_id": CLASS_ID_BY_NAME["car"],
                "confidence": 0.85,
                "is_prelabel": True,
                "detector_version": "yolo_test",
            },
            {
                "image_id": "scene_alpha",
                "pred_id": 2,
                "x1": 700.0,
                "y1": 100.0,
                "x2": 760.0,
                "y2": 160.0,
                "class_id": CLASS_ID_BY_NAME["bus"],
                "confidence": 0.1,
                "is_prelabel": False,
                "detector_version": "yolo_test",
            },
            {
                "image_id": "scene_beta",
                "pred_id": 0,
                "x1": 900.0,
                "y1": 300.0,
                "x2": 960.0,
                "y2": 420.0,
                "class_id": CLASS_ID_BY_NAME["pedestrian"],
                "confidence": 0.92,
                "is_prelabel": True,
                "detector_version": "yolo_test",
            },
        ]
    )
    matching_parameters = MatchingParameters.from_configuration()
    cost_profile = load_cost_profile()
    prelabel_only = predictions[predictions["is_prelabel"]]
    targets = build_targets_table(
        image_sizes["image_id"].tolist(),
        prelabel_only,
        ground_truth,
        matching_parameters,
        cost_profile,
    ).to_pandas()
    return predictions, ground_truth, targets, image_sizes


def test_box_verdicts_maps_all_operations_and_missed() -> None:
    parameters = MatchingParameters(
        minimum_iou=0.2,
        class_mismatch_penalty=0.1,
        unmatched_cost=0.5,
        keep_iou=0.7,
    )
    predicted_boxes = np.array(
        [
            [0.0, 100.0, 100.0, 200.0],
            [200.0, 100.0, 300.0, 200.0],
            [400.0, 100.0, 500.0, 200.0],
            [600.0, 100.0, 700.0, 200.0],
            [820.0, 400.0, 880.0, 460.0],
        ]
    )
    predicted_classes = [
        CLASS_ID_BY_NAME["car"],
        CLASS_ID_BY_NAME["car"],
        CLASS_ID_BY_NAME["car"],
        CLASS_ID_BY_NAME["car"],
        CLASS_ID_BY_NAME["car"],
    ]
    ground_truth_boxes = np.array(
        [
            [0.0, 100.0, 100.0, 200.0],
            [225.0, 100.0, 325.0, 200.0],
            [400.0, 100.0, 500.0, 200.0],
            [625.0, 100.0, 725.0, 200.0],
            [10.0, 400.0, 50.0, 480.0],
        ]
    )
    ground_truth_classes = [
        CLASS_ID_BY_NAME["car"],
        CLASS_ID_BY_NAME["car"],
        CLASS_ID_BY_NAME["truck"],
        CLASS_ID_BY_NAME["bus"],
        CLASS_ID_BY_NAME["pedestrian"],
    ]

    verdicts, missed = box_verdicts(
        predicted_boxes,
        predicted_classes,
        ground_truth_boxes,
        ground_truth_classes,
        parameters,
        image_width=900.0,
    )

    assert verdicts == ["ok", "loose", "class:truck", "class:bus+loose", "spurious"]
    assert missed == ["pedestrian x1 left"]


def test_box_verdicts_missed_grouping_thirds_and_limit() -> None:
    parameters = MatchingParameters.from_configuration()
    ground_truth_boxes = np.array(
        [
            [60.0, 100.0, 140.0, 180.0],  # center 100 -> left
            [200.0, 100.0, 280.0, 180.0],  # center 240 -> left
            [320.0, 100.0, 380.0, 200.0],  # center 350 -> center
            [520.0, 100.0, 580.0, 200.0],  # center 550 -> center
            [700.0, 100.0, 800.0, 200.0],  # center 750 -> right
            [20.0, 200.0, 80.0, 280.0],  # center 50 -> left
        ]
    )
    ground_truth_classes = [
        CLASS_ID_BY_NAME["car"],
        CLASS_ID_BY_NAME["car"],
        CLASS_ID_BY_NAME["pedestrian"],
        CLASS_ID_BY_NAME["pedestrian"],
        CLASS_ID_BY_NAME["car"],
        CLASS_ID_BY_NAME["bus"],
    ]

    verdicts, missed_all = box_verdicts(
        np.zeros((0, 4)),
        [],
        ground_truth_boxes,
        ground_truth_classes,
        parameters,
        image_width=900.0,
        missed_entries_maximum=6,
    )
    _, missed_capped = box_verdicts(
        np.zeros((0, 4)),
        [],
        ground_truth_boxes,
        ground_truth_classes,
        parameters,
        image_width=900.0,
        missed_entries_maximum=2,
    )

    assert verdicts == []
    assert missed_all == [
        "car x2 left",
        "pedestrian x2 center",
        "bus x1 left",
        "car x1 right",
    ]
    assert missed_capped == ["car x2 left", "pedestrian x2 center"]


def test_format_target_and_parse_round_trip() -> None:
    verdicts = ["ok", "loose", "class:truck", "class:traffic light+loose", "spurious"]
    missed = ["car x2 left", "pedestrian x1 center"]
    target = format_target("Medium", True, False, "CORRECTION", verdicts, missed)

    lines = target.splitlines()
    assert len(lines) == 6
    assert lines == [
        "significant_error: yes",
        "person_missed: no",
        "effort: medium",
        "route: correction",
        "boxes: 1 ok; 2 loose; 3 class:truck; 4 class:traffic light+loose; 5 spurious",
        "missed: car x2 left; pedestrian x1 center",
    ]

    parsed = parse_judge_answer(target)
    assert parsed == {
        "effort": "medium",
        "significant_error": True,
        "person_missed": False,
        "route": "correction",
        "boxes": verdicts,
        "missed": missed,
    }
    assert (
        format_target(
            parsed["effort"],
            parsed["significant_error"],
            parsed["person_missed"],
            parsed["route"],
            parsed["boxes"],
            parsed["missed"],
        )
        == target
    )

    empty_target = format_target("Low", 0, 0, "ACCEPT", [], [])
    assert empty_target.splitlines()[4:] == ["boxes: none", "missed: none"]
    assert parse_judge_answer(empty_target) == {
        "effort": "low",
        "significant_error": False,
        "person_missed": False,
        "route": "accept",
        "boxes": [],
        "missed": [],
    }

    messy = "  EFFORT :  HIGH \nRoute:  MANUAL\n  boxes:   1  OK ;  2  LOOSE  \n"
    assert parse_judge_answer(messy) == {
        "effort": "high",
        "significant_error": None,
        "person_missed": None,
        "route": "manual",
        "boxes": ["ok", "loose"],
        "missed": None,
    }


def test_format_prompt_coordinates_numbering_empty_and_no_leakage() -> None:
    boxes = np.array([[0.0, 0.0, 640.0, 360.0], [640.0, 360.0, 1280.0, 720.0]])
    classes = [CLASS_ID_BY_NAME["car"], CLASS_ID_BY_NAME["pedestrian"]]

    prompt = format_prompt(boxes, classes, width=1280, height=720)
    assert "1 car [0,0,500,500]" in prompt
    assert "2 pedestrian [500,500,1000,1000]" in prompt
    for class_name in BDD_CLASSES:
        assert class_name in prompt
    assert "spurious" not in prompt.lower()
    assert "missed:" not in prompt.lower()

    empty_prompt = format_prompt(np.zeros((0, 4)), [], width=1280, height=720)
    assert "(no boxes)" in empty_prompt
    assert "spurious" not in empty_prompt.lower()
    assert "missed:" not in empty_prompt.lower()


def test_build_vlm_judge_samples_determinism_skip_final_test_and_corrupted_targets() -> None:
    predictions, ground_truth, targets, image_sizes = _synthetic_dataset()
    configuration = load_configuration("vlm_judge")

    with pytest.raises(ValueError, match="final_test"):
        build_vlm_judge_samples(
            "final_test",
            predictions,
            ground_truth,
            targets,
            image_sizes,
            configuration,
        )

    first = build_vlm_judge_samples(
        "estimator_train",
        predictions,
        ground_truth,
        targets,
        image_sizes,
        configuration,
    )
    second = build_vlm_judge_samples(
        "estimator_train",
        predictions,
        ground_truth,
        targets,
        image_sizes,
        configuration,
    )

    pd.testing.assert_frame_equal(first, second)
    assert first.attrs["skipped_too_many_boxes"] == 0
    assert list(first.columns) == OUTPUT_COLUMNS
    assert set(first["source"]) == {
        SOURCE_PRELABEL,
        SOURCE_CORRUPTED_PRELABEL,
        SOURCE_CORRUPTED_GROUND_TRUTH,
    }

    alpha_prelabel = first[first["sample_id"] == "scene_alpha|prelabel"].iloc[0]
    assert alpha_prelabel["n_boxes"] == 2
    assert pd.isna(alpha_prelabel["corruption_level"])
    assert pd.isna(alpha_prelabel["corruption_kind"])
    alpha_boxes = json.loads(alpha_prelabel["boxes_json"])
    assert [box[0] for box in alpha_boxes] == [100.0, 500.0]

    matching_parameters = MatchingParameters.from_configuration()
    cost_profile = load_cost_profile()
    corrupted_rows = first[first["source"] != SOURCE_PRELABEL]
    assert len(corrupted_rows) == 4
    for row in corrupted_rows.itertuples(index=False):
        variant_id = variant_identifier(
            row.image_id, row.corruption_kind, float(row.corruption_level)
        )
        decoded_boxes = json.loads(row.boxes_json)
        corrupted_frame = pd.DataFrame(
            [
                (
                    variant_id,
                    row.image_id,
                    row.corruption_kind,
                    float(row.corruption_level),
                    box[0],
                    box[1],
                    box[2],
                    box[3],
                    box[4],
                    1.0,
                )
                for box in decoded_boxes
            ],
            columns=CORRUPTED_COLUMNS,
        )
        variants_frame = pd.DataFrame(
            [(variant_id, row.image_id, row.corruption_kind, float(row.corruption_level))],
            columns=CORRUPTED_COLUMNS[:4],
        )
        expected_target = build_corrupted_targets(
            corrupted_frame,
            variants_frame,
            ground_truth,
            matching_parameters,
            cost_profile,
        ).iloc[0]
        assert np.isclose(row.effort, float(expected_target["effort"]))
        assert row.effort_level == expected_target["effort_level"]
        assert row.bad == int(expected_target["bad"])
        assert row.critical_miss == int(expected_target["critical_miss"])
        assert row.oracle_route == expected_target["oracle_route"]

    tight_configuration = {
        "dataset": {**configuration["dataset"], "maximum_boxes": 1},
    }
    filtered = build_vlm_judge_samples(
        "estimator_val",
        predictions,
        ground_truth,
        targets,
        image_sizes,
        tight_configuration,
    )
    assert filtered.attrs["skipped_too_many_boxes"] >= 1
    assert (filtered["n_boxes"] <= 1).all()
