"""P4-T2: Student forward on a fake batch, head shapes, parameter budget (PROJECT_PLAN §11)."""

import pytest

torch = pytest.importorskip("torch")

from alce.configuration import load_configuration  # noqa: E402
from alce.model.student import (  # noqa: E402
    BOX_VERDICT_NAMES,
    CONTEXT_ATTRIBUTES,
    ERROR_COUNT_NAMES,
    Student,
    StudentConfiguration,
    example_inputs,
    parameter_count,
    summarize_predictions,
)
from alce.model.token_geometry import (  # noqa: E402
    LetterboxGeometry,
    box_region_mask,
    grid_cells,
    prelabel_coverage,
    region_of_interest_align,
)

CONFIGURATION = StudentConfiguration.from_configuration()
BATCH, BOXES = 2, 7


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Student(CONFIGURATION).eval()


def run(model, inputs):
    with torch.no_grad():
        return model(**inputs)


def test_configuration_reads_student_yaml():
    values = load_configuration("student")
    assert CONFIGURATION.model_dimension == values["model_dimension"]
    assert CONFIGURATION.yolo_p5_channels == values["yolo"]["channels"]["p5"]
    assert CONFIGURATION.grid_size("dino") == (22, 40)
    assert CONFIGURATION.grid_size("p3") == (48, 80)
    rows, columns = CONFIGURATION.grid_size("p4")
    p5_rows, p5_columns = CONFIGURATION.grid_size("p5")
    assert rows * columns + p5_rows * p5_columns == values["yolo"]["p4_p5_tokens"]


def test_parameter_count_within_budget(model):
    low, high = load_configuration("student")["parameter_budget_millions"]
    assert low * 1e6 <= parameter_count(model) <= high * 1e6


def test_every_head_has_its_shape_and_is_finite(model):
    outputs = run(model, example_inputs(CONFIGURATION, BATCH, BOXES))
    queries = CONFIGURATION.false_negative_queries
    expected = {
        "quality_logit": (BATCH,),
        "time_p50_log1p": (BATCH,),
        "time_p90_log1p": (BATCH,),
        "time_manual_log1p": (BATCH,),
        "error_count_log_rates": (BATCH, len(ERROR_COUNT_NAMES)),
        "box_true_positive_logit": (BATCH, BOXES),
        "box_iou_logit": (BATCH, BOXES),
        "box_class_swapped_logit": (BATCH, BOXES),
        "box_verdict_logits": (BATCH, BOXES, len(BOX_VERDICT_NAMES)),
        "missed_per_cell_log_rates": (BATCH, 3, 3),
        "branch_gates": (BATCH, 4),
        "false_negative_objectness_logit": (BATCH, queries),
        "false_negative_class_logits": (BATCH, queries, CONFIGURATION.number_of_classes),
        "false_negative_boxes": (BATCH, queries, 4),
        "false_negative_count": (BATCH,),
        **{f"{name}_logits": (BATCH, len(values)) for name, values in CONTEXT_ATTRIBUTES.items()},
    }
    assert {name: tuple(value.shape) for name, value in outputs.items()} == expected
    assert all(torch.isfinite(value).all() for value in outputs.values())
    assert (outputs["time_p90_log1p"] >= outputs["time_p50_log1p"]).all()
    boxes = outputs["false_negative_boxes"]
    assert ((boxes >= 0) & (boxes <= 1)).all()


def test_full_maximum_boxes_batch_runs(model):
    outputs = run(model, example_inputs(CONFIGURATION, 1))
    assert outputs["box_true_positive_logit"].shape == (1, CONFIGURATION.maximum_boxes)


def test_image_without_any_box_stays_finite(model):
    inputs = example_inputs(CONFIGURATION, BATCH, BOXES)
    inputs["box_padding_mask"][:] = True
    outputs = run(model, inputs)
    assert all(torch.isfinite(value).all() for value in outputs.values())


def test_box_order_does_not_matter(model):
    """Block 2 has no order encoding: permuting boxes permutes per-box outputs only."""
    inputs = example_inputs(CONFIGURATION, BATCH, BOXES)
    permutation = torch.randperm(BOXES, generator=torch.Generator().manual_seed(1))
    permuted = dict(inputs)
    for name in ("box_features", "box_geometry", "box_padding_mask"):
        permuted[name] = inputs[name][:, permutation]
    original, shuffled = run(model, inputs), run(model, permuted)
    torch.testing.assert_close(shuffled["quality_logit"], original["quality_logit"])
    torch.testing.assert_close(shuffled["false_negative_count"], original["false_negative_count"])
    torch.testing.assert_close(
        shuffled["box_true_positive_logit"], original["box_true_positive_logit"][:, permutation]
    )


def test_extra_padding_slots_change_nothing(model):
    inputs = example_inputs(CONFIGURATION, BATCH, BOXES)
    padded = dict(inputs)
    extra = 5
    padded["box_features"] = torch.cat(
        [inputs["box_features"], torch.randn(BATCH, extra, CONFIGURATION.box_feature_count)], 1
    )
    padded["box_geometry"] = torch.cat(
        [inputs["box_geometry"], torch.full((BATCH, extra, 4), 0.5)], 1
    )
    padded["box_padding_mask"] = torch.cat(
        [inputs["box_padding_mask"], torch.ones(BATCH, extra, dtype=torch.bool)], 1
    )
    original, with_padding = run(model, inputs), run(model, padded)
    for name in ("quality_logit", "time_p50_log1p", "error_count_log_rates"):
        torch.testing.assert_close(with_padding[name], original[name], atol=1e-5, rtol=1e-5)
    real = ~inputs["box_padding_mask"]
    torch.testing.assert_close(
        with_padding["box_true_positive_logit"][:, :BOXES][real],
        original["box_true_positive_logit"][real],
        atol=1e-5,
        rtol=1e-5,
    )


def test_gradients_reach_every_parameter():
    torch.manual_seed(0)
    model = Student(CONFIGURATION).train()
    outputs = model(**example_inputs(CONFIGURATION, BATCH, BOXES))
    total = sum(value.float().sum() for value in outputs.values())
    total.backward()
    missing = [name for name, value in model.named_parameters() if value.grad is None]
    assert missing == []


def test_summary_has_prediction_columns(model):
    summary = summarize_predictions(run(model, example_inputs(CONFIGURATION, BATCH, BOXES)))
    assert set(summary) == {
        "q_hat",
        "t50",
        "t90",
        "t_manual",
        "n_fp_hat",
        "n_fn_hat",
        "n_loc_hat",
        "n_cls_hat",
        "p_fn_person",
    }
    assert ((summary["q_hat"] > 0) & (summary["q_hat"] < 1)).all()
    assert ((summary["p_fn_person"] >= 0) & (summary["p_fn_person"] <= 1)).all()
    assert (summary["t90"] >= summary["t50"]).all()


# ---- token geometry -----------------------------------------------------------------------


def test_yolo_letterbox_cells_include_the_padding_rows():
    geometry = LetterboxGeometry.from_sizes(1280, 720, 640, 384)
    assert (geometry.content_height, geometry.pad_top, geometry.pad_left) == (360, 12.0, 0.0)
    cells = grid_cells(48, 80, geometry)
    assert cells.shape == (3840, 4)
    torch.testing.assert_close(cells[0], torch.tensor([0.0, -12 / 360, 8 / 640, -4 / 360]))
    torch.testing.assert_close(cells[-1, 3], torch.tensor(372 / 360))


def test_dino_cells_tile_the_image():
    cells = grid_cells(22, 40, LetterboxGeometry.direct_resize(640, 352))
    torch.testing.assert_close(cells[0], torch.tensor([0.0, 0.0, 1 / 40, 1 / 22]))
    torch.testing.assert_close(cells[-1, 2:], torch.tensor([1.0, 1.0]))


def test_region_mask_and_coverage():
    cells = torch.tensor([[0.0, 0.0, 0.5, 0.5], [0.5, 0.0, 1.0, 0.5], [0.0, 0.5, 0.5, 1.0]])
    box = torch.tensor([[[0.25, 0.25, 0.5, 0.5]]])  # covers exactly the first cell
    torch.testing.assert_close(box_region_mask(box, cells, 1.0), torch.tensor([[[1.0, 0, 0]]]))
    enlarged = box_region_mask(box, cells, 1.5)  # now overlaps the neighbours too
    torch.testing.assert_close(enlarged, torch.tensor([[[1.0, 1.0, 1.0]]]))
    coverage = prelabel_coverage(box, torch.tensor([[False]]), cells)
    torch.testing.assert_close(coverage, torch.tensor([[1.0, 0.0, 0.0]]))
    padded = prelabel_coverage(box, torch.tensor([[True]]), cells)
    torch.testing.assert_close(padded, torch.zeros(1, 3))


def test_region_of_interest_align_matches_torchvision():
    ops = pytest.importorskip("torchvision.ops")
    generator = torch.Generator().manual_seed(0)
    feature_map = torch.randn(2, 5, 12, 20, generator=generator)
    corners = torch.tensor(
        [
            [[8.0, 8.0, 60.0, 40.0], [100.0, 20.0, 150.0, 90.0], [3.0, 3.0, 13.0, 9.0]],
            [[20.0, 30.0, 140.0, 80.0], [0.5, 0.5, 159.0, 95.0], [70.0, 10.0, 71.0, 11.0]],
        ]
    )  # pixels of a 160x96 input, stride 8, inside the map
    ours = region_of_interest_align(feature_map, corners, 3, spatial_scale=1 / 8)
    batch_index = torch.arange(2.0).repeat_interleave(3)[:, None]
    reference = ops.roi_align(
        feature_map,
        torch.cat([batch_index, corners.reshape(-1, 4)], dim=1),
        output_size=3,
        spatial_scale=1 / 8,
        sampling_ratio=2,
        aligned=True,
    )
    torch.testing.assert_close(ours, reference.reshape(2, 3, -1), atol=1e-5, rtol=1e-5)


def test_onnx_export_needs_no_plugin(tmp_path):
    """P7-T1 path: the TorchScript exporter (the dynamo one fails on SDPA with a mask) and
    no RoiAlign node, which TensorRT on Windows cannot load (plugin missing)."""
    onnx = pytest.importorskip("onnx")
    model = Student(CONFIGURATION).eval()
    inputs = example_inputs(CONFIGURATION, 1, BOXES)
    path = tmp_path / "student.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model,
            tuple(inputs.values()),
            str(path),
            input_names=list(inputs),
            opset_version=17,
            dynamo=False,
        )
    operators = {node.op_type for node in onnx.load(str(path)).graph.node}
    assert "GridSample" in operators and "RoiAlign" not in operators
