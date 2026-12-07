"""Student network (PROJECT_PLAN §10, P4-T2): four fusion blocks + heads, ~3-5 M parameters.

Inputs (one batch, B images, N box slots padded to at most `maximum_boxes`):
  yolo_p3 (B, 128, 48, 80), yolo_p4 (B, 256, 24, 40), yolo_p5 (B, 512, 12, 20)
      frozen YOLO26-s neck on the letterboxed 640x384 input (feature cache, P2-T1)
  dino (B, 881, 384)          frozen DINOv3 CLS + 880 patch tokens, 22x40 grid (cache)
  box_features (B, N, F_box)  per pre-label box features (box_tokens.py, P4-T1)
  box_geometry (B, N, 4)      pre-label cx, cy, w, h normalised to the original image
  box_padding_mask (B, N)     True = empty slot
  heatmap (B, 12, 48, 80)     heatmap channels on the P3 grid (heatmap.py, P4-T1)
  image_statistics (B, 64)    image_statistics v1 (P1-T5)

Blocks:
  input   P4 + P5 -> Conv1x1 -> 1,200 tokens + level embedding; DINO -> Linear 384 -> 256;
          every grid token gets a fixed 2D position code of its cell in the original image.
          Box token = MLP(F_box, geometry) + RoIAlign of projected P3 on the box and on the
          box enlarged x1.5 ("misalignment map": context minus box, a sign of a loose box).
  block 1 boxes cross-attend to [DINO CLS + patches + P4 + P5], bias -beta * (1 - M_k),
          M_k = cells overlapping the box enlarged x1.5 (CLS always visible).
  block 2 boxes self-attend, no order encoding, padding masked.
  block 3 24 FN queries over [DINO patches + heatmap map], bias -gamma * coverage (fn_queries).
  block 4 attention pooling -> z_img, z_box, z_fn, z_stat; g = sigmoid(W_g [z...]);
          z = sum g_k * z_k -> MLP 256 -> 256 -> 256.

Heads: quality logit (Q), log1p(seconds) of time P50 and P90 (P90 = P50 + softplus, never below),
log1p manual time, Poisson log-rates of (n_fp, n_fn, n_loc, n_cls), per box (p_TP, IoU,
p_swapped), FN queries, VLM context attributes and VLM distillation (box verdicts,
missed objects per 3x3 cell). Losses are P4-T3.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, get_args

import torch
from torch import nn
from torch.nn import functional

from alce.data.bdd_labels import BDD_IMAGE_SIZE
from alce.data.class_mapping import BDD_CLASSES
from alce.model.attention import (
    AttentionPooling,
    CrossAttentionLayer,
    SelfAttentionLayer,
)
from alce.model.fn_queries import FalseNegativeQueryBlock, inverse_softplus
from alce.model.token_geometry import (
    LetterboxGeometry,
    box_region_mask,
    center_size_to_corners,
    grid_cells,
    prelabel_coverage,
    region_of_interest_align,
    sinusoidal_position_encoding,
)
from alce.vlm.prompt import (
    GRID_COLUMNS,
    GRID_ROWS,
    BoxVerdictName,
    Lighting,
    OcclusionLevel,
    SceneDifficulty,
)

ERROR_COUNT_NAMES = ("n_fp", "n_fn", "n_loc", "n_cls")  # order of error_count_log_rates
BOX_VERDICT_NAMES = get_args(BoxVerdictName)
CONTEXT_ATTRIBUTES = {
    "occlusion_level": get_args(OcclusionLevel),
    "scene_difficulty": get_args(SceneDifficulty),
    "lighting": get_args(Lighting),
}
NO_OBJECT_CLASS = len(BDD_CLASSES)  # FN class index after the 10 BDD classes
PERSON_CLASS_INDICES = (BDD_CLASSES.index("pedestrian"), BDD_CLASSES.index("rider"))
BRANCH_NAMES = ("image", "box", "false_negative", "statistics")  # order of block 4 gates
YOLO_STRIDES = {"p3": 8, "p4": 16, "p5": 32}
DINO_PATCH_SIZE = 16


@dataclass(frozen=True)
class StudentConfiguration:
    model_dimension: int = 256
    attention_heads: int = 8
    layers_per_block: int = 2
    feed_forward_dimension: int = 512
    dropout: float = 0.1
    maximum_boxes: int = 100
    false_negative_queries: int = 24
    number_of_classes: int = 11
    box_region_expansion: float = 1.5
    box_feature_count: int = 24
    heatmap_channels: int = 12
    image_statistics: int = 64
    dino_dimension: int = 384
    dino_input_width: int = 640
    dino_input_height: int = 352
    yolo_input_width: int = 640
    yolo_input_height: int = 384
    yolo_p3_channels: int = 128
    yolo_p4_channels: int = 256
    yolo_p5_channels: int = 512
    p3_projection_channels: int = 48
    region_of_interest_size: int = 3
    gate_hidden_dimension: int = 64
    initial_box_region_weight: float = 2.0
    initial_coverage_weight: float = 1.0

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> StudentConfiguration:
        """configs/student.yaml (nested sections flattened by the names below)."""
        heatmap = values.get("heatmap", {})
        dino = values.get("dino", {})
        yolo = values.get("yolo", {})
        channels = yolo.get("channels", {})
        flat = {
            **{key: value for key, value in values.items() if not isinstance(value, dict)},
            "heatmap_channels": heatmap.get("channels"),
            "dino_dimension": dino.get("dimension"),
            "dino_input_width": dino.get("input_width"),
            "dino_input_height": dino.get("input_height"),
            "yolo_input_width": yolo.get("input_width"),
            "yolo_input_height": yolo.get("input_height"),
            "yolo_p3_channels": channels.get("p3"),
            "yolo_p4_channels": channels.get("p4"),
            "yolo_p5_channels": channels.get("p5"),
        }
        known = {field.name for field in fields(cls)}
        return cls(
            **{key: value for key, value in flat.items() if key in known and value is not None}
        )

    @classmethod
    def from_configuration(cls) -> StudentConfiguration:
        from alce.configuration import load_configuration

        return cls.from_mapping(load_configuration("student"))

    def grid_size(self, level: str) -> tuple[int, int]:
        """(rows, columns) of a token grid: p3 / p4 / p5 / dino."""
        if level == "dino":
            return (
                self.dino_input_height // DINO_PATCH_SIZE,
                self.dino_input_width // DINO_PATCH_SIZE,
            )
        stride = YOLO_STRIDES[level]
        return self.yolo_input_height // stride, self.yolo_input_width // stride


def multilayer_perceptron(input_dimension: int, dimension: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dimension, dimension), nn.GELU(), nn.Linear(dimension, dimension)
    )


class Student(nn.Module):
    def __init__(self, configuration: StudentConfiguration | None = None) -> None:
        super().__init__()
        configuration = configuration or StudentConfiguration()
        self.configuration = configuration
        dimension = configuration.model_dimension
        heads = configuration.attention_heads
        hidden = configuration.feed_forward_dimension
        dropout = configuration.dropout
        layer_count = configuration.layers_per_block

        # geometry of every grid token, fixed buffers
        image_width, image_height = BDD_IMAGE_SIZE
        self.yolo_geometry = LetterboxGeometry.from_sizes(
            image_width,
            image_height,
            configuration.yolo_input_width,
            configuration.yolo_input_height,
        )
        dino_geometry = LetterboxGeometry.direct_resize(
            configuration.dino_input_width, configuration.dino_input_height
        )
        cells = {
            "dino": grid_cells(*configuration.grid_size("dino"), dino_geometry),
            "p4": grid_cells(*configuration.grid_size("p4"), self.yolo_geometry),
            "p5": grid_cells(*configuration.grid_size("p5"), self.yolo_geometry),
            # heatmap map is pooled 2x2 from the P3 grid
            "heatmap": grid_cells(
                configuration.grid_size("p3")[0] // 2,
                configuration.grid_size("p3")[1] // 2,
                self.yolo_geometry,
            ),
        }
        for name, cell_rectangles in cells.items():
            self.register_buffer(f"{name}_cells", cell_rectangles, persistent=False)
            self.register_buffer(
                f"{name}_position",
                sinusoidal_position_encoding(cell_rectangles, dimension),
                persistent=False,
            )

        # input projections
        self.p4_projection = nn.Conv2d(configuration.yolo_p4_channels, dimension, 1)
        self.p5_projection = nn.Conv2d(configuration.yolo_p5_channels, dimension, 1)
        self.dino_projection = nn.Linear(configuration.dino_dimension, dimension)
        # levels: 0 P4, 1 P5, 2 DINO patch, 3 DINO CLS, 4 heatmap map
        self.level_embedding = nn.Parameter(torch.zeros(5, dimension))
        self.p3_projection = nn.Conv2d(
            configuration.yolo_p3_channels, configuration.p3_projection_channels, 1
        )
        region_size = configuration.region_of_interest_size
        self.region_projection = nn.Linear(
            2 * configuration.p3_projection_channels * region_size * region_size, dimension
        )
        self.box_projection = multilayer_perceptron(configuration.box_feature_count + 4, dimension)
        self.heatmap_fusion = nn.Sequential(
            nn.Conv2d(
                configuration.heatmap_channels + configuration.p3_projection_channels,
                dimension,
                3,
                padding=1,
            ),
            nn.GELU(),
        )
        self.statistics_projection = multilayer_perceptron(
            configuration.image_statistics, dimension
        )

        # block 1: boxes -> image memory, bias -beta * (1 - M_k)
        self.box_region_weight = nn.Parameter(
            torch.full((heads,), inverse_softplus(configuration.initial_box_region_weight))
        )
        self.box_to_image = nn.ModuleList(
            CrossAttentionLayer(dimension, heads, hidden, dropout) for _ in range(layer_count)
        )
        # block 2: boxes <-> boxes
        self.box_to_box = nn.ModuleList(
            SelfAttentionLayer(dimension, heads, hidden, dropout) for _ in range(layer_count)
        )
        self.box_norm = nn.LayerNorm(dimension)
        # block 3: FN queries
        self.false_negative_block = FalseNegativeQueryBlock(
            dimension,
            heads,
            hidden,
            layer_count,
            configuration.false_negative_queries,
            configuration.number_of_classes,
            configuration.initial_coverage_weight,
            dropout,
        )
        # block 4: pooling + gated fusion
        self.image_pooling = AttentionPooling(dimension)
        self.box_pooling = AttentionPooling(dimension, empty_token=True)
        self.false_negative_pooling = AttentionPooling(dimension)
        branch_count = len(BRANCH_NAMES)
        self.gate = nn.Sequential(
            nn.Linear(branch_count * dimension, configuration.gate_hidden_dimension),
            nn.GELU(),
            nn.Linear(configuration.gate_hidden_dimension, branch_count * dimension),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dimension, dimension),
            nn.GELU(),
        )

        # heads
        self.per_box_head = nn.Linear(dimension, 3)  # p_TP, IoU, p_swapped (logits)
        self.box_verdict_head = nn.Linear(dimension, len(BOX_VERDICT_NAMES))
        self.quality_head = nn.Linear(dimension, 1)
        self.time_head = nn.Linear(dimension, 3)  # log1p T50, gap to log1p T90, log1p T_manual
        self.error_count_head = nn.Linear(dimension, len(ERROR_COUNT_NAMES))
        self.missed_per_cell_head = nn.Linear(dimension, GRID_ROWS * GRID_COLUMNS)
        self.context_heads = nn.ModuleDict(
            {name: nn.Linear(dimension, len(values)) for name, values in CONTEXT_ATTRIBUTES.items()}
        )

    # ---- input tokens -------------------------------------------------------------------

    def _grid_tokens(self, feature_map: torch.Tensor, level: int, position: torch.Tensor):
        tokens = feature_map.flatten(2).transpose(1, 2)
        return tokens + self.level_embedding[level] + position.to(tokens.dtype)

    def _box_tokens(
        self,
        projected_p3: torch.Tensor,
        box_features: torch.Tensor,
        box_geometry: torch.Tensor,
    ) -> torch.Tensor:
        regions = []
        for expansion in (1.0, self.configuration.box_region_expansion):
            corners = center_size_to_corners(box_geometry, expansion)
            regions.append(
                region_of_interest_align(
                    projected_p3,
                    self.yolo_geometry.to_input_pixels(corners),
                    self.configuration.region_of_interest_size,
                    spatial_scale=1.0 / YOLO_STRIDES["p3"],
                )
            )
        inside, context = regions
        region_tokens = self.region_projection(torch.cat([inside, context - inside], dim=-1))
        box_inputs = torch.cat([box_features, box_geometry], dim=-1)
        return self.box_projection(box_inputs) + region_tokens

    # ---- forward ------------------------------------------------------------------------

    def forward(
        self,
        yolo_p3: torch.Tensor,
        yolo_p4: torch.Tensor,
        yolo_p5: torch.Tensor,
        dino: torch.Tensor,
        box_features: torch.Tensor,
        box_geometry: torch.Tensor,
        box_padding_mask: torch.Tensor,
        heatmap: torch.Tensor,
        image_statistics: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch = yolo_p3.shape[0]
        box_padding_mask = box_padding_mask.bool()

        # input tokens
        p4_tokens = self._grid_tokens(self.p4_projection(yolo_p4), 0, self.p4_position)
        p5_tokens = self._grid_tokens(self.p5_projection(yolo_p5), 1, self.p5_position)
        dino_tokens = self.dino_projection(dino)
        dino_class_token = dino_tokens[:, :1] + self.level_embedding[3]
        dino_patches = dino_tokens[:, 1:] + self.level_embedding[2] + self.dino_position
        image_memory = torch.cat([dino_class_token, dino_patches, p4_tokens, p5_tokens], dim=1)
        projected_p3 = self.p3_projection(yolo_p3)
        boxes = self._box_tokens(projected_p3, box_features, box_geometry)

        # block 1: each box looks mostly at its enlarged region (CLS always visible)
        grid_cells_of_memory = torch.cat([self.dino_cells, self.p4_cells, self.p5_cells])
        region = box_region_mask(
            box_geometry, grid_cells_of_memory, self.configuration.box_region_expansion
        )
        region = torch.cat([region.new_ones(*region.shape[:2], 1), region], dim=-1)
        beta = functional.softplus(self.box_region_weight)
        region_bias = -beta[None, :, None, None] * (1.0 - region[:, None])  # (B, heads, N, L)
        for layer in self.box_to_image:
            boxes = layer(boxes, image_memory, region_bias)

        # block 2: boxes see each other
        for layer in self.box_to_box:
            boxes = layer(boxes, key_padding_mask=box_padding_mask)
        boxes = self.box_norm(boxes)

        # block 3: FN queries over DINO patches + heatmap map, away from covered cells
        heatmap_map = self.heatmap_fusion(torch.cat([heatmap, projected_p3], dim=1))
        heatmap_tokens = self._grid_tokens(
            functional.avg_pool2d(heatmap_map, 2), 4, self.heatmap_position
        )
        patch_memory = torch.cat([dino_patches, heatmap_tokens], dim=1)
        coverage = prelabel_coverage(
            box_geometry, box_padding_mask, torch.cat([self.dino_cells, self.heatmap_cells])
        )
        queries, false_negative_outputs = self.false_negative_block(patch_memory, coverage)

        # block 4: gated fusion
        branches = torch.stack(
            [
                self.image_pooling(image_memory),
                self.box_pooling(boxes, box_padding_mask),
                self.false_negative_pooling(queries),
                self.statistics_projection(image_statistics),
            ],
            dim=1,
        )  # (B, 4, d)
        gates = torch.sigmoid(self.gate(branches.flatten(1))).view_as(branches)
        fused = self.fusion((gates * branches).sum(dim=1))

        # heads
        per_box = self.per_box_head(boxes)
        time = self.time_head(fused)
        outputs = {
            "quality_logit": self.quality_head(fused).squeeze(-1),
            "time_p50_log1p": time[:, 0],
            "time_p90_log1p": time[:, 0] + functional.softplus(time[:, 1]),
            "time_manual_log1p": time[:, 2],
            "error_count_log_rates": self.error_count_head(fused),
            "box_true_positive_logit": per_box[..., 0],
            "box_iou_logit": per_box[..., 1],
            "box_class_swapped_logit": per_box[..., 2],
            "box_verdict_logits": self.box_verdict_head(boxes),
            "missed_per_cell_log_rates": self.missed_per_cell_head(fused).view(
                batch, GRID_ROWS, GRID_COLUMNS
            ),
            "branch_gates": gates.mean(dim=-1),  # (B, 4) for analysis of block 4
            **false_negative_outputs,
        }
        for name, head in self.context_heads.items():
            outputs[f"{name}_logits"] = head(fused)
        return outputs


def parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def summarize_predictions(outputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Head outputs -> the per-image values of predictions.parquet (before calibration).

    p_fn_person: probability that at least one FN query is a real pedestrian or rider,
    1 - prod_q (1 - p_obj_q * p(pedestrian or rider)_q), used by the pi_max routing rule.
    """
    counts = outputs["error_count_log_rates"].exp()
    class_probabilities = outputs["false_negative_class_logits"].softmax(dim=-1)
    person_probability = class_probabilities[..., list(PERSON_CLASS_INDICES)].sum(dim=-1)
    person_per_query = outputs["false_negative_objectness_logit"].sigmoid() * person_probability
    return {
        "q_hat": outputs["quality_logit"].sigmoid(),
        "t50": outputs["time_p50_log1p"].expm1(),
        "t90": outputs["time_p90_log1p"].expm1(),
        "t_manual": outputs["time_manual_log1p"].expm1(),
        **{f"{name}_hat": counts[:, index] for index, name in enumerate(ERROR_COUNT_NAMES)},
        "p_fn_person": 1.0 - torch.prod(1.0 - person_per_query, dim=-1),
    }


def example_inputs(
    configuration: StudentConfiguration,
    batch_size: int = 2,
    box_count: int | None = None,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Random inputs of the real shapes (tests, export, latency)."""
    generator = torch.Generator().manual_seed(seed)
    box_count = configuration.maximum_boxes if box_count is None else box_count
    p3_rows, p3_columns = configuration.grid_size("p3")
    p4_rows, p4_columns = configuration.grid_size("p4")
    p5_rows, p5_columns = configuration.grid_size("p5")
    dino_rows, dino_columns = configuration.grid_size("dino")

    def random(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator)

    centers = torch.rand(batch_size, box_count, 2, generator=generator) * 0.8 + 0.1
    sizes = torch.rand(batch_size, box_count, 2, generator=generator) * 0.2 + 0.01
    box_padding_mask = torch.zeros(batch_size, box_count, dtype=torch.bool)
    if box_count:
        box_padding_mask[0, box_count // 2 :] = True  # first image half full
    return {
        "yolo_p3": random(batch_size, configuration.yolo_p3_channels, p3_rows, p3_columns),
        "yolo_p4": random(batch_size, configuration.yolo_p4_channels, p4_rows, p4_columns),
        "yolo_p5": random(batch_size, configuration.yolo_p5_channels, p5_rows, p5_columns),
        "dino": random(batch_size, 1 + dino_rows * dino_columns, configuration.dino_dimension),
        "box_features": random(batch_size, box_count, configuration.box_feature_count),
        "box_geometry": torch.cat([centers, sizes], dim=-1),
        "box_padding_mask": box_padding_mask,
        "heatmap": torch.rand(
            batch_size, configuration.heatmap_channels, p3_rows, p3_columns, generator=generator
        ),
        "image_statistics": random(batch_size, configuration.image_statistics),
    }
