"""Where every Student token sits in the original image (PROJECT_PLAN §10, P4-T2).

All geometry is in normalised coordinates of the original BDD image (0-1, like
yolo_preds.parquet `cx, cy, w, h`). Two pixel grids feed the Student:

  * YOLO26 neck maps (P3 48x80, P4 24x40, P5 12x20) and the heatmap live on the letterboxed
    640x384 input: the 1280x720 image is scaled by 0.5 and padded 12 px top and bottom
    (spike S1), so their top and bottom rows lie partly outside the image.
  * DINOv3 patches (22x40) come from a direct resize to 640x352 (spike S2): no padding.

Each token is a cell rectangle (x1, y1, x2, y2); masks and coverage compare those
rectangles with the pre-label boxes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LetterboxGeometry:
    """Placement of the original image inside the network input (pixels of the input)."""

    input_width: int
    input_height: int
    content_width: float
    content_height: float
    pad_left: float
    pad_top: float

    @classmethod
    def from_sizes(
        cls, image_width: int, image_height: int, input_width: int, input_height: int
    ) -> LetterboxGeometry:
        scale = min(input_width / image_width, input_height / image_height)
        content_width = round(image_width * scale)
        content_height = round(image_height * scale)
        return cls(
            input_width=input_width,
            input_height=input_height,
            content_width=content_width,
            content_height=content_height,
            pad_left=(input_width - content_width) / 2,
            pad_top=(input_height - content_height) / 2,
        )

    @classmethod
    def direct_resize(cls, input_width: int, input_height: int) -> LetterboxGeometry:
        return cls(input_width, input_height, input_width, input_height, 0.0, 0.0)

    def to_input_pixels(self, corners: torch.Tensor) -> torch.Tensor:
        """(..., 4) normalised x1, y1, x2, y2 -> pixels of the network input."""
        scale = corners.new_tensor(
            [self.content_width, self.content_height, self.content_width, self.content_height]
        )
        offset = corners.new_tensor([self.pad_left, self.pad_top, self.pad_left, self.pad_top])
        return corners * scale + offset


def grid_cells(rows: int, columns: int, geometry: LetterboxGeometry) -> torch.Tensor:
    """(rows * columns, 4) cell rectangles, row-major, in normalised original-image coordinates."""
    cell_width = geometry.input_width / columns
    cell_height = geometry.input_height / rows
    row_index, column_index = torch.meshgrid(
        torch.arange(rows, dtype=torch.float32),
        torch.arange(columns, dtype=torch.float32),
        indexing="ij",
    )
    x1 = (column_index * cell_width - geometry.pad_left) / geometry.content_width
    y1 = (row_index * cell_height - geometry.pad_top) / geometry.content_height
    x2 = x1 + cell_width / geometry.content_width
    y2 = y1 + cell_height / geometry.content_height
    return torch.stack([x1, y1, x2, y2], dim=-1).reshape(-1, 4)


def center_size_to_corners(boxes: torch.Tensor, expansion: float = 1.0) -> torch.Tensor:
    """(..., 4) cx, cy, w, h -> x1, y1, x2, y2, width and height multiplied by `expansion`."""
    center_x, center_y, width, height = boxes.unbind(-1)
    half_width, half_height = width * expansion / 2, height * expansion / 2
    return torch.stack(
        [
            center_x - half_width,
            center_y - half_height,
            center_x + half_width,
            center_y + half_height,
        ],
        dim=-1,
    )


def intersection_area(boxes: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """boxes (B, N, 4) and cells (L, 4) as corners -> (B, N, L) overlap area."""
    left = torch.maximum(boxes[..., None, 0], cells[:, 0])
    top = torch.maximum(boxes[..., None, 1], cells[:, 1])
    right = torch.minimum(boxes[..., None, 2], cells[:, 2])
    bottom = torch.minimum(boxes[..., None, 3], cells[:, 3])
    return (right - left).clamp(min=0) * (bottom - top).clamp(min=0)


def box_region_mask(
    box_geometry: torch.Tensor, cells: torch.Tensor, expansion: float
) -> torch.Tensor:
    """M_k of block 1: (B, N, L) = 1 where cell overlaps the box enlarged `expansion` times."""
    corners = center_size_to_corners(box_geometry, expansion)
    return (intersection_area(corners, cells) > 0).to(box_geometry.dtype)


def prelabel_coverage(
    box_geometry: torch.Tensor, box_padding_mask: torch.Tensor, cells: torch.Tensor
) -> torch.Tensor:
    """coverage of block 3: (B, L) largest fraction of each cell covered by one real box."""
    corners = center_size_to_corners(box_geometry)
    cell_area = ((cells[:, 2] - cells[:, 0]) * (cells[:, 3] - cells[:, 1])).clamp(min=1e-12)
    fraction = intersection_area(corners, cells) / cell_area
    fraction = fraction.masked_fill(box_padding_mask[..., None], 0.0)
    return fraction.amax(dim=1) if fraction.shape[1] else fraction.new_zeros(fraction.shape[0], 0)


def sinusoidal_position_encoding(cells: torch.Tensor, dimension: int) -> torch.Tensor:
    """(L, 4) cell rectangles -> (L, dimension) fixed 2D sine/cosine code of the cell centre."""
    if dimension % 4:
        raise ValueError(f"dimension {dimension} must be divisible by 4")
    centers = torch.stack(
        [(cells[:, 0] + cells[:, 2]) / 2, (cells[:, 1] + cells[:, 3]) / 2], dim=-1
    )
    frequency_count = dimension // 4
    frequencies = torch.exp(
        torch.arange(frequency_count, dtype=torch.float32) * (-math.log(1000.0) / frequency_count)
    )
    angles = centers[..., None] * 2 * math.pi * frequencies * 32  # periods from 1/32 to ~30
    encoding = torch.cat([angles.sin(), angles.cos()], dim=-1)  # (L, 2, dimension / 2)
    return encoding.reshape(cells.shape[0], dimension)


def region_of_interest_align(
    feature_map: torch.Tensor,
    corners: torch.Tensor,
    output_size: int,
    spatial_scale: float,
    sampling_ratio: int = 2,
) -> torch.Tensor:
    """RoIAlign (aligned=True) written with grid_sample: (B, C, H, W), (B, N, 4) -> (B, N, C*S*S).

    `corners` are x1, y1, x2, y2 in pixels of the network input. Same sampling as
    torchvision.ops.roi_align(aligned=True): each of the S x S bins averages
    sampling_ratio^2 bilinear samples. grid_sample exports to the ONNX GridSample op, which
    TensorRT runs natively (the RoiAlign op needs a plugin that the Windows build lacks).
    Samples outside the map take the nearest edge value: identical to torchvision within
    one pixel of the map, where torchvision also clamps (beyond, torchvision reads zeros).
    """
    batch, channels, height, width = feature_map.shape
    box_count = corners.shape[1]
    points_per_side = output_size * sampling_ratio
    scaled = corners * spatial_scale - 0.5  # aligned: pixel i has its centre at index i
    left, top, right, bottom = scaled.unbind(-1)
    steps = (torch.arange(points_per_side, device=corners.device).to(corners.dtype) + 0.5) / (
        points_per_side
    )
    sample_x = left[..., None] + (right - left)[..., None] * steps  # (B, N, P)
    sample_y = top[..., None] + (bottom - top)[..., None] * steps
    normalized_x = (2 * sample_x + 1) / width - 1  # align_corners=False convention
    normalized_y = (2 * sample_y + 1) / height - 1
    grid = torch.stack(
        [
            normalized_x[:, :, None, :].expand(batch, box_count, points_per_side, points_per_side),
            normalized_y[:, :, :, None].expand(batch, box_count, points_per_side, points_per_side),
        ],
        dim=-1,
    ).reshape(batch, box_count * points_per_side, points_per_side, 2)
    samples = torch.nn.functional.grid_sample(
        feature_map,
        grid.to(feature_map.dtype),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )  # (B, C, N * P, P)
    samples = samples.reshape(
        batch, channels, box_count, output_size, sampling_ratio, output_size, sampling_ratio
    ).mean(dim=(4, 6))  # (B, C, N, S, S)
    return samples.permute(0, 2, 1, 3, 4).reshape(
        batch, box_count, channels * output_size * output_size
    )
