"""Pool DINOv3 patch tokens by pre-label boxes (PROJECT_PLAN §6.2, dense branch, advanced).

Boxes (original-image pixels) map to patch cells by scaling with the resize factor; the image
was resized whole, so cell (r, c) covers pixels [c*W/columns, (c+1)*W/columns) x [...]. A box
smaller than a patch falls back to the patch containing its centre ("soft ROI"); exact
localisation from patch features is not guaranteed.

Per image (stored), group "dinov3_dense":
  object_context_cosine_mean / _minimum   box embedding vs its surrounding ring
  object_variance_mean                    token variance inside boxes
  uncovered_fraction                      share of patches outside every box
  uncovered_norm_mean / _maximum          token norm outside boxes
  uncovered_to_covered_cosine             mean uncovered vs mean covered embedding
  uncovered_to_global_cosine              mean uncovered vs mean of all patches
  uncovered_outlier_fraction              uncovered patches whose norm > 2 std above mean
  uncovered_mean_000..D-1                 mean uncovered embedding (PCA later, train only)
Regions outside boxes are context, not assumed false negatives.
"""

from __future__ import annotations

import numpy as np

from alce.features.handcrafted import GROUP_SEPARATOR

DENSE_STATISTIC_NAMES = (
    "object_context_cosine_mean",
    "object_context_cosine_minimum",
    "object_variance_mean",
    "uncovered_fraction",
    "uncovered_norm_mean",
    "uncovered_norm_maximum",
    "uncovered_to_covered_cosine",
    "uncovered_to_global_cosine",
    "uncovered_outlier_fraction",
)


def dense_column_names(embedding_size: int) -> list[str]:
    prefix = f"dinov3_dense{GROUP_SEPARATOR}"
    return [f"{prefix}{name}" for name in DENSE_STATISTIC_NAMES] + [
        f"{prefix}uncovered_mean_{index:03d}" for index in range(embedding_size)
    ]


def box_to_cells(
    box_xyxy, image_width: int, image_height: int, grid_rows: int, grid_columns: int
) -> tuple[int, int, int, int]:
    """Half-open cell range (row_start, row_end, column_start, column_end) covering the box;
    at least one cell (the one holding the centre)."""
    x1, y1, x2, y2 = (float(value) for value in box_xyxy)
    cell_width, cell_height = image_width / grid_columns, image_height / grid_rows
    column_start = int(np.clip(np.floor(x1 / cell_width), 0, grid_columns - 1))
    column_end = int(np.clip(np.ceil(x2 / cell_width), column_start + 1, grid_columns))
    row_start = int(np.clip(np.floor(y1 / cell_height), 0, grid_rows - 1))
    row_end = int(np.clip(np.ceil(y2 / cell_height), row_start + 1, grid_rows))
    # tiny box: keep only the centre cell instead of a 2x2 block of mostly background
    if x2 - x1 < cell_width and y2 - y1 < cell_height:
        center_column = int(np.clip(((x1 + x2) / 2) // cell_width, 0, grid_columns - 1))
        center_row = int(np.clip(((y1 + y2) / 2) // cell_height, 0, grid_rows - 1))
        return center_row, center_row + 1, center_column, center_column + 1
    return row_start, row_end, column_start, column_end


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    return float(first @ second / denominator) if denominator > 0 else 0.0


def dense_features(
    patches: np.ndarray,
    boxes_xyxy: np.ndarray,
    image_width: int,
    image_height: int,
    context_ring_patches: int = 1,
) -> np.ndarray:
    """patches (rows, columns, D) -> 9 statistics + D-dim uncovered mean embedding."""
    grid_rows, grid_columns, embedding_size = patches.shape
    covered = np.zeros((grid_rows, grid_columns), dtype=bool)
    context_cosines, variances = [], []
    for box in np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4):
        row_start, row_end, column_start, column_end = box_to_cells(
            box, image_width, image_height, grid_rows, grid_columns
        )
        covered[row_start:row_end, column_start:column_end] = True
        inside = patches[row_start:row_end, column_start:column_end].reshape(-1, embedding_size)
        ring = np.zeros((grid_rows, grid_columns), dtype=bool)
        ring[
            max(row_start - context_ring_patches, 0) : row_end + context_ring_patches,
            max(column_start - context_ring_patches, 0) : column_end + context_ring_patches,
        ] = True
        ring[row_start:row_end, column_start:column_end] = False
        object_embedding = inside.mean(axis=0)
        if ring.any():
            context_cosines.append(_cosine(object_embedding, patches[ring].mean(axis=0)))
        variances.append(float(inside.var(axis=0).mean()))

    all_patches = patches.reshape(-1, embedding_size)
    global_mean = all_patches.mean(axis=0)
    norms = np.linalg.norm(patches, axis=2)
    uncovered = ~covered
    if uncovered.any():
        uncovered_tokens = patches[uncovered]
        uncovered_mean = uncovered_tokens.mean(axis=0)
        uncovered_norms = norms[uncovered]
        threshold = norms.mean() + 2 * norms.std()
        statistics_uncovered = [
            float(uncovered.mean()),
            float(uncovered_norms.mean()),
            float(uncovered_norms.max()),
            _cosine(uncovered_mean, patches[covered].mean(axis=0)) if covered.any() else 0.0,
            _cosine(uncovered_mean, global_mean),
            float((uncovered_norms > threshold).mean()),
        ]
    else:
        uncovered_mean = np.zeros(embedding_size)
        statistics_uncovered = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    statistics = [
        float(np.mean(context_cosines)) if context_cosines else np.nan,
        float(np.min(context_cosines)) if context_cosines else np.nan,
        float(np.mean(variances)) if variances else np.nan,
        *statistics_uncovered,
    ]
    return np.concatenate([statistics, uncovered_mean]).astype(np.float32)
