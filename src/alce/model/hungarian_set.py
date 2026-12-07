"""Hungarian matching of false-negative queries to the true FN boxes (PROJECT_PLAN §10, P4-T3).

Block 3 predicts a set: 24 queries, each (objectness, class over 10 BDD classes + no-object,
box cx, cy, w, h). The true missed objects of an image (targets.parquet `fn_boxes`) are an
unordered set too, so the loss first pairs queries with targets one-to-one at minimum cost
(DETR): cost = class_weight * (-p_obj * p(class)) + l1_weight * L1 + giou_weight * (-GIoU).
Queries left unpaired should say "no object". An image with more missed objects than
queries pairs only `query_count` of them; the rest are not penalised.

Boxes are normalised to the original image (0-1), centre format, like `fn_boxes`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from alce.model.token_geometry import center_size_to_corners


@dataclass(frozen=True)
class MatchingCostWeights:
    class_weight: float = 1.0
    l1_weight: float = 5.0
    giou_weight: float = 2.0


def generalized_box_iou(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Pairwise GIoU of corner boxes: (P, 4) x (Q, 4) -> (P, Q), in [-1, 1]."""
    first_area = (first[:, 2] - first[:, 0]).clamp(min=0) * (first[:, 3] - first[:, 1]).clamp(min=0)
    second_area = (second[:, 2] - second[:, 0]).clamp(min=0) * (second[:, 3] - second[:, 1]).clamp(
        min=0
    )
    top_left = torch.maximum(first[:, None, :2], second[None, :, :2])
    bottom_right = torch.minimum(first[:, None, 2:], second[None, :, 2:])
    intersection = (bottom_right - top_left).clamp(min=0).prod(dim=-1)
    union = first_area[:, None] + second_area[None, :] - intersection
    iou = intersection / union.clamp(min=1e-9)
    enclosing_top_left = torch.minimum(first[:, None, :2], second[None, :, :2])
    enclosing_bottom_right = torch.maximum(first[:, None, 2:], second[None, :, 2:])
    enclosing = (enclosing_bottom_right - enclosing_top_left).clamp(min=0).prod(dim=-1)
    return iou - (enclosing - union) / enclosing.clamp(min=1e-9)


@torch.no_grad()
def match_queries_to_targets(
    objectness_logit: torch.Tensor,
    class_logits: torch.Tensor,
    boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    target_classes: torch.Tensor,
    weights: MatchingCostWeights = MatchingCostWeights(),
) -> tuple[torch.Tensor, torch.Tensor]:
    """One image: queries (Q,), (Q, C), (Q, 4) vs targets (K, 4), (K,) -> paired indices.

    Returns (query_indices, target_indices), each of length min(Q, K), on the query device.
    """
    device = boxes.device
    if target_boxes.shape[0] == 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty, empty
    class_probability = class_logits.float().softmax(dim=-1)[:, target_classes]  # (Q, K)
    object_probability = objectness_logit.float().sigmoid()[:, None]
    class_cost = -(object_probability * class_probability)
    l1_cost = torch.cdist(boxes.float(), target_boxes.float(), p=1)
    giou_cost = -generalized_box_iou(
        center_size_to_corners(boxes.float()), center_size_to_corners(target_boxes.float())
    )
    cost = (
        weights.class_weight * class_cost
        + weights.l1_weight * l1_cost
        + weights.giou_weight * giou_cost
    )
    query_indices, target_indices = linear_sum_assignment(cost.cpu().numpy())
    return (
        torch.as_tensor(np.asarray(query_indices), dtype=torch.long, device=device),
        torch.as_tensor(np.asarray(target_indices), dtype=torch.long, device=device),
    )
