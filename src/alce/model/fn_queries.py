"""Block 3 of the Student: false-negative queries (PROJECT_PLAN §10, P4-T2).

24 learned queries look for objects the pre-labels missed. Each layer has the DETR decoder
layout: the queries read each other (so two queries do not claim the same object), then
read the patch memory with the bias -gamma * coverage, then one feed-forward. The bias
steers the queries away from image regions already covered by a pre-label box. gamma is
learned per head (softplus keeps it >= 0), so some heads may still look at covered regions.

Per query: objectness logit, class logits over 10 BDD classes + no-object, and a box
(cx, cy, w, h) in normalised original-image coordinates. n_fn_hat = sum of objectness
probabilities. Hungarian matching to the true FN boxes is P4-T3 (hungarian_set.py).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional

from alce.model.attention import CrossAttentionLayer, SelfAttentionLayer


def inverse_softplus(value: float) -> float:
    return float(torch.log(torch.expm1(torch.tensor(value))))


class FalseNegativeQueryLayer(nn.Module):
    def __init__(
        self, dimension: int, head_count: int, hidden_dimension: int, dropout: float
    ) -> None:
        super().__init__()
        # DETR decoder layout: self-attention -> cross-attention -> one feed-forward
        self.self_attention = SelfAttentionLayer(dimension, head_count, None, dropout)
        self.cross_attention = CrossAttentionLayer(dimension, head_count, hidden_dimension, dropout)

    def forward(
        self, queries: torch.Tensor, memory: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        return self.cross_attention(self.self_attention(queries), memory, bias)


class FalseNegativeQueryBlock(nn.Module):
    def __init__(
        self,
        dimension: int,
        head_count: int,
        hidden_dimension: int,
        layer_count: int,
        query_count: int,
        class_count: int,
        initial_coverage_weight: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.randn(query_count, dimension) * 0.02)
        self.layers = nn.ModuleList(
            FalseNegativeQueryLayer(dimension, head_count, hidden_dimension, dropout)
            for _ in range(layer_count)
        )
        self.coverage_weight = nn.Parameter(
            torch.full((head_count,), inverse_softplus(initial_coverage_weight))
        )
        self.output_norm = nn.LayerNorm(dimension)
        self.objectness_head = nn.Linear(dimension, 1)
        self.class_head = nn.Linear(dimension, class_count)
        self.box_head = nn.Sequential(
            nn.Linear(dimension, dimension), nn.GELU(), nn.Linear(dimension, 4)
        )

    def forward(
        self, patch_memory: torch.Tensor, coverage: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """patch_memory (B, L, d), coverage (B, L) in [0, 1] -> query tokens and outputs."""
        gamma = functional.softplus(self.coverage_weight)
        bias = -gamma[None, :, None, None] * coverage[:, None, None, :]  # (B, heads, 1, L)
        queries = self.queries.unsqueeze(0).expand(patch_memory.shape[0], -1, -1)
        for layer in self.layers:
            queries = layer(queries, patch_memory, bias)
        queries = self.output_norm(queries)
        objectness_logit = self.objectness_head(queries).squeeze(-1)
        outputs = {
            "false_negative_objectness_logit": objectness_logit,
            "false_negative_class_logits": self.class_head(queries),
            "false_negative_boxes": self.box_head(queries).sigmoid(),
            "false_negative_count": objectness_logit.sigmoid().sum(dim=-1),
        }
        return queries, outputs
