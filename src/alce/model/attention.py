"""Attention layers of the Student (PROJECT_PLAN §10: d = 256, 8 heads, pre-norm).

Masking uses a large finite negative instead of -inf: a row whose keys are all padding
(an image with no pre-label box) stays finite, and the value fits in fp16 for TensorRT.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional

MASKED_SCORE = -1.0e4  # exp(-1e4) == 0, and representable in fp16 (max 65,504)


class MultiHeadAttention(nn.Module):
    """Scaled dot-product attention with an optional additive bias per head."""

    def __init__(self, dimension: int, head_count: int, dropout: float) -> None:
        super().__init__()
        if dimension % head_count:
            raise ValueError(f"dimension {dimension} not divisible by {head_count} heads")
        self.head_count = head_count
        self.head_dimension = dimension // head_count
        self.query_projection = nn.Linear(dimension, dimension)
        self.key_projection = nn.Linear(dimension, dimension)
        self.value_projection = nn.Linear(dimension, dimension)
        self.output_projection = nn.Linear(dimension, dimension)
        self.dropout = dropout

    def _split_heads(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, length, _ = tokens.shape
        return tokens.view(batch, length, self.head_count, self.head_dimension).transpose(1, 2)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        bias: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """bias broadcastable to (B, heads, Lq, Lk); key_padding_mask (B, Lk), True = padding."""
        query_heads = self._split_heads(self.query_projection(queries))
        key_heads = self._split_heads(self.key_projection(keys))
        value_heads = self._split_heads(self.value_projection(values))
        attention_mask = bias
        if key_padding_mask is not None:
            padding = key_padding_mask[:, None, None, :].to(query_heads.dtype) * MASKED_SCORE
            attention_mask = padding if attention_mask is None else attention_mask + padding
        if attention_mask is not None:
            attention_mask = attention_mask.to(query_heads.dtype)
        attended = functional.scaled_dot_product_attention(
            query_heads,
            key_heads,
            value_heads,
            attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        # flatten, not view/reshape: the ONNX exporter mis-tracks strides after SDPA
        merged = attended.transpose(1, 2).flatten(2)
        return self.output_projection(merged)


class FeedForward(nn.Module):
    def __init__(self, dimension: int, hidden_dimension: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, hidden_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dimension, dimension),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens + self.layers(tokens)


class CrossAttentionLayer(nn.Module):
    """Queries read a memory (block 1 and block 3), then a feed-forward."""

    def __init__(
        self, dimension: int, head_count: int, hidden_dimension: int, dropout: float
    ) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(dimension)
        self.memory_norm = nn.LayerNorm(dimension)
        self.attention = MultiHeadAttention(dimension, head_count, dropout)
        self.attention_dropout = nn.Dropout(dropout)
        self.feed_forward = FeedForward(dimension, hidden_dimension, dropout)

    def forward(
        self,
        queries: torch.Tensor,
        memory: torch.Tensor,
        bias: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normalized_memory = self.memory_norm(memory)
        attended = self.attention(
            self.query_norm(queries), normalized_memory, normalized_memory, bias, key_padding_mask
        )
        return self.feed_forward(queries + self.attention_dropout(attended))


class SelfAttentionLayer(nn.Module):
    """Tokens of one set read each other (block 2): no positional code, padding masked.

    Without feed-forward (`hidden_dimension=None`) it is the first half of a DETR decoder
    layer, whose single feed-forward follows the cross-attention.
    """

    def __init__(
        self, dimension: int, head_count: int, hidden_dimension: int | None, dropout: float
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.attention = MultiHeadAttention(dimension, head_count, dropout)
        self.attention_dropout = nn.Dropout(dropout)
        self.feed_forward = (
            nn.Identity()
            if hidden_dimension is None
            else FeedForward(dimension, hidden_dimension, dropout)
        )

    def forward(
        self, tokens: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        normalized = self.norm(tokens)
        attended = self.attention(
            normalized, normalized, normalized, key_padding_mask=key_padding_mask
        )
        return self.feed_forward(tokens + self.attention_dropout(attended))


class AttentionPooling(nn.Module):
    """Block 4 pooling: a learned score per token, softmax over the set, weighted sum.

    With `empty_token`, a learned token is always present, so a set with no real token
    (no pre-label box) pools to that token instead of to padding.
    """

    def __init__(self, dimension: int, empty_token: bool = False) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.score = nn.Linear(dimension, 1)
        self.empty_token = nn.Parameter(torch.zeros(1, 1, dimension)) if empty_token else None

    def forward(
        self, tokens: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.empty_token is not None:
            tokens = torch.cat([self.empty_token.expand(tokens.shape[0], -1, -1), tokens], dim=1)
            if key_padding_mask is not None:
                always_present = key_padding_mask.new_zeros(key_padding_mask.shape[0], 1)
                key_padding_mask = torch.cat([always_present, key_padding_mask], dim=1)
        normalized = self.norm(tokens)
        scores = self.score(normalized).squeeze(-1)
        if key_padding_mask is not None:
            scores = scores + key_padding_mask.to(scores.dtype) * MASKED_SCORE
        weights = scores.softmax(dim=-1)
        return (weights.unsqueeze(-1) * normalized).sum(dim=1)
