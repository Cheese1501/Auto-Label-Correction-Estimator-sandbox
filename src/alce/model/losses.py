"""Student losses (PROJECT_PLAN §10, P4-T3).

L = λ_T (Huber_δ(log1p T) + pinball_0.9(log1p T)) + λ_R RankNet(m) + λ_Q BCE(q_proxy)
  + λ_C Poisson(n_fp, n_fn, n_loc, n_cls) + λ_B (BCE p_TP + SmoothL1 IoU + BCE p_swapped)
  + λ_F (Focal objectness + CE class + L1 + GIoU, after Hungarian matching)
  + λ_A attributes + λ_KD w_i KL(VLM teacher || Student)

Every target group is optional (`None` = that term is skipped): stage 1 has proxies and FN
boxes for every image but VLM labels only where the teacher answered; stage 2 has measured
times. Each target also carries a per-image mask, so missing values inside a batch are
ignored instead of being treated as zeros. Times are log1p(seconds), matching the heads.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import torch
from torch.nn import functional

from alce.model.hungarian_set import (
    MatchingCostWeights,
    generalized_box_iou,
    match_queries_to_targets,
)
from alce.model.token_geometry import center_size_to_corners

# ---- single terms --------------------------------------------------------------------------


def masked_mean(values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean over the True entries; 0 (still attached to the graph) when there are none.

    Masked entries are selected away, not multiplied by 0, so a NaN used for "missing"
    in a masked slot cannot leak into the loss (NaN * 0 = NaN).
    """
    if mask is None:
        return values.mean() if values.numel() else values.sum()
    mask = mask.bool()
    selected = torch.where(mask, values, torch.zeros_like(values))
    return selected.sum() / mask.sum().clamp(min=1).to(values.dtype)


def pinball_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    quantile: float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantile loss: under-prediction costs `quantile`, over-prediction 1 - quantile."""
    difference = target - prediction
    loss = torch.maximum(quantile * difference, (quantile - 1.0) * difference)
    return masked_mean(loss, mask)


def huber_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    delta: float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    loss = functional.huber_loss(prediction, target, reduction="none", delta=delta)
    return masked_mean(loss, mask)


def ranknet_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    groups: torch.Tensor | None = None,
    margin: float = 0.05,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pairwise logistic ranking loss over pairs whose targets differ by more than `margin`.

    Only pairs inside the same group count (stage 2: same annotator, so annotator speed does
    not enter the ranking); `groups=None` puts every image in one group. For a pair with
    target_i > target_j + margin the loss is log(1 + exp(-(score_i - score_j))).
    """
    valid = torch.ones_like(targets, dtype=torch.bool) if mask is None else mask.bool()
    if groups is not None:
        valid = valid & (groups >= 0)
    higher = targets[:, None] - targets[None, :] > margin  # i clearly above j
    pairs = higher & valid[:, None] & valid[None, :]
    if groups is not None:
        pairs = pairs & (groups[:, None] == groups[None, :])
    if not pairs.any():
        return scores.sum() * 0.0
    score_difference = scores[:, None] - scores[None, :]
    return functional.softplus(-score_difference)[pairs].mean()


def poisson_loss(
    log_rates: torch.Tensor, counts: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Poisson negative log-likelihood (without the constant log k!) of counts (B, K)."""
    loss = functional.poisson_nll_loss(log_rates, counts, log_input=True, reduction="none")
    loss = loss.mean(dim=-1)
    return masked_mean(loss, mask)


def sigmoid_focal_loss(
    logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0
) -> torch.Tensor:
    """Element-wise focal loss (RetinaNet): down-weights easy, mostly empty queries."""
    probability = logits.sigmoid()
    cross_entropy = functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probability_of_truth = probability * targets + (1 - probability) * (1 - targets)
    alpha_weight = alpha * targets + (1 - alpha) * (1 - targets)
    return alpha_weight * cross_entropy * (1 - probability_of_truth) ** gamma


def soft_cross_entropy(
    logits: torch.Tensor, target_distribution: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Cross-entropy with a target distribution (one-hot or averaged teacher samples)."""
    loss = -(target_distribution * functional.log_softmax(logits, dim=-1)).sum(dim=-1)
    return masked_mean(loss, mask)


def categorical_kl_divergence(
    logits: torch.Tensor, teacher_distribution: torch.Tensor
) -> torch.Tensor:
    """KL(teacher || student) over the last dimension, element-wise over the rest."""
    log_student = functional.log_softmax(logits, dim=-1)
    teacher_entropy_term = torch.xlogy(teacher_distribution, teacher_distribution)
    return (teacher_entropy_term - teacher_distribution * log_student).sum(dim=-1)


def poisson_kl_divergence(
    student_log_rates: torch.Tensor, teacher_rates: torch.Tensor
) -> torch.Tensor:
    """KL(Poisson(teacher) || Poisson(student)) element-wise; 0 when the rates agree."""
    student_rates = student_log_rates.exp()
    return (
        torch.xlogy(teacher_rates, teacher_rates)
        - teacher_rates * student_log_rates
        - teacher_rates
        + student_rates
    )


# ---- targets -------------------------------------------------------------------------------


@dataclass
class StudentTargets:
    """One batch of targets; each group optional, masks are (B,) unless stated.

    time_log1p / time_mask: log1p(seconds) of the correction time (t_proxy in stage 1,
        t_norm in stage 2); time_group: annotator id per image for RankNet (-1 = none).
    box_*: (B, N) aligned with the model's box slots. box_mask = real box with a defined
        label (not padding, not `ignore`); box_matched_mask = box paired with a GT (tp, loc,
        cls) so IoU and class-swap are defined.
    false_negative_*: (B, M, 4) boxes, (B, M) class index 0-9, (B, M) valid slots.
    attributes: name -> (B, K) distribution (VLM context: occlusion_level, ...).
    box_verdict_distribution (B, N, 5), missed_per_cell (B, 3, 3): VLM teacher answers,
        averaged over samples; distillation_weight (B,) = w_i, 0 where no teacher answer.
    """

    quality: torch.Tensor | None = None
    quality_mask: torch.Tensor | None = None
    time_log1p: torch.Tensor | None = None
    time_mask: torch.Tensor | None = None
    time_group: torch.Tensor | None = None
    time_manual_log1p: torch.Tensor | None = None
    time_manual_mask: torch.Tensor | None = None
    error_counts: torch.Tensor | None = None
    error_count_mask: torch.Tensor | None = None
    box_true_positive: torch.Tensor | None = None
    box_iou: torch.Tensor | None = None
    box_class_swapped: torch.Tensor | None = None
    box_mask: torch.Tensor | None = None
    box_matched_mask: torch.Tensor | None = None
    false_negative_boxes: torch.Tensor | None = None
    false_negative_classes: torch.Tensor | None = None
    false_negative_slot_mask: torch.Tensor | None = None
    false_negative_mask: torch.Tensor | None = None
    attributes: dict[str, torch.Tensor] | None = None
    attribute_mask: torch.Tensor | None = None
    box_verdict_distribution: torch.Tensor | None = None
    missed_per_cell: torch.Tensor | None = None
    distillation_weight: torch.Tensor | None = None

    def without_nan(self) -> StudentTargets:
        """NaN (missing) -> 0 in every float target; the masks decide what counts.

        Needed for the backward pass too: a loss computed on a NaN target has a NaN
        gradient, and masking multiplies it by 0, which is still NaN.
        """

        def clean(value):
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                return torch.nan_to_num(value, nan=0.0)
            if isinstance(value, dict):
                return {key: clean(item) for key, item in value.items()}
            return value

        return StudentTargets(
            **{item.name: clean(getattr(self, item.name)) for item in fields(self)}
        )


# ---- weights + total -----------------------------------------------------------------------

AUXILIARY_TERMS = ("quality", "error_counts", "per_box", "false_negative_queries", "attributes")


@dataclass(frozen=True)
class LossWeights:
    """λ of §10, keys as in configs/train_stage*.yaml `loss_weights`."""

    time: float = 1.0
    ranking: float = 0.5
    quality: float = 0.5
    error_counts: float = 0.5
    per_box: float = 0.5
    false_negative_queries: float = 1.0
    attributes: float = 0.2
    distillation: float = 0.2

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> LossWeights:
        """`auxiliary` (stage 2) sets every auxiliary λ that is not given explicitly."""
        values = dict(values)
        auxiliary = values.pop("auxiliary", None)
        if auxiliary is not None:
            for name in AUXILIARY_TERMS:
                values.setdefault(name, auxiliary)
        known = {field.name for field in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise KeyError(f"unknown loss weights {sorted(unknown)}; expected {sorted(known)}")
        return cls(**{name: float(value) for name, value in values.items()})


@dataclass(frozen=True)
class LossSettings:
    huber_delta: float = 0.3
    pinball_quantile: float = 0.9
    ranknet_margin: float = 0.05
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    no_object_weight: float = 0.1  # class CE weight of unmatched queries (DETR eos_coef)
    l1_weight: float = 5.0
    giou_weight: float = 2.0
    matching_class_weight: float = 1.0

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> LossSettings:
        known = {field.name for field in fields(cls)}
        return cls(**{name: value for name, value in values.items() if name in known})

    @property
    def matching_weights(self) -> MatchingCostWeights:
        return MatchingCostWeights(self.matching_class_weight, self.l1_weight, self.giou_weight)


@dataclass
class LossResult:
    total: torch.Tensor
    terms: dict[str, float]  # unweighted value of each computed term, for logging


class StudentLoss:
    def __init__(
        self, weights: LossWeights | None = None, settings: LossSettings | None = None
    ) -> None:
        self.weights = weights or LossWeights()
        self.settings = settings or LossSettings()

    @classmethod
    def from_configuration(cls, name: str = "train_stage1") -> StudentLoss:
        from alce.configuration import load_configuration

        configuration = load_configuration(name)
        return cls(
            LossWeights.from_mapping(configuration.get("loss_weights", {})),
            LossSettings.from_mapping(configuration.get("loss", {})),
        )

    # each term returns an unweighted scalar, or None when its targets are absent

    def time_term(self, outputs: dict, targets: StudentTargets) -> torch.Tensor | None:
        parts = []
        if targets.time_log1p is not None:
            parts.append(
                huber_loss(
                    outputs["time_p50_log1p"],
                    targets.time_log1p,
                    self.settings.huber_delta,
                    targets.time_mask,
                )
                + pinball_loss(
                    outputs["time_p90_log1p"],
                    targets.time_log1p,
                    self.settings.pinball_quantile,
                    targets.time_mask,
                )
            )
        if targets.time_manual_log1p is not None:
            parts.append(
                huber_loss(
                    outputs["time_manual_log1p"],
                    targets.time_manual_log1p,
                    self.settings.huber_delta,
                    targets.time_manual_mask,
                )
            )
        return sum(parts) if parts else None

    def ranking_term(self, outputs: dict, targets: StudentTargets) -> torch.Tensor | None:
        if targets.time_log1p is None:
            return None
        return ranknet_loss(
            outputs["time_p50_log1p"],
            targets.time_log1p,
            targets.time_group,
            self.settings.ranknet_margin,
            targets.time_mask,
        )

    def quality_term(self, outputs: dict, targets: StudentTargets) -> torch.Tensor | None:
        if targets.quality is None:
            return None
        loss = functional.binary_cross_entropy_with_logits(
            outputs["quality_logit"], targets.quality, reduction="none"
        )
        return masked_mean(loss, targets.quality_mask)

    def error_count_term(self, outputs: dict, targets: StudentTargets) -> torch.Tensor | None:
        if targets.error_counts is None:
            return None
        return poisson_loss(
            outputs["error_count_log_rates"], targets.error_counts, targets.error_count_mask
        )

    def per_box_term(self, outputs: dict, targets: StudentTargets) -> torch.Tensor | None:
        if targets.box_true_positive is None:
            return None
        true_positive = functional.binary_cross_entropy_with_logits(
            outputs["box_true_positive_logit"], targets.box_true_positive, reduction="none"
        )
        loss = masked_mean(true_positive, targets.box_mask)
        matched = targets.box_matched_mask
        if targets.box_iou is not None:
            iou = functional.smooth_l1_loss(
                outputs["box_iou_logit"].sigmoid(), targets.box_iou, reduction="none", beta=0.1
            )
            loss = loss + masked_mean(iou, matched)
        if targets.box_class_swapped is not None:
            swapped = functional.binary_cross_entropy_with_logits(
                outputs["box_class_swapped_logit"], targets.box_class_swapped, reduction="none"
            )
            loss = loss + masked_mean(swapped, matched)
        return loss

    def false_negative_term(self, outputs: dict, targets: StudentTargets) -> torch.Tensor | None:
        if targets.false_negative_boxes is None:
            return None
        objectness = outputs["false_negative_objectness_logit"]
        class_logits = outputs["false_negative_class_logits"]
        boxes = outputs["false_negative_boxes"]
        batch, query_count = objectness.shape
        no_object_class = class_logits.shape[-1] - 1
        image_mask = (
            torch.ones(batch, dtype=torch.bool, device=objectness.device)
            if targets.false_negative_mask is None
            else targets.false_negative_mask.bool()
        )
        objectness_target = torch.zeros_like(objectness)
        class_target = torch.full(
            (batch, query_count), no_object_class, dtype=torch.long, device=objectness.device
        )
        matched_predictions, matched_targets = [], []
        for image in range(batch):
            if not image_mask[image]:
                continue
            slots = targets.false_negative_slot_mask[image].bool()
            target_boxes = targets.false_negative_boxes[image][slots]
            target_classes = targets.false_negative_classes[image][slots].long()
            query_index, target_index = match_queries_to_targets(
                objectness[image],
                class_logits[image],
                boxes[image],
                target_boxes,
                target_classes,
                self.settings.matching_weights,
            )
            objectness_target[image, query_index] = 1.0
            class_target[image, query_index] = target_classes[target_index]
            matched_predictions.append(boxes[image, query_index])
            matched_targets.append(target_boxes[target_index])
        if not image_mask.any():
            return None
        matched_count = max(1, sum(len(predictions) for predictions in matched_predictions))
        focal = sigmoid_focal_loss(
            objectness, objectness_target, self.settings.focal_alpha, self.settings.focal_gamma
        )
        focal = (focal.sum(dim=-1) * image_mask).sum() / matched_count
        class_weight = torch.ones(class_logits.shape[-1], device=class_logits.device)
        class_weight[no_object_class] = self.settings.no_object_weight
        cross_entropy = functional.cross_entropy(
            class_logits[image_mask].flatten(0, 1),
            class_target[image_mask].flatten(),
            weight=class_weight,
        )
        predicted = torch.cat(matched_predictions) if matched_predictions else boxes[:0, 0]
        truth = torch.cat(matched_targets) if matched_targets else boxes[:0, 0]
        if predicted.shape[0]:
            l1 = (predicted - truth).abs().sum() / matched_count
            giou = generalized_box_iou(
                center_size_to_corners(predicted), center_size_to_corners(truth)
            ).diagonal()
            giou_loss = (1.0 - giou).sum() / matched_count
        else:
            l1 = giou_loss = boxes.sum() * 0.0
        return (
            focal
            + cross_entropy
            + self.settings.l1_weight * l1
            + self.settings.giou_weight * giou_loss
        )

    def attribute_term(self, outputs: dict, targets: StudentTargets) -> torch.Tensor | None:
        if not targets.attributes:
            return None
        return sum(
            soft_cross_entropy(outputs[f"{name}_logits"], distribution, targets.attribute_mask)
            for name, distribution in targets.attributes.items()
        )

    def distillation_term(self, outputs: dict, targets: StudentTargets) -> torch.Tensor | None:
        if targets.distillation_weight is None:
            return None
        weight = targets.distillation_weight
        parts = []
        if targets.box_verdict_distribution is not None:
            box_kl = categorical_kl_divergence(
                outputs["box_verdict_logits"], targets.box_verdict_distribution
            )
            box_mask = (
                torch.ones_like(box_kl, dtype=torch.bool)
                if targets.box_mask is None
                else targets.box_mask.bool()
            )
            box_mask = box_mask & (targets.box_verdict_distribution.sum(dim=-1) > 0)
            box_kl = torch.where(box_mask, box_kl, torch.zeros_like(box_kl))
            per_image = box_kl.sum(dim=-1) / box_mask.sum(dim=-1).clamp(min=1)
            parts.append(per_image)
        if targets.missed_per_cell is not None:
            cell_kl = poisson_kl_divergence(
                outputs["missed_per_cell_log_rates"], targets.missed_per_cell
            )
            parts.append(cell_kl.flatten(1).mean(dim=-1))
        if not parts:
            return None
        per_image = sum(parts)
        has_teacher = weight > 0
        weighted = torch.where(has_teacher, per_image * weight, torch.zeros_like(per_image))
        return weighted.sum() / has_teacher.sum().clamp(min=1)

    def __call__(self, outputs: dict[str, torch.Tensor], targets: StudentTargets) -> LossResult:
        targets = targets.without_nan()
        term_functions = {
            "time": self.time_term,
            "ranking": self.ranking_term,
            "quality": self.quality_term,
            "error_counts": self.error_count_term,
            "per_box": self.per_box_term,
            "false_negative_queries": self.false_negative_term,
            "attributes": self.attribute_term,
            "distillation": self.distillation_term,
        }
        total = None
        terms: dict[str, float] = {}
        for name, compute in term_functions.items():
            weight = getattr(self.weights, name)
            if weight == 0:
                continue
            value = compute(outputs, targets)
            if value is None:
                continue
            terms[name] = float(value.detach())
            total = weight * value if total is None else total + weight * value
        if total is None:
            raise ValueError("no loss term has targets in this batch")
        return LossResult(total=total, terms=terms)
