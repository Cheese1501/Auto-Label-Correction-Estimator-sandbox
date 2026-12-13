"""Per-image feature aggregation and configuration settings for the openjev judge.

Scores per-box class claims on enlarged box crops and missing-object claims on a whole-image
overlay, producing flat `openjev__*` features suitable for the LightGBM fusion model. Only the
image and the YOLO pre-label are ever passed to the scorer (never GT, targets, or oracle routes).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from alce.data.schema import BDD_CLASSES
from alce.judges.openjev_claims import box_claims, box_crop, group_feature_key, missing_claims
from alce.judges.openjev_scorer import (
    CONTRADICTION_INDEX,
    ENTAILMENT_INDEX,
    NEUTRAL_INDEX,
    OpenJevScorer,
    validate_probabilities,
)
from alce.judges.overlay import render_overlay

FEATURE_PREFIX = "openjev__"


@dataclass(frozen=True)
class OpenJevSettings:
    repository: str
    subfolder: str
    image_processor: str
    premise_template: str
    maximum_length: int
    batch_size: int
    crop_context_factor: float
    crop_long_side: int
    minimum_box_side: float
    overlay_maximum_side: int
    class_groups: dict[str, tuple[str, ...]]
    pilot_image_count: int

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> OpenJevSettings:
        """Build validated OpenJevSettings from a YAML configuration mapping."""
        required_keys = set(cls.__dataclass_fields__)
        missing_keys = sorted(required_keys - set(mapping))
        if missing_keys:
            raise KeyError(f"missing openjev configuration keys: {missing_keys}")

        raw_groups = mapping["class_groups"]
        if not isinstance(raw_groups, Mapping):
            raise ValueError("class_groups must be a mapping of group name to class list")
        class_groups: dict[str, tuple[str, ...]] = {}
        seen_feature_keys: set[str] = set()
        for group_name, members in raw_groups.items():
            if not isinstance(group_name, str) or not group_name.strip():
                raise ValueError(f"invalid class group name: {group_name!r}")
            if isinstance(members, str) or not isinstance(members, Sequence) or not members:
                raise ValueError(f"class group {group_name!r} must be a non-empty list of classes")
            member_tuple = tuple(str(member) for member in members)
            unknown_classes = [name for name in member_tuple if name not in BDD_CLASSES]
            if unknown_classes:
                raise ValueError(
                    f"class group {group_name!r} contains unknown BDD classes: {unknown_classes}"
                )
            feature_key = group_feature_key(group_name)
            if feature_key in seen_feature_keys:
                raise ValueError(f"duplicate normalized class group key: {feature_key!r}")
            seen_feature_keys.add(feature_key)
            class_groups[group_name] = member_tuple

        premise_template = str(mapping["premise_template"])
        if "{image}" not in premise_template:
            raise ValueError("premise_template must contain the '{image}' placeholder")

        settings = cls(
            repository=str(mapping["repository"]),
            subfolder=str(mapping["subfolder"]),
            image_processor=str(mapping["image_processor"]),
            premise_template=premise_template,
            maximum_length=int(mapping["maximum_length"]),
            batch_size=int(mapping["batch_size"]),
            crop_context_factor=float(mapping["crop_context_factor"]),
            crop_long_side=int(mapping["crop_long_side"]),
            minimum_box_side=float(mapping["minimum_box_side"]),
            overlay_maximum_side=int(mapping["overlay_maximum_side"]),
            class_groups=class_groups,
            pilot_image_count=int(mapping["pilot_image_count"]),
        )
        if settings.maximum_length <= 0:
            raise ValueError("maximum_length must be positive")
        if settings.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if settings.crop_context_factor <= 0:
            raise ValueError("crop_context_factor must be positive")
        if settings.crop_long_side <= 0:
            raise ValueError("crop_long_side must be positive")
        if settings.minimum_box_side < 0:
            raise ValueError("minimum_box_side must be non-negative")
        if settings.overlay_maximum_side <= 0:
            raise ValueError("overlay_maximum_side must be positive")
        if settings.pilot_image_count <= 0:
            raise ValueError("pilot_image_count must be positive")
        return settings

    @classmethod
    def from_configuration(cls) -> OpenJevSettings:
        """Load OpenJevSettings from configs/openjev.yaml."""
        from alce.configuration import load_configuration

        return cls.from_mapping(load_configuration("openjev"))


def judge_image(
    image: Image.Image,
    boxes_xyxy: Sequence[Sequence[float]],
    class_ids: Sequence[int],
    scorer: OpenJevScorer,
    settings: OpenJevSettings,
    score_boxes: bool = True,
) -> dict[str, float | int]:
    """Score per-box crops and the whole-image overlay, returning flat openjev__ features.

    With `score_boxes=False` only the whole-image "every <group> is boxed" claims are scored
    (three pairs per image instead of one per box); the box features are left out.
    """
    box_claim_list = (
        box_claims(boxes_xyxy, class_ids, settings.minimum_box_side) if score_boxes else []
    )
    scored_count = len(box_claim_list)
    skipped_count = len(boxes_xyxy) - scored_count

    crops = []
    for claim in box_claim_list:
        if claim.box_index is None:
            raise ValueError(f"box claim {claim.claim_id!r} is missing box_index")
        crops.append(
            box_crop(
                image,
                boxes_xyxy[claim.box_index - 1],
                settings.crop_context_factor,
                settings.crop_long_side,
            )
        )
    hypotheses = [claim.hypothesis for claim in box_claim_list]
    score_pairs = getattr(scorer, "score_pairs", None)
    if score_pairs is not None:  # batched backend: one pass for many crops
        box_rows = list(validate_probabilities(score_pairs(crops, hypotheses), len(crops)))
    else:
        box_rows = [
            validate_probabilities(scorer.score(crop, [hypothesis]), 1)[0]
            for crop, hypothesis in zip(crops, hypotheses, strict=True)
        ]

    if box_rows:
        box_probabilities = np.vstack(box_rows)
        contradictions = box_probabilities[:, CONTRADICTION_INDEX]
        entailments = box_probabilities[:, ENTAILMENT_INDEX]
        neutrals = box_probabilities[:, NEUTRAL_INDEX]
        is_contradicted = (contradictions > entailments) & (contradictions > neutrals)
        box_contradiction_mean = float(contradictions.mean())
        box_contradiction_max = float(contradictions.max())
        box_entailment_mean = float(entailments.mean())
        box_share_contradicted = float(is_contradicted.mean())
    else:
        box_contradiction_mean = float("nan")
        box_contradiction_max = float("nan")
        box_entailment_mean = float("nan")
        box_share_contradicted = float("nan")

    features: dict[str, float | int] = (
        {}
        if not score_boxes
        else {
            f"{FEATURE_PREFIX}box_count_scored": scored_count,
            f"{FEATURE_PREFIX}box_count_skipped": skipped_count,
            f"{FEATURE_PREFIX}box_contradiction_mean": box_contradiction_mean,
            f"{FEATURE_PREFIX}box_contradiction_max": box_contradiction_max,
            f"{FEATURE_PREFIX}box_entailment_mean": box_entailment_mean,
            f"{FEATURE_PREFIX}box_share_contradicted": box_share_contradicted,
        }
    )

    missing_claim_list = missing_claims(settings.class_groups)
    if missing_claim_list:
        overlay = render_overlay(image, boxes_xyxy, class_ids, settings.overlay_maximum_side)
        hypotheses = [claim.hypothesis for claim in missing_claim_list]
        missing_probabilities = validate_probabilities(
            scorer.score(overlay, hypotheses),
            len(missing_claim_list),
        )
        for claim, row in zip(missing_claim_list, missing_probabilities, strict=True):
            group_key = group_feature_key(claim.class_name)
            features[f"{FEATURE_PREFIX}missing_{group_key}_contradiction"] = float(
                row[CONTRADICTION_INDEX]
            )

    return features
