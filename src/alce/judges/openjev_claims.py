"""Claims and crop geometry for the openjev image+text NLI judge.

Per-box class claims are scored on enlarged crops around each box because small driving objects
become unreadable at low whole-image resolution. Missing-object claims are scored on the
whole-image overlay with numbered pre-label boxes drawn.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from PIL import Image, ImageOps

from alce.data.schema import BDD_CLASSES, bdd_class_name

BOX_CLASS_KIND = "box_class"
IMAGE_MISSING_KIND = "image_missing"


@dataclass(frozen=True)
class Claim:
    claim_id: str
    kind: str
    box_index: int | None
    class_name: str
    hypothesis: str


def group_feature_key(group_name: str) -> str:
    """Normalize a class-group name into a snake_case feature key segment."""
    normalized = "_".join(group_name.strip().lower().replace("-", " ").split())
    if not normalized:
        raise ValueError(f"class group name must not be empty: {group_name!r}")
    return normalized


def _normalized_box(box_xyxy: Sequence[float]) -> tuple[float, float, float, float]:
    if len(box_xyxy) != 4:
        raise ValueError(f"box_xyxy must contain 4 coordinates, got {len(box_xyxy)}")
    raw_left, raw_top, raw_right, raw_bottom = (float(value) for value in box_xyxy)
    left, right = sorted((raw_left, raw_right))
    top, bottom = sorted((raw_top, raw_bottom))
    return left, top, right, bottom


def _clipped_interval(start: float, end: float, limit: int) -> tuple[int, int]:
    if limit < 1:
        raise ValueError(f"image dimension must be at least 1 pixel, got {limit}")
    lower = max(0, min(math.floor(start), limit - 1))
    upper = min(limit, max(math.ceil(end), lower + 1))
    return lower, upper


def box_crop(
    image: Image.Image,
    box_xyxy: Sequence[float],
    context_factor: float,
    long_side: int,
) -> Image.Image:
    """Crop an enlarged region around a box, clipped to the image and resized to long_side."""
    if context_factor <= 0:
        raise ValueError(f"context_factor must be positive, got {context_factor}")
    if long_side <= 0:
        raise ValueError(f"long_side must be positive, got {long_side}")

    source = ImageOps.exif_transpose(image).convert("RGB")
    left, top, right, bottom = _normalized_box(box_xyxy)
    center_x = 0.5 * (left + right)
    center_y = 0.5 * (top + bottom)
    half_width = 0.5 * (right - left) * context_factor
    half_height = 0.5 * (bottom - top) * context_factor

    crop_left, crop_right = _clipped_interval(
        center_x - half_width, center_x + half_width, source.width
    )
    crop_top, crop_bottom = _clipped_interval(
        center_y - half_height, center_y + half_height, source.height
    )
    crop = source.crop((crop_left, crop_top, crop_right, crop_bottom))

    crop_width, crop_height = crop.size
    if crop_width >= crop_height:
        target_width = int(long_side)
        target_height = max(1, round(crop_height * long_side / crop_width))
    else:
        target_height = int(long_side)
        target_width = max(1, round(crop_width * long_side / crop_height))

    if (target_width, target_height) == crop.size:
        return crop
    return crop.resize((target_width, target_height), Image.Resampling.BILINEAR)


def box_claims(
    boxes_xyxy: Sequence[Sequence[float]],
    class_ids: Sequence[int],
    minimum_box_side: float,
) -> list[Claim]:
    """Build one box_class claim per box whose shorter side is at least minimum_box_side."""
    if minimum_box_side < 0:
        raise ValueError(f"minimum_box_side must be non-negative, got {minimum_box_side}")

    claims: list[Claim] = []
    for box_index, (box, class_id) in enumerate(zip(boxes_xyxy, class_ids, strict=True), start=1):
        left, top, right, bottom = _normalized_box(box)
        shorter_side = min(right - left, bottom - top)
        if shorter_side < minimum_box_side:
            continue
        class_name = bdd_class_name(class_id)
        claims.append(
            Claim(
                claim_id=f"box_{box_index}",
                kind=BOX_CLASS_KIND,
                box_index=box_index,
                class_name=class_name,
                hypothesis=f"The object in the center of this image is a {class_name}.",
            )
        )
    return claims


def missing_claims(class_groups: Mapping[str, Sequence[str]]) -> list[Claim]:
    """Build one image_missing claim per class group for whole-image overlay scoring."""
    claims: list[Claim] = []
    for group_name, member_classes in class_groups.items():
        if isinstance(member_classes, str) or not member_classes:
            raise ValueError(f"class group {group_name!r} must contain at least one BDD class")
        unknown_classes = [name for name in member_classes if name not in BDD_CLASSES]
        if unknown_classes:
            raise ValueError(
                f"class group {group_name!r} contains unknown BDD classes: {unknown_classes}"
            )
        claims.append(
            Claim(
                claim_id=f"missing_{group_feature_key(group_name)}",
                kind=IMAGE_MISSING_KIND,
                box_index=None,
                class_name=group_name,
                hypothesis=f"Every {group_name} in this image is enclosed by a drawn box.",
            )
        )
    return claims
