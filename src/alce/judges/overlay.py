"""Draw the pre-label on the image for Jev: numbered boxes with class names (PROJECT_PLAN §6.6).

Pixels are rotated upright by the caller's decoder (Jev ignores EXIF) and the image is scaled
so both sides lie within the API limits (280..1568 px).
"""

from __future__ import annotations

import base64
import io
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from alce.data.schema import BDD_CLASSES

CLASS_COLORS = (
    (230, 25, 75),
    (245, 130, 48),
    (60, 180, 75),
    (0, 130, 200),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (255, 225, 25),
    (250, 190, 212),
)
MINIMUM_SIDE = 280


def render_overlay(
    image: Image.Image,
    boxes_xyxy: Sequence[Sequence[float]],
    class_ids: Sequence[int],
    maximum_side: int,
) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    scale = min(1.0, maximum_side / max(image.size))
    if min(image.size) * scale < MINIMUM_SIDE:
        scale = MINIMUM_SIDE / min(image.size)
    if scale != 1.0:
        size = (round(image.width * scale), round(image.height * scale))
        image = image.resize(size, Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(image)
    for index, (box, class_id) in enumerate(zip(boxes_xyxy, class_ids, strict=True), start=1):
        left, top, right, bottom = (float(value) * scale for value in box)
        # an inverted box is drawn as its normalized rectangle; numbering stays as in `boxes`
        x1, x2 = sorted((left, right))
        y1, y2 = sorted((top, bottom))
        color = CLASS_COLORS[int(class_id) % len(CLASS_COLORS)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        label = f"{index} {BDD_CLASSES[int(class_id)]}"
        text_box = draw.textbbox((x1, max(y1 - 12, 0)), label)
        draw.rectangle(text_box, fill=color)
        draw.text((x1, max(y1 - 12, 0)), label, fill=(0, 0, 0))
    return image


def encode_jpeg_base64(image: Image.Image, quality: int) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def overlay_scale_check(image: Image.Image, maximum_side: int) -> bool:
    width, height = image.size
    return (
        min(width, height) >= MINIMUM_SIDE
        and max(width, height) <= maximum_side
        and (np.prod(image.size) <= 2_458_624)
    )
