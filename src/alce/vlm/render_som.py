"""Set-of-Mark rendering for the VLM teacher (P2-T2).

Two images per BDD image (see alce.vlm.prompt):
  clean  = photo + 3x3 grid with "row r / column c" tags (for missed_per_cell),
  marked = photo + 3x3 grid + every pre-label box, outlined in its class colour, with its
           mark number on a filled tag.
Marks are numbered 1..K in box_id order (o2o boxes sorted by confidence, yolo_preds.parquet).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from alce.configuration import load_configuration
from alce.vlm.prompt import GRID_COLUMNS, GRID_ROWS, VERDICT_TO_MATCHING_LABEL, Mark

# Fixed colour per BDD class, distinguishable on road scenes (RGB).
CLASS_COLORS = {
    "pedestrian": (230, 25, 75),
    "rider": (245, 130, 48),
    "car": (0, 130, 200),
    "truck": (145, 30, 180),
    "bus": (255, 225, 25),
    "train": (128, 128, 0),
    "motorcycle": (240, 50, 230),
    "bicycle": (60, 180, 75),
    "traffic light": (70, 240, 240),
    "traffic sign": (250, 190, 212),
}
GRID_LINE_COLOR = (255, 255, 255, 150)
GRID_SHADOW_COLOR = (0, 0, 0, 110)
REFERENCE_LONG_SIDE = 1280  # line width / font sizes in configs are given at this size


@dataclass(frozen=True)
class RenderSettings:
    long_side_pixels: int = 1280
    box_line_width: int = 3
    mark_font_size: int = 18
    grid_font_size: int = 16
    jpeg_quality: int = 92

    @classmethod
    def from_configuration(cls) -> RenderSettings:
        return cls(**load_configuration("vlm")["render"])

    def scaled(self, value: int) -> int:
        return max(1, round(value * self.long_side_pixels / REFERENCE_LONG_SIDE))


@dataclass
class RenderedImages:
    clean: Image.Image
    marked: Image.Image


def build_marks(prelabel_boxes: pd.DataFrame) -> list[Mark]:
    """Pre-label rows of ONE image (yolo_preds.parquet, is_prelabel) -> marks 1..K by box_id."""
    rows = prelabel_boxes.sort_values("box_id")
    return [
        Mark(
            mark=position,
            box_id=int(row.box_id),
            bdd_cls=str(row.bdd_cls),
            cx=float(row.cx),
            cy=float(row.cy),
            w=float(row.w),
            h=float(row.h),
        )
        for position, row in enumerate(rows.itertuples(index=False), start=1)
    ]


def save_marks(path: Path, marks: list[Mark]) -> None:
    """Marks shown to the teacher, so an answer can be parsed without yolo_preds (Kaggle)."""
    path.write_text(json.dumps([asdict(mark) for mark in marks], indent=1), encoding="utf-8")


def load_marks(path: Path) -> list[Mark]:
    return [Mark(**fields) for fields in json.loads(path.read_text(encoding="utf-8"))]


def grid_cell_of_point(cx: float, cy: float) -> tuple[int, int]:
    """Normalised point -> (row, column) of the 3x3 grid, 0-based; the far edge is inside."""
    row = min(int(cy * GRID_ROWS), GRID_ROWS - 1)
    column = min(int(cx * GRID_COLUMNS), GRID_COLUMNS - 1)
    return max(row, 0), max(column, 0)


def count_boxes_per_cell(centers: Iterable[tuple[float, float]]) -> list[list[int]]:
    """Normalised box centers -> counts[row][column] (same layout as missed_per_cell)."""
    counts = np.zeros((GRID_ROWS, GRID_COLUMNS), dtype=int)
    for cx, cy in centers:
        row, column = grid_cell_of_point(cx, cy)
        counts[row, column] += 1
    return counts.tolist()


def load_resized_image(path: Path, long_side_pixels: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    scale = long_side_pixels / max(image.size)
    if abs(scale - 1.0) > 1e-9:
        size = (round(image.width * scale), round(image.height * scale))
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _text_color_for(background: tuple[int, int, int]) -> tuple[int, int, int]:
    red, green, blue = background
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    return (0, 0, 0) if luminance > 140 else (255, 255, 255)


def draw_grid(image: Image.Image, settings: RenderSettings) -> Image.Image:
    """Thin 3x3 grid with a shadow (visible on sky and asphalt) + "row r / column c" tags."""
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = image.size
    line_width = settings.scaled(1)
    for index in range(1, GRID_COLUMNS):
        x = round(width * index / GRID_COLUMNS)
        draw.line([(x + line_width, 0), (x + line_width, height)], GRID_SHADOW_COLOR, line_width)
        draw.line([(x, 0), (x, height)], GRID_LINE_COLOR, line_width)
    for index in range(1, GRID_ROWS):
        y = round(height * index / GRID_ROWS)
        draw.line([(0, y + line_width), (width, y + line_width)], GRID_SHADOW_COLOR, line_width)
        draw.line([(0, y), (width, y)], GRID_LINE_COLOR, line_width)
    font = _font(settings.scaled(settings.grid_font_size))
    padding = settings.scaled(3)
    for row in range(GRID_ROWS):
        for column in range(GRID_COLUMNS):
            left = round(width * column / GRID_COLUMNS) + padding
            top = round(height * row / GRID_ROWS) + padding
            text = f"row {row + 1} / column {column + 1}"
            text_box = draw.textbbox((left + padding, top + padding), text, font=font)
            draw.rectangle(
                (
                    text_box[0] - padding,
                    text_box[1] - padding,
                    text_box[2] + padding,
                    text_box[3] + padding,
                ),
                fill=(0, 0, 0, 150),
            )
            draw.text((left + padding, top + padding), text, fill=(255, 255, 255, 230), font=font)
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


Rectangle = tuple[float, float, float, float]  # left, top, right, bottom in pixels


def _overlap_area(first: Rectangle, second: Rectangle) -> float:
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    return max(width, 0.0) * max(height, 0.0)


def place_tag(
    box: Rectangle,
    tag_size: tuple[float, float],
    image_size: tuple[int, int],
    placed_tags: list[Rectangle],
) -> Rectangle:
    """Choose where a mark tag goes: the first candidate that overlaps no placed tag.

    Candidates, in order: above the top-left corner, inside it, above / inside the top-right
    corner, below / inside the bottom-left corner, left / right of the top edge. All are
    clamped into the image. If every candidate collides, take the one with least overlap.
    """
    left, top, right, bottom = box
    tag_width, tag_height = tag_size
    image_width, image_height = image_size
    candidates = [
        (left, top - tag_height),
        (left, top),
        (right - tag_width, top - tag_height),
        (right - tag_width, top),
        (left, bottom),
        (left, bottom - tag_height),
        (left - tag_width, top),
        (right, top),
    ]
    best: Rectangle | None = None
    best_overlap = float("inf")
    for candidate_left, candidate_top in candidates:
        clamped_left = min(max(candidate_left, 0.0), image_width - tag_width)
        clamped_top = min(max(candidate_top, 0.0), image_height - tag_height)
        rectangle = (clamped_left, clamped_top, clamped_left + tag_width, clamped_top + tag_height)
        overlap = sum(_overlap_area(rectangle, placed) for placed in placed_tags)
        if overlap == 0.0:
            return rectangle
        if overlap < best_overlap:
            best, best_overlap = rectangle, overlap
    assert best is not None
    return best


def draw_marks(image: Image.Image, marks: Iterable[Mark], settings: RenderSettings) -> Image.Image:
    """Outline each box in its class colour and put its mark number on a filled tag.

    Boxes are drawn first, tags last, so no outline crosses a number; tags avoid each other
    (`place_tag`) so duplicates stacked on the same object keep both numbers readable.
    """
    image = image.copy()
    draw = ImageDraw.Draw(image)
    width, height = image.size
    line_width = settings.scaled(settings.box_line_width)
    font = _font(settings.scaled(settings.mark_font_size))
    padding = settings.scaled(2)
    boxes = []
    for mark in marks:
        rectangle = (
            (mark.cx - mark.w / 2) * width,
            (mark.cy - mark.h / 2) * height,
            (mark.cx + mark.w / 2) * width,
            (mark.cy + mark.h / 2) * height,
        )
        color = CLASS_COLORS.get(mark.bdd_cls, (255, 255, 255))
        draw.rectangle(rectangle, outline=color, width=line_width)
        boxes.append((mark, rectangle, color))
    placed_tags: list[Rectangle] = []
    for mark, rectangle, color in boxes:
        text = str(mark.mark)
        text_left, text_top, text_right, text_bottom = draw.textbbox((0, 0), text, font=font)
        tag_size = (text_right - text_left + 2 * padding, text_bottom - text_top + 2 * padding)
        tag = place_tag(rectangle, tag_size, (width, height), placed_tags)
        placed_tags.append(tag)
        draw.rectangle(tag, fill=color, outline=(0, 0, 0))
        draw.text(
            (tag[0] + padding - text_left, tag[1] + padding - text_top),
            text,
            fill=_text_color_for(color),
            font=font,
        )
    return image


def render_teacher_images(
    image_path: Path, marks: list[Mark], settings: RenderSettings
) -> RenderedImages:
    photo = load_resized_image(image_path, settings.long_side_pixels)
    gridded = draw_grid(photo, settings)
    return RenderedImages(clean=gridded, marked=draw_marks(gridded, marks, settings))


def reference_answer_from_targets(
    marks: list[Mark], box_labels_json: str, fn_boxes_json: str
) -> dict:
    """What a perfect teacher would answer for boxes + missed_per_cell, from the GT matching.

    box_labels (targets.parquet) -> verdict per mark; a box on an ignored (tiny) GT counts as
    "correct" because the guideline says to leave it alone. fn_boxes centers -> grid counts.
    Context fields (occlusion, difficulty, lighting) have no GT and are left out.
    """
    verdict_by_label = {label: verdict for verdict, label in VERDICT_TO_MATCHING_LABEL.items()}
    verdict_by_label["ignore"] = "correct"
    box_labels = json.loads(box_labels_json)
    boxes = [
        {
            "mark": mark.mark,
            "verdict": verdict_by_label[box_labels[str(mark.box_id)][0]],
            "matching_label": box_labels[str(mark.box_id)][0],
            "iou": box_labels[str(mark.box_id)][1],
        }
        for mark in marks
    ]
    false_negatives = json.loads(fn_boxes_json)
    return {
        "boxes": boxes,
        "missed_per_cell": count_boxes_per_cell((box[0], box[1]) for box in false_negatives),
        "missed_classes": sorted({box[4] for box in false_negatives}),
    }


def choose_sample_image_ids(
    image_ids: list[str], prelabel_counts: dict[str, int], image_count: int, seed: int
) -> list[str]:
    """Review sample: the busiest image, one image without pre-labels, the rest at random."""
    ordered = sorted(image_ids)
    chosen: list[str] = []
    if ordered and image_count > 0:
        chosen.append(max(ordered, key=lambda image_id: prelabel_counts.get(image_id, 0)))
    empty = [image_id for image_id in ordered if prelabel_counts.get(image_id, 0) == 0]
    if empty and len(chosen) < image_count:
        chosen.append(empty[0])
    remaining = [image_id for image_id in ordered if image_id not in set(chosen)]
    random_generator = np.random.default_rng(seed)
    extra_count = min(image_count - len(chosen), len(remaining))
    chosen.extend(random_generator.choice(remaining, size=extra_count, replace=False).tolist())
    return chosen
