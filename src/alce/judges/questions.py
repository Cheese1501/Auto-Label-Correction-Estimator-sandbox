"""Jev question templates and request body (PROJECT_PLAN §6.6).

Each question is a typed Jev question: "noul" returns a 0-1 value, "choice" returns
probabilities over named options. Targets for offline scoring (never sent):
    missing        ADD > 0               many_missing   ADD >= many_missing_threshold
    extra_box      DELETE > 0            localization   RESIZE > 0
    wrong_class    RELABEL > 0           needs_fix      bad
    route          oracle ACCEPT / CORRECTION / MANUAL  (baseline B8 only)
Never sent: GT, targets, oracle route, file names. The image goes in as an asset; the pre-label
is drawn on an overlay with numbered boxes and listed as text.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from alce.data.schema import BDD_CLASSES

QUESTION_TEMPLATE_VERSION = "v1"
IMAGE_REFERENCE = "prelabel_overlay"
JUDGMENT_FIELDS = (
    "p_missing",
    "p_many_missing",
    "p_delete",
    "p_resize",
    "p_relabel",
    "p_bad",
    "p_route_accept",
    "p_route_correction",
    "p_route_manual",
)


def question_set(many_missing_threshold: int, with_image: bool = True) -> dict[str, dict]:
    if with_image:
        scene = f"The image `{IMAGE_REFERENCE}` is a driving scene with machine-made boxes"
    else:
        scene = "No image is attached: judge only from `boxes`, machine-made boxes of a scene"
    task = (
        f"{scene}, numbered as in `boxes`. Annotators label every pedestrian, rider, car, "
        "truck, bus, train, motorcycle, bicycle, traffic light and traffic sign with a tight box."
    )
    return {
        "missing": {
            "type": "noul",
            "instructions": f"{task} Is at least one such object visible but not boxed?",
        },
        "many_missing": {
            "type": "noul",
            "instructions": (
                f"{task} Are {many_missing_threshold} or more such objects visible but not boxed?"
            ),
        },
        "extra_box": {
            "type": "noul",
            "instructions": f"{task} Does any box not contain such an object, or duplicate one?",
        },
        "localization": {
            "type": "noul",
            "instructions": f"{task} Is any box clearly too loose, too tight or shifted?",
        },
        "wrong_class": {
            "type": "noul",
            "instructions": f"{task} Does any box carry the wrong class name?",
        },
        "needs_fix": {
            "type": "noul",
            "instructions": f"{task} Would a careful annotator need to change anything at all?",
        },
        "route": {
            "type": "choice",
            "instructions": f"{task} What is the cheapest correct way to finish this image?",
            "criteria": {
                "accept": "The boxes are already complete and correct.",
                "correction": "Fixing the given boxes is faster than drawing all from scratch.",
                "manual": "The boxes are so poor that drawing everything from scratch is faster.",
            },
        },
    }


def box_summary(
    boxes_xyxy: Sequence[Sequence[float]],
    class_ids: Sequence[int],
    confidences: Sequence[float] | None,
) -> list[dict]:
    summary = []
    for index, (box, class_id) in enumerate(zip(boxes_xyxy, class_ids, strict=True), start=1):
        entry = {
            "id": index,
            "class": BDD_CLASSES[int(class_id)],
            "box_xyxy_pixels": [round(float(value), 1) for value in box],
        }
        if confidences is not None:
            entry["confidence"] = round(float(confidences[index - 1]), 3)
        summary.append(entry)
    return summary


def build_request_body(
    model: str,
    boxes: list[dict],
    many_missing_threshold: int,
    image_base64: str | None,
    image_format: str = "jpg",
    base_scores: dict | None = None,
    image_size: tuple[int, int] | None = None,
) -> dict:
    """Body for POST /v1/systemone. Without an image the judgment is text-only."""
    state: dict = {"boxes": boxes}
    if image_size is not None:
        state["image_size_pixels"] = {"width": image_size[0], "height": image_size[1]}
    if base_scores is not None:
        state["statistical_estimate"] = base_scores
    questions = question_set(many_missing_threshold, with_image=image_base64 is not None)
    body = {"model": model, "state": state, "questions": questions}
    if image_base64 is not None:
        state[IMAGE_REFERENCE] = IMAGE_REFERENCE  # every asset must be referenced
        body["assets"] = {
            IMAGE_REFERENCE: {"type": "image", "format": image_format, "data_base64": image_base64}
        }
    return body


def template_hash(many_missing_threshold: int, with_image: bool = True) -> str:
    canonical = json.dumps(
        {
            "version": QUESTION_TEMPLATE_VERSION,
            "questions": question_set(many_missing_threshold, with_image),
        },
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def normalize_answers(answers: dict) -> dict[str, float | None]:
    """Jev `answers` -> internal judgment fields (None when a question has no answer)."""

    def fields(value) -> dict:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("Jev answer must be an object")
        return value

    def probability(value) -> float | None:
        if value is None:
            return None
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError("Jev probability must be numeric and within [0, 1]")
        return float(value)

    answers = fields(answers)

    def noul(question_id: str) -> float | None:
        return probability(fields(answers.get(question_id)).get("noul"))

    route = fields(fields(answers.get("route")).get("probabilities"))
    return {
        "p_missing": noul("missing"),
        "p_many_missing": noul("many_missing"),
        "p_delete": noul("extra_box"),
        "p_resize": noul("localization"),
        "p_relabel": noul("wrong_class"),
        "p_bad": noul("needs_fix"),
        "p_route_accept": probability(route.get("accept")),
        "p_route_correction": probability(route.get("correction")),
        "p_route_manual": probability(route.get("manual")),
    }
