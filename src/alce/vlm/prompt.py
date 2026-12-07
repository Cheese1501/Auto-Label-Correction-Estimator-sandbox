"""VLM teacher prompt + fixed verdict JSON schema (PROJECT_PLAN §7 vlm_labels.jsonl; P2-T2).

Prompt v4: the teacher sees ONE image (the plain BDD photo) and answers three scene context
attributes (`TeacherVerdict`): occlusion level, scene difficulty and lighting. They are the
soft targets of the Student's context heads (§10).

Earlier prompts (v1-v3) also asked for a verdict per numbered pre-label box and the missed
objects per 3x3 grid cell. In spike S3 (docs/spikes/qwen3_vl_on_kaggle_t4.md) Qwen3-VL-8B
reported zero missed objects on every image (GT: 2-29 per image) and called almost every box
"correct", so box / missed-object distillation was dropped (PROJECT_PLAN §13, 2026-12-07):
the Student learns those from the GT targets of every image instead.

The answer format in the prompt only shows placeholders, never concrete values: with v2 the
8B model copied a filled-in example answer for every image.

Changing the prompt text or the schema = bump PROMPT_VERSION and re-run the teacher.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, ValidationError

# v2: correct_class -> new_class (models copied the shown class)
# v3: placeholder-only answer format + missed objects listed one by one
# v4: one plain photo, context attributes only (S3: no usable box / missed-object answers)
PROMPT_VERSION = "v4"

OcclusionLevel = Literal["none", "partial", "heavy"]
SceneDifficulty = Literal["easy", "medium", "hard"]
Lighting = Literal["good", "dim", "dark", "glare"]


class TeacherVerdict(BaseModel):
    """`verdict` field of one vlm_labels.jsonl line."""

    model_config = ConfigDict(extra="forbid")

    occlusion_level: OcclusionLevel
    scene_difficulty: SceneDifficulty
    lighting: Lighting


CONTEXT_ATTRIBUTE_VALUES: dict[str, tuple[str, ...]] = {
    "occlusion_level": get_args(OcclusionLevel),
    "scene_difficulty": get_args(SceneDifficulty),
    "lighting": get_args(Lighting),
}


def verdict_json_schema() -> dict[str, Any]:
    """JSON schema of TeacherVerdict, e.g. for guided decoding in vLLM."""
    return TeacherVerdict.model_json_schema()


SYSTEM_PROMPT = (
    "You are an experienced annotator of 2D bounding boxes for driving scenes (BDD100K). "
    "You describe how hard a photo is to annotate and answer with one JSON object only."
)

USER_PROMPT = """\
The image is a dashcam photo. Annotators draw one box around every object of these \
classes: pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, \
traffic sign (objects whose shorter side is under 10 pixels in the 1280x720 photo are \
ignored). Look at the photo and judge:

1. "occlusion_level": how much these objects are hidden behind other objects or cut by the \
image border: "none" (all fully visible), "partial" (some objects partly hidden), \
"heavy" (many objects largely hidden, e.g. dense traffic or crowds).
2. "scene_difficulty": how hard it is to box every such object correctly: "easy" (few, \
large, clearly visible objects), "medium", "hard" (many small, distant, crowded, blurred \
or dark objects).
3. "lighting": "good" (daylight, clear view), "dim" (dusk, dawn, overcast or shade), \
"dark" (night), "glare" (sun, headlights or reflections that wash out part of the view).

Answer with ONLY one JSON object, no text before or after it, in this format (replace \
every <...> with your own answer):
{"occlusion_level": <occlusion level>, "scene_difficulty": <scene difficulty>, \
"lighting": <lighting>}"""


def prompt_sha256() -> str:
    """Checksum of everything that defines the question: stored with every teacher run."""
    payload = json.dumps(
        {
            "version": PROMPT_VERSION,
            "system": SYSTEM_PROMPT,
            "user": USER_PROMPT,
            "schema": verdict_json_schema(),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_chat_messages(photo: Any) -> list[dict]:
    """Hugging Face chat format (Qwen3-VL / InternVL processors): the photo, then the text."""
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": photo},
                {"type": "text", "text": USER_PROMPT},
            ],
        },
    ]


@dataclass(frozen=True)
class ParsedVerdict:
    valid_json: bool
    verdict: dict[str, Any] | None  # TeacherVerdict as plain dict when valid
    error: str | None
    error_kind: str | None = None  # no_json | schema


_THINKING_BLOCK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def extract_json_text(response_text: str) -> str | None:
    """Drop thinking blocks / code fences / chatter: keep the outermost {...}."""
    text = _THINKING_BLOCK.sub("", response_text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    return text[start : end + 1]


def parse_verdict(response_text: str) -> ParsedVerdict:
    """Validate a teacher answer against the schema."""
    json_text = extract_json_text(response_text)
    if json_text is None:
        return ParsedVerdict(False, None, "no JSON object in the answer", "no_json")
    try:
        verdict = TeacherVerdict.model_validate_json(json_text)
    except ValidationError as error:
        first = error.errors()[0]
        location = ".".join(str(part) for part in first["loc"])
        return ParsedVerdict(False, None, f"schema: {location}: {first['msg']}", "schema")
    return ParsedVerdict(True, verdict.model_dump(), None)
