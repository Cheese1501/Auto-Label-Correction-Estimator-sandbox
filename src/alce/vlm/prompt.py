"""VLM teacher prompt + fixed verdict JSON schema (PROJECT_PLAN §7 vlm_labels.jsonl; P2-T2).

The teacher sees two images of the same scene:
  1. the clean image with a 3x3 grid (to count missed objects per cell),
  2. the same image with every pre-label box drawn and numbered (Set-of-Mark).
It answers one JSON object (`TeacherAnswer`): a verdict per numbered box, the list of missed
objects (class + grid cell) and three context attributes. `parse_verdict` turns it into the
stored `TeacherVerdict` of vlm_labels.jsonl, where the missed objects become the per-cell
counts `missed_per_cell` (PROJECT_PLAN §7 unchanged). Box verdicts map one-to-one onto the
matching labels of targets.parquet (`VERDICT_TO_MATCHING_LABEL`), so P2-T4 can measure
agreement.

The answer format in the prompt only shows placeholders, never concrete values: with v2 the
8B model copied the example answer ("correct", zero missed objects, "none" / "easy" /
"good") for every image (spike S3, docs/spikes/qwen3_vl_on_kaggle_t4.md).

The prompt restates the annotation rules of docs/cvat_guideline.md (classes, 10 px minimum,
rider vs pedestrian, box covers occluded parts): the teacher must judge errors exactly the
way the human correctors are told to fix them (I6).

Changing PROMPT_TEXT, the schema or the rendering = bump PROMPT_VERSION and re-run the teacher.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError

# v2: correct_class -> new_class (models copied the shown class)
# v3: placeholder-only answer format + missed objects listed one by one (models copied the
#     v2 example answer)
PROMPT_VERSION = "v3"
GRID_ROWS = GRID_COLUMNS = 3  # schema: missed_per_cell[3][3], row-major from the top-left
MAXIMUM_MISSED_PER_CELL = 50
MAXIMUM_MISSED_OBJECTS = 100

BddClassName = Literal[
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign",
]
BoxVerdictName = Literal["correct", "wrong_class", "loose_box", "duplicate", "false_positive"]
OcclusionLevel = Literal["none", "partial", "heavy"]
SceneDifficulty = Literal["easy", "medium", "hard"]
Lighting = Literal["good", "dim", "dark", "glare"]

# box verdict -> label written by alce.data.matching into targets.parquet box_labels
VERDICT_TO_MATCHING_LABEL = {
    "correct": "tp",
    "wrong_class": "cls",
    "loose_box": "loc",
    "duplicate": "dup",
    "false_positive": "fp",
}

MissedCount = Annotated[int, Field(ge=0, le=MAXIMUM_MISSED_PER_CELL)]
GridRow = Annotated[list[MissedCount], Field(min_length=GRID_COLUMNS, max_length=GRID_COLUMNS)]


class BoxVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mark: int = Field(ge=1, description="Number drawn on the box in image 2")
    verdict: BoxVerdictName
    new_class: BddClassName | None = Field(
        default=None, description="Only for wrong_class: the class the object really is"
    )


GridIndex = Annotated[int, Field(ge=1, le=GRID_ROWS)]  # 1-based, as tagged on image 1


class MissedObject(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: BddClassName
    row: GridIndex = Field(description="Grid row of the object's center, 1 = top")
    column: GridIndex = Field(description="Grid column of the object's center, 1 = left")


class TeacherAnswer(BaseModel):
    """What the teacher writes (prompt v3)."""

    model_config = ConfigDict(extra="forbid")

    boxes: list[BoxVerdict]
    missed_objects: Annotated[list[MissedObject], Field(max_length=MAXIMUM_MISSED_OBJECTS)]
    occlusion_level: OcclusionLevel
    scene_difficulty: SceneDifficulty
    lighting: Lighting


class TeacherVerdict(BaseModel):
    """`verdict` field of one vlm_labels.jsonl line (missed objects counted per cell)."""

    model_config = ConfigDict(extra="forbid")

    boxes: list[BoxVerdict]
    missed_per_cell: Annotated[list[GridRow], Field(min_length=GRID_ROWS, max_length=GRID_ROWS)]
    occlusion_level: OcclusionLevel
    scene_difficulty: SceneDifficulty
    lighting: Lighting


def answer_json_schema() -> dict[str, Any]:
    """JSON schema of what the teacher writes (TeacherAnswer): guided decoding in vLLM."""
    return TeacherAnswer.model_json_schema()


def verdict_json_schema() -> dict[str, Any]:
    """JSON schema of the stored verdict (TeacherVerdict) of vlm_labels.jsonl."""
    return TeacherVerdict.model_json_schema()


def count_missed_per_cell(missed_objects: Sequence[MissedObject]) -> list[list[int]]:
    counts = [[0] * GRID_COLUMNS for _ in range(GRID_ROWS)]
    for missed in missed_objects:
        counts[missed.row - 1][missed.column - 1] += 1
    return counts


@dataclass(frozen=True)
class Mark:
    """One pre-label box as drawn for the teacher. cx, cy, w, h normalised 0-1."""

    mark: int  # 1-based number drawn on the box
    box_id: int  # box_id in yolo_preds.parquet
    bdd_cls: str
    cx: float
    cy: float
    w: float
    h: float


SYSTEM_PROMPT = (
    "You are a meticulous quality inspector for 2D bounding-box annotations of driving "
    "scenes (BDD100K). You compare automatic pre-labels with what is really in the image "
    "and answer with one JSON object only."
)

_USER_PROMPT_TEMPLATE = """\
Image 1 is a dashcam photo with a 3x3 grid (rows 1-3 from top, columns 1-3 from left); \
each cell is tagged "row r / column c". The grid lines and tags are not part of the scene.
Image 2 is the same photo with the automatic pre-label boxes drawn and numbered.

Annotation rules (the same rules human annotators follow):
- Classes: pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, \
traffic sign. Nothing else is labelled (no lanes, poles, trees, animals).
- pedestrian = person walking, standing or sitting, not on a vehicle. rider = person \
riding a bicycle or motorcycle; the person and the vehicle are two separate boxes.
- Pickup trucks are truck; SUVs and passenger vans are car.
- traffic light = the whole light housing, also seen from behind. traffic sign = any \
traffic sign, not only stop signs.
- Objects whose shorter side is under 10 pixels in the 1280x720 photo are ignored.
- A box must cover the WHOLE object, including parts hidden behind other objects; at the \
image border the box stops at the border. Every object in a crowd gets its own box.

Pre-label boxes in image 2 ({box_count}):
{box_list}

Automatic pre-labels are often wrong: some boxes are false, loose or of the wrong class, and \
small, distant, dark or partly hidden objects (far cars, traffic signs, traffic lights, \
people) are often missed. Look at the photo itself; do not assume the boxes are right.

Tasks:
1. For EVERY numbered box give one verdict:
   - "correct": right object, right class, box fits well (a few pixels off is fine).
   - "wrong_class": the box is on a real object but the class is wrong (whether or not \
the box fits); put the right class in "new_class".
   - "loose_box": right object and class, but the box is clearly shifted, too small or \
too large (for example it misses an occluded part).
   - "duplicate": another numbered box already covers the same object.
   - "false_positive": there is no object of the 10 classes there.
   Check "wrong_class" before "loose_box". "new_class" is null for every verdict except \
"wrong_class", and then it must differ from the class listed for that mark.
2. Search image 1 cell by cell for objects of the 10 classes that have NO box in image 2 \
(missed objects). List each one separately in "missed_objects" with its class and the grid \
cell of its center ("row" 1-3 from the top, "column" 1-3 from the left, as tagged). Ignore \
objects under 10 pixels. Use an empty list only if every object has a box.
3. "occlusion_level": how much the labelled objects are hidden: "none", "partial", "heavy".
4. "scene_difficulty" for a human fixing these labels: "easy", "medium", "hard".
5. "lighting": "good", "dim", "dark" or "glare".

Answer with ONLY one JSON object, no text before or after it, in this format (replace \
every <...> with your own answer):
{{"boxes": [{{"mark": <mark number>, "verdict": <verdict>, "new_class": <class or null>}}, \
... one entry per mark], "missed_objects": [{{"category": <class>, "row": <1-3>, \
"column": <1-3>}}, ... one entry per missed object], "occlusion_level": <occlusion level>, \
"scene_difficulty": <scene difficulty>, "lighting": <lighting>}}
List every mark from 1 to {box_count} exactly once.{empty_note}"""

_EMPTY_NOTE = ' There are no pre-label boxes: answer with an empty list for "boxes".'


def format_box_list(marks: Sequence[Mark]) -> str:
    if not marks:
        return "(none)"
    return "\n".join(f"{mark.mark}: {mark.bdd_cls}" for mark in marks)


def build_user_prompt(marks: Sequence[Mark]) -> str:
    return _USER_PROMPT_TEMPLATE.format(
        box_count=len(marks),
        box_list=format_box_list(marks),
        empty_note="" if marks else _EMPTY_NOTE,
    )


def prompt_sha256() -> str:
    """Checksum of everything that defines the question: stored with every teacher run."""
    payload = json.dumps(
        {
            "version": PROMPT_VERSION,
            "system": SYSTEM_PROMPT,
            "user_template": _USER_PROMPT_TEMPLATE,
            "empty_note": _EMPTY_NOTE,
            "answer_schema": answer_json_schema(),
            "schema": verdict_json_schema(),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_chat_messages(clean_image: Any, marked_image: Any, marks: Sequence[Mark]) -> list[dict]:
    """Hugging Face chat format (Qwen3-VL / InternVL processors): two images, then the text."""
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": clean_image},
                {"type": "image", "image": marked_image},
                {"type": "text", "text": build_user_prompt(marks)},
            ],
        },
    ]


@dataclass(frozen=True)
class ParsedVerdict:
    valid_json: bool
    verdict: dict[str, Any] | None  # TeacherVerdict as plain dict when valid
    error: str | None
    error_kind: str | None = None  # no_json | schema (JSON/schema broken) | consistency


_THINKING_BLOCK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def extract_json_text(response_text: str) -> str | None:
    """Drop thinking blocks / code fences / chatter: keep the outermost {...}."""
    text = _THINKING_BLOCK.sub("", response_text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    return text[start : end + 1]


def parse_verdict(response_text: str, marks: Sequence[Mark]) -> ParsedVerdict:
    """Validate a teacher answer against the schema AND the marks that were shown.

    Valid only if every shown mark gets exactly one verdict and a wrong_class verdict names a
    class different from the pre-label class. new_class on other verdicts is dropped. The
    returned verdict is the stored TeacherVerdict: missed objects counted per grid cell.
    """
    json_text = extract_json_text(response_text)
    if json_text is None:
        return ParsedVerdict(False, None, "no JSON object in the answer", "no_json")
    try:
        answer = TeacherAnswer.model_validate_json(json_text)
    except ValidationError as error:
        first = error.errors()[0]
        location = ".".join(str(part) for part in first["loc"])
        return ParsedVerdict(False, None, f"schema: {location}: {first['msg']}", "schema")

    class_by_mark = {mark.mark: mark.bdd_cls for mark in marks}
    answered = [box.mark for box in answer.boxes]
    if len(answered) != len(set(answered)):
        return ParsedVerdict(False, None, "a mark is answered more than once", "consistency")
    if set(answered) != set(class_by_mark):
        missing = sorted(set(class_by_mark) - set(answered))
        unknown = sorted(set(answered) - set(class_by_mark))
        return ParsedVerdict(
            False, None, f"marks missing {missing}, unknown {unknown}", "consistency"
        )
    for box in answer.boxes:
        if box.verdict == "wrong_class":
            if box.new_class is None:
                return ParsedVerdict(
                    False, None, f"mark {box.mark}: wrong_class without class", "consistency"
                )
            if box.new_class == class_by_mark[box.mark]:
                return ParsedVerdict(
                    False,
                    None,
                    f"mark {box.mark}: wrong_class repeats the shown class",
                    "consistency",
                )
        else:
            box.new_class = None
    verdict = TeacherVerdict(
        boxes=sorted(answer.boxes, key=lambda box: box.mark),
        missed_per_cell=count_missed_per_cell(answer.missed_objects),
        occlusion_level=answer.occlusion_level,
        scene_difficulty=answer.scene_difficulty,
        lighting=answer.lighting,
    )
    return ParsedVerdict(True, verdict.model_dump(), None)


def bdd_class_names() -> tuple[str, ...]:
    return get_args(BddClassName)
