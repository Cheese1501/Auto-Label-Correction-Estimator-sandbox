"""P2-T2: VLM teacher prompt, verdict schema and answer parsing."""

import json

from alce.data.class_mapping import BDD_CLASSES
from alce.vlm.prompt import (
    PROMPT_VERSION,
    VERDICT_TO_MATCHING_LABEL,
    Mark,
    answer_json_schema,
    bdd_class_names,
    build_chat_messages,
    build_user_prompt,
    parse_verdict,
    prompt_sha256,
    verdict_json_schema,
)

MARKS = [
    Mark(mark=1, box_id=0, bdd_cls="car", cx=0.5, cy=0.5, w=0.1, h=0.1),
    Mark(mark=2, box_id=1, bdd_cls="pedestrian", cx=0.2, cy=0.6, w=0.02, h=0.08),
]


def _answer(**overrides) -> str:
    answer = {
        "boxes": [
            {"mark": 2, "verdict": "wrong_class", "new_class": "rider"},
            {"mark": 1, "verdict": "correct", "new_class": None},
        ],
        "missed_objects": [
            {"category": "car", "row": 1, "column": 3},
            {"category": "traffic sign", "row": 2, "column": 1},
            {"category": "pedestrian", "row": 2, "column": 1},
        ],
        "occlusion_level": "partial",
        "scene_difficulty": "medium",
        "lighting": "good",
    }
    answer.update(overrides)
    return json.dumps(answer)


def test_class_literal_matches_class_map():
    assert list(bdd_class_names()) == BDD_CLASSES


def test_verdicts_cover_matching_labels():
    assert set(VERDICT_TO_MATCHING_LABEL.values()) == {"tp", "cls", "loc", "dup", "fp"}


def test_valid_answer_is_parsed_and_sorted_by_mark():
    parsed = parse_verdict(_answer(), MARKS)
    assert parsed.valid_json, parsed.error
    assert [box["mark"] for box in parsed.verdict["boxes"]] == [1, 2]
    assert parsed.verdict["missed_per_cell"] == [[0, 0, 1], [2, 0, 0], [0, 0, 0]]
    assert "missed_objects" not in parsed.verdict  # stored verdict = PROJECT_PLAN §7


def test_answer_wrapped_in_code_fence_and_thinking_is_accepted():
    text = f"<think>let me look {{at}} it</think>\n```json\n{_answer()}\n```\nDone."
    assert parse_verdict(text, MARKS).valid_json


def test_missing_mark_is_invalid():
    answer = _answer(boxes=[{"mark": 1, "verdict": "correct"}])
    parsed = parse_verdict(answer, MARKS)
    assert not parsed.valid_json
    assert "missing [2]" in parsed.error


def test_duplicate_or_unknown_mark_is_invalid():
    duplicated = _answer(
        boxes=[
            {"mark": 1, "verdict": "correct"},
            {"mark": 1, "verdict": "duplicate"},
            {"mark": 2, "verdict": "correct"},
        ]
    )
    assert not parse_verdict(duplicated, MARKS).valid_json
    unknown = _answer(
        boxes=[
            {"mark": 1, "verdict": "correct"},
            {"mark": 2, "verdict": "correct"},
            {"mark": 3, "verdict": "correct"},
        ]
    )
    assert "unknown [3]" in parse_verdict(unknown, MARKS).error


def test_wrong_class_needs_a_different_class():
    without_class = _answer(
        boxes=[{"mark": 1, "verdict": "correct"}, {"mark": 2, "verdict": "wrong_class"}]
    )
    assert not parse_verdict(without_class, MARKS).valid_json
    same_class = _answer(
        boxes=[
            {"mark": 1, "verdict": "correct"},
            {"mark": 2, "verdict": "wrong_class", "new_class": "pedestrian"},
        ]
    )
    assert not parse_verdict(same_class, MARKS).valid_json


def test_new_class_on_other_verdicts_is_dropped():
    answer = _answer(
        boxes=[
            {"mark": 1, "verdict": "loose_box", "new_class": "truck"},
            {"mark": 2, "verdict": "correct"},
        ]
    )
    parsed = parse_verdict(answer, MARKS)
    assert parsed.valid_json
    assert parsed.verdict["boxes"][0]["new_class"] is None


def test_schema_violations_are_invalid():
    for bad in (
        _answer(missed_objects=[{"category": "car", "row": 0, "column": 1}]),  # 1-based
        _answer(missed_objects=[{"category": "car", "row": 1, "column": 4}]),
        _answer(missed_objects=[{"category": "dog", "row": 1, "column": 1}]),
        _answer(missed_per_cell=[[0, 0, 0], [0, 0, 0], [0, 0, 0]]),  # v2 field
        _answer(lighting="sunny"),
        _answer(extra_field=1),
        "no json here",
        "{not: json}",
    ):
        assert not parse_verdict(bad, MARKS).valid_json, bad


def test_image_without_prelabels():
    prompt = build_user_prompt([])
    assert "(none)" in prompt
    assert '"boxes"' in prompt
    assert parse_verdict(_answer(boxes=[]), []).valid_json


def test_prompt_lists_every_mark_with_its_class():
    prompt = build_user_prompt(MARKS)
    assert "1: car\n2: pedestrian" in prompt
    assert "from 1 to 2 exactly once" in prompt


def test_chat_messages_have_two_images_then_text():
    messages = build_chat_messages("clean.jpg", "marked.jpg", MARKS)
    user_content = messages[1]["content"]
    assert [part["type"] for part in user_content] == ["image", "image", "text"]
    assert user_content[0]["image"] == "clean.jpg"


def test_prompt_checksum_is_stable_and_schema_is_json():
    assert PROMPT_VERSION
    assert prompt_sha256() == prompt_sha256()
    assert len(prompt_sha256()) == 64
    json.dumps(verdict_json_schema())
    json.dumps(answer_json_schema())


def test_answer_format_shows_no_answer_values():
    """v2 showed a filled-in example and the 8B model copied it for every image (S3)."""
    prompt = build_user_prompt(MARKS)
    answer_format = prompt[prompt.index("in this format") :]
    for copied_value in ('"correct"', "[0, 0, 0]", '"none"', '"easy"', '"good"', '"car"'):
        assert copied_value not in answer_format, copied_value
    assert "<verdict>" in answer_format and '"missed_objects"' in answer_format


def test_invalid_answers_are_classified():
    assert parse_verdict("no json here", MARKS).error_kind == "no_json"
    assert parse_verdict(_answer(lighting="sunny"), MARKS).error_kind == "schema"
    missing = _answer(boxes=[{"mark": 1, "verdict": "correct"}])
    assert parse_verdict(missing, MARKS).error_kind == "consistency"
    assert parse_verdict(_answer(), MARKS).error_kind is None
