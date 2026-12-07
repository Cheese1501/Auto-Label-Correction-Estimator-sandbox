"""P2-T2: VLM teacher prompt v4 (scene context attributes), schema and answer parsing."""

import json

from alce.vlm.prompt import (
    CONTEXT_ATTRIBUTE_VALUES,
    PROMPT_VERSION,
    USER_PROMPT,
    build_chat_messages,
    parse_verdict,
    prompt_sha256,
    verdict_json_schema,
)


def _answer(**overrides) -> str:
    answer = {"occlusion_level": "partial", "scene_difficulty": "medium", "lighting": "dark"}
    answer.update(overrides)
    return json.dumps(answer)


def test_valid_answer_is_parsed():
    parsed = parse_verdict(_answer())
    assert parsed.valid_json, parsed.error
    assert parsed.verdict == {
        "occlusion_level": "partial",
        "scene_difficulty": "medium",
        "lighting": "dark",
    }


def test_answer_wrapped_in_code_fence_and_thinking_is_accepted():
    text = f"<think>let me look {{at}} it</think>\n```json\n{_answer()}\n```\nDone."
    assert parse_verdict(text).valid_json


def test_schema_violations_are_invalid_and_classified():
    assert parse_verdict("no json here").error_kind == "no_json"
    for bad in (
        _answer(lighting="sunny"),
        _answer(extra_field=1),
        _answer(boxes=[]),  # v1-v3 fields are gone
        json.dumps({"occlusion_level": "none", "lighting": "good"}),  # missing field
        "{not: json}",
    ):
        parsed = parse_verdict(bad)
        assert not parsed.valid_json and parsed.error_kind == "schema", bad
    assert parse_verdict(_answer()).error_kind is None


def test_chat_messages_have_one_photo_then_text():
    messages = build_chat_messages("photo.jpg")
    user_content = messages[1]["content"]
    assert [part["type"] for part in user_content] == ["image", "text"]
    assert user_content[0]["image"] == "photo.jpg"


def test_prompt_names_every_allowed_value():
    for values in CONTEXT_ATTRIBUTE_VALUES.values():
        for value in values:
            assert f'"{value}"' in USER_PROMPT, value


def test_answer_format_shows_no_answer_values():
    """v2 showed a filled-in example and the 8B model copied it for every image (S3)."""
    answer_format = USER_PROMPT[USER_PROMPT.index("in this format") :]
    for values in CONTEXT_ATTRIBUTE_VALUES.values():
        for value in values:
            assert f'"{value}"' not in answer_format, value
    assert "<lighting>" in answer_format


def test_prompt_checksum_is_stable_and_schema_is_json():
    assert PROMPT_VERSION == "v4"
    assert prompt_sha256() == prompt_sha256()
    assert len(prompt_sha256()) == 64
    json.dumps(verdict_json_schema())
