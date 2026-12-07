"""P2-T3: resumable VLM teacher run (fake backend, no GPU)."""

import json
from pathlib import Path

import pytest

from alce.vlm.prompt import Mark
from alce.vlm.run_teacher import (
    TeacherOutputFile,
    TeacherParameters,
    TeacherRequest,
    batched,
    choose_extra_sample_image_ids,
    merge_teacher_outputs,
    parse_shard,
    plan_teacher_requests,
    read_teacher_lines,
    run_teacher,
    select_shard_image_ids,
)
from alce.vlm.teacher_backends import Generation

IMAGE_IDS = [f"image{index:02d}" for index in range(10)]
MARKS = [Mark(mark=1, box_id=0, bdd_cls="car", cx=0.5, cy=0.5, w=0.1, h=0.1)]
VALID_ANSWER = json.dumps(
    {
        "boxes": [{"mark": 1, "verdict": "correct", "new_class": None}],
        "missed_objects": [{"category": "car", "row": 2, "column": 2}],
        "occlusion_level": "none",
        "scene_difficulty": "easy",
        "lighting": "good",
    }
)
PARAMETERS = TeacherParameters(
    batch_size=3, extra_sample_image_count=4, extra_samples_per_image=2, model_name="fake"
)


class FakeBackend:
    """Answers valid JSON, except 'garbage' for image ids in `invalid_ids`."""

    def __init__(self, invalid_ids=()):
        self.invalid_ids = set(invalid_ids)
        self.calls = []

    def generate(self, conversations, max_new_tokens, sampling):
        self.calls.append((len(conversations), sampling))
        return [
            Generation(
                text="garbage"
                if conversation[1]["content"][0]["image"] in self.invalid_ids
                else VALID_ANSWER,
                input_token_count=10,
                output_token_count=5,
            )
            for conversation in conversations
        ]


def render(image_id):
    return image_id, image_id, MARKS  # the fake backend reads the image id back


def test_parse_shard():
    assert parse_shard("2/4") == (2, 4)
    for bad in ("0/4", "5/4", "1-4", "a/b"):
        with pytest.raises(ValueError):
            parse_shard(bad)


def test_shards_partition_the_images_and_are_balanced():
    shards = [select_shard_image_ids(reversed(IMAGE_IDS), index, 3) for index in (1, 2, 3)]
    assert sorted(sum(shards, [])) == IMAGE_IDS
    assert [len(shard) for shard in shards] == [4, 3, 3]


def test_extra_subset_does_not_depend_on_sharding():
    first = choose_extra_sample_image_ids(IMAGE_IDS, 4, seed=0)
    assert first == choose_extra_sample_image_ids(list(reversed(IMAGE_IDS)), 4, seed=0)
    assert len(first) == 4 and first <= set(IMAGE_IDS)


def test_plan_puts_every_greedy_request_before_sampled_ones():
    requests = plan_teacher_requests(IMAGE_IDS[:3], {"image01"}, 2)
    assert requests == [
        TeacherRequest("image00", 0),
        TeacherRequest("image01", 0),
        TeacherRequest("image02", 0),
        TeacherRequest("image01", 1),
        TeacherRequest("image01", 2),
    ]


def test_batches_never_mix_greedy_and_sampled():
    requests = plan_teacher_requests(IMAGE_IDS[:4], {"image00", "image03"}, 1)
    batches = list(batched(requests, 3))
    assert [[request.sample_idx for request in batch] for batch in batches] == [
        [0, 0, 0],
        [0],
        [1, 1],
    ]


def test_run_writes_every_request_once_with_greedy_then_sampling(tmp_path):
    output = TeacherOutputFile(tmp_path / "shard.jsonl")
    requests = plan_teacher_requests(IMAGE_IDS[:5], {"image00", "image04"}, 2)
    backend = FakeBackend(invalid_ids={"image02"})
    report = run_teacher(requests, backend, render, output, PARAMETERS, progress=lambda _: None)
    lines = read_teacher_lines(tmp_path / "shard.jsonl")
    assert report.written == len(lines) == len(requests) == 9
    assert {(line["image_id"], line["sample_idx"]) for line in lines} == {
        (request.image_id, request.sample_idx) for request in requests
    }
    invalid = [line for line in lines if not line["valid_json"]]
    assert [line["image_id"] for line in invalid] == ["image02"]
    assert invalid[0]["raw_text"] == "garbage" and invalid[0]["error"]
    assert "raw_text" not in lines[0] and lines[0]["prompt_version"]
    # greedy batches get no sampling settings, sampled batches do
    assert [sampling is None for _, sampling in backend.calls] == [True, True, False, False]


def test_restart_skips_done_requests_and_survives_a_cut_line(tmp_path):
    path = tmp_path / "shard.jsonl"
    requests = plan_teacher_requests(IMAGE_IDS[:6], set(), 0)
    run_teacher(
        requests[:4], FakeBackend(), render, TeacherOutputFile(path), PARAMETERS, progress=print
    )
    with path.open("a", encoding="utf-8") as file:
        file.write('{"image_id": "image04", "sample_')  # session killed mid-write
    output = TeacherOutputFile(path)
    assert len(output.done) == 4
    backend = FakeBackend()
    report = run_teacher(requests, backend, render, output, PARAMETERS, progress=lambda _: None)
    assert report.already_done == 4 and report.written == 2
    assert len(read_teacher_lines(path)) == 6
    assert path.read_text(encoding="utf-8").count("\n") == 6  # cut line dropped


def test_resume_from_previous_session_file(tmp_path):
    previous = tmp_path / "session1" / "shard.jsonl"
    requests = plan_teacher_requests(IMAGE_IDS[:5], set(), 0)
    run_teacher(
        requests[:3],
        FakeBackend(),
        render,
        TeacherOutputFile(previous),
        PARAMETERS,
        progress=lambda _: None,
    )
    output = TeacherOutputFile(tmp_path / "session2" / "shard.jsonl", [previous])
    assert output.copied_line_count == 3
    report = run_teacher(requests, FakeBackend(), render, output, PARAMETERS, progress=print)
    assert report.written == 2
    assert len(read_teacher_lines(output.path)) == 5


def test_time_limit_stops_between_batches(tmp_path):
    output = TeacherOutputFile(tmp_path / "shard.jsonl")
    requests = plan_teacher_requests(IMAGE_IDS, set(), 0)
    report = run_teacher(
        requests,
        FakeBackend(),
        render,
        output,
        PARAMETERS,
        time_limit_seconds=0.0,
        progress=lambda _: None,
    )
    assert report.stopped_by_time_limit
    assert report.written == PARAMETERS.batch_size  # the first batch always runs


def _write_lines(path: Path, lines):
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


def test_merge_sorts_dedupes_and_refuses_mixed_prompts(tmp_path):
    line = {"teacher": "fake", "prompt_version": "v1", "valid_json": True}
    _write_lines(
        tmp_path / "vlm_labels_shard2of2.jsonl",
        [{**line, "image_id": "b", "sample_idx": 0}, {**line, "image_id": "a", "sample_idx": 1}],
    )
    _write_lines(
        tmp_path / "vlm_labels_shard1of2.jsonl",
        [
            {**line, "image_id": "a", "sample_idx": 0, "valid_json": False},
            {**line, "image_id": "b", "sample_idx": 0},
        ],
    )
    lines, summary = merge_teacher_outputs(sorted(tmp_path.glob("*.jsonl")))
    assert [(item["image_id"], item["sample_idx"]) for item in lines] == [
        ("a", 0),
        ("a", 1),
        ("b", 0),
    ]
    assert summary["duplicates_dropped"] == 1
    assert summary["images_with_greedy_answer"] == 2
    assert summary["greedy_valid_fraction"] == 0.5

    _write_lines(
        tmp_path / "vlm_labels_shard3of3.jsonl",
        [{**line, "image_id": "c", "sample_idx": 0, "prompt_version": "v2"}],
    )
    with pytest.raises(ValueError, match="prompt versions"):
        merge_teacher_outputs(sorted(tmp_path.glob("*.jsonl")))


def test_output_from_another_prompt_version_is_refused(tmp_path):
    path = tmp_path / "shard.jsonl"
    _write_lines(
        path,
        [{"image_id": "a", "sample_idx": 0, "teacher": "fake", "prompt_version": "v0"}],
    )
    with pytest.raises(ValueError, match="new output file"):
        TeacherOutputFile(path, teacher="fake")
    other = tmp_path / "other.jsonl"
    with pytest.raises(ValueError, match="new output file"):
        TeacherOutputFile(other, [path], teacher="fake")
