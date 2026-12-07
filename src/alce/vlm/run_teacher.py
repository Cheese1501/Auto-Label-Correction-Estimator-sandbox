"""Run the VLM teacher over the BDD images -> vlm_labels.jsonl (PROJECT_PLAN §7; P2-T3).

Built for Kaggle sessions that can stop at any moment:
  * `--shard i/N` (1-based) splits the sorted image ids round-robin, so several accounts run
    in parallel on balanced shards;
  * every request is (image_id, sample_idx): sample_idx 0 = greedy for every image, then
    sample_idx 1..k = sampled answers for a fixed subset of images (same subset whatever the
    sharding). Greedy requests come first, so a run cut short still covers every image once;
  * each finished batch is appended to the shard's JSONL and flushed to disk; a restart skips
    the (image_id, sample_idx) pairs already written. Kaggle wipes /kaggle/working between
    sessions, so earlier partial files can be attached and passed with `--resume-from`: their
    lines are copied into the new output first.
`merge_teacher_outputs` joins the shard files into one vlm_labels.jsonl.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from alce.configuration import load_configuration
from alce.vlm.prompt import PROMPT_VERSION, Mark, build_chat_messages, parse_verdict
from alce.vlm.teacher_backends import SamplingSettings, TeacherBackend


@dataclass(frozen=True)
class TeacherParameters:
    model_name: str = "Qwen/Qwen3-VL-8B-Instruct"
    backend: str = "transformers"
    quantization: str = "4bit"
    batch_size: int = 4
    max_pixels: int = 1280 * 720
    max_new_tokens: int = 1024
    extra_sample_image_count: int = 3000
    extra_samples_per_image: int = 2
    sampling_temperature: float = 0.7
    sampling_top_p: float = 0.9
    seed: int = 0

    @classmethod
    def from_configuration(cls) -> TeacherParameters:
        return cls(**load_configuration("vlm")["teacher"])


@dataclass(frozen=True, order=True)
class TeacherRequest:
    image_id: str
    sample_idx: int  # 0 = greedy


def parse_shard(text: str) -> tuple[int, int]:
    """'2/4' -> (2, 4); shards are 1-based."""
    try:
        index_text, count_text = text.split("/")
        shard_index, shard_count = int(index_text), int(count_text)
    except ValueError as error:
        raise ValueError(f"shard must look like 1/4, got {text!r}") from error
    if not 1 <= shard_index <= shard_count:
        raise ValueError(f"shard index must be in 1..{shard_count}, got {shard_index}")
    return shard_index, shard_count


def select_shard_image_ids(image_ids: Iterable[str], shard_index: int, shard_count: int) -> list:
    """Round-robin over the sorted ids: shards differ by at most one image."""
    ordered = sorted(image_ids)
    return [
        image_id
        for position, image_id in enumerate(ordered)
        if position % shard_count == shard_index - 1
    ]


def choose_extra_sample_image_ids(
    all_image_ids: Iterable[str], image_count: int, seed: int
) -> set[str]:
    """Fixed subset over ALL images (not per shard) that gets extra sampled answers."""
    ordered = sorted(all_image_ids)
    count = min(image_count, len(ordered))
    random_generator = np.random.default_rng(seed)
    return set(random_generator.choice(ordered, size=count, replace=False).tolist())


def plan_teacher_requests(
    shard_image_ids: Sequence[str], extra_image_ids: set[str], extra_samples_per_image: int
) -> list[TeacherRequest]:
    """All greedy requests first, then the sampled ones (sample_idx 1..k)."""
    greedy = [TeacherRequest(image_id, 0) for image_id in sorted(shard_image_ids)]
    sampled = [
        TeacherRequest(image_id, sample_idx)
        for sample_idx in range(1, extra_samples_per_image + 1)
        for image_id in sorted(shard_image_ids)
        if image_id in extra_image_ids
    ]
    return greedy + sampled


def read_teacher_lines(path: Path) -> list[dict]:
    """Complete JSON lines of a teacher output; a line cut by a crash is ignored."""
    lines = []
    with path.open(encoding="utf-8") as file:
        for raw_line in file:
            try:
                lines.append(json.loads(raw_line))
            except json.JSONDecodeError:
                continue
    return lines


def request_key(line: dict) -> TeacherRequest:
    return TeacherRequest(line["image_id"], int(line["sample_idx"]))


class TeacherOutputFile:
    """Append-only JSONL with crash-safe writes; remembers which requests are done.

    Every line already there (or in a --resume-from file) must come from the same teacher and
    prompt version: answers to another question must never count as done.
    """

    def __init__(
        self,
        path: Path,
        resume_from: Sequence[Path] = (),
        teacher: str | None = None,
        prompt_version: str = PROMPT_VERSION,
    ) -> None:
        self.path = path
        self.teacher = teacher
        self.prompt_version = prompt_version
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = read_teacher_lines(path) if path.is_file() else []
        self._check_origin(existing, path)
        # rewrite without a possibly truncated last line before appending
        path.write_text("".join(json.dumps(line) + "\n" for line in existing), encoding="utf-8")
        self.done: set[TeacherRequest] = {request_key(line) for line in existing}
        self.copied_line_count = 0
        for resume_path in resume_from:
            resumed = read_teacher_lines(resume_path)
            self._check_origin(resumed, resume_path)
            new_lines = [line for line in resumed if request_key(line) not in self.done]
            self.append(new_lines)
            self.copied_line_count += len(new_lines)

    def _check_origin(self, lines: Sequence[dict], path: Path) -> None:
        for line in lines:
            same_teacher = self.teacher is None or line["teacher"] == self.teacher
            if not same_teacher or line.get("prompt_version") != self.prompt_version:
                raise ValueError(
                    f"{path}: has answers from teacher {line['teacher']!r} prompt "
                    f"{line.get('prompt_version')!r}, this run is {self.teacher!r} "
                    f"{self.prompt_version!r}; use a new output file"
                )

    def append(self, lines: Sequence[dict]) -> None:
        if not lines:
            return
        with self.path.open("a", encoding="utf-8") as file:
            for line in lines:
                file.write(json.dumps(line) + "\n")
            file.flush()
            os.fsync(file.fileno())
        self.done.update(request_key(line) for line in lines)


RenderFunction = Callable[[str], tuple[object, object, list[Mark]]]


def batched(requests: Sequence[TeacherRequest], batch_size: int) -> Iterator[list]:
    """Batches never mix greedy and sampled requests (different decoding settings)."""
    batch: list[TeacherRequest] = []
    for request in requests:
        if batch and (
            len(batch) == batch_size or (batch[0].sample_idx == 0) != (request.sample_idx == 0)
        ):
            yield batch
            batch = []
        batch.append(request)
    if batch:
        yield batch


def build_teacher_line(
    request: TeacherRequest, teacher_name: str, text: str, marks: list[Mark]
) -> dict:
    """One vlm_labels.jsonl line (§7) + prompt_version; raw text kept only when invalid."""
    parsed = parse_verdict(text, marks)
    line = {
        "image_id": request.image_id,
        "teacher": teacher_name,
        "sample_idx": request.sample_idx,
        "valid_json": parsed.valid_json,
        "verdict": parsed.verdict,
        "agree_score": None,  # filled by P2-T4
        "prompt_version": PROMPT_VERSION,
    }
    if not parsed.valid_json:
        line["error"] = parsed.error
        line["error_kind"] = parsed.error_kind
        line["raw_text"] = text
    return line


@dataclass
class TeacherRunReport:
    requested: int
    already_done: int
    written: int
    valid: int
    seconds: float
    stopped_by_time_limit: bool


def run_teacher(
    requests: Sequence[TeacherRequest],
    backend: TeacherBackend,
    render: RenderFunction,
    output: TeacherOutputFile,
    parameters: TeacherParameters,
    time_limit_seconds: float | None = None,
    progress: Callable[[str], None] = print,
) -> TeacherRunReport:
    pending = [request for request in requests if request not in output.done]
    start = time.perf_counter()
    written = valid = 0
    stopped = False
    for batch_number, batch in enumerate(batched(pending, parameters.batch_size), start=1):
        elapsed_before_batch = time.perf_counter() - start
        if (
            batch_number > 1
            and time_limit_seconds is not None
            and elapsed_before_batch > time_limit_seconds
        ):
            stopped = True
            break
        rendered = [render(request.image_id) for request in batch]
        conversations = [
            build_chat_messages(clean, marked, marks) for clean, marked, marks in rendered
        ]
        sampling = None
        if batch[0].sample_idx > 0:
            sampling = SamplingSettings(
                temperature=parameters.sampling_temperature,
                top_p=parameters.sampling_top_p,
                seed=parameters.seed * 1_000_003 + batch_number,
            )
        generations = backend.generate(conversations, parameters.max_new_tokens, sampling)
        lines = [
            build_teacher_line(request, parameters.model_name, generation.text, marks)
            for request, generation, (_, _, marks) in zip(batch, generations, rendered, strict=True)
        ]
        output.append(lines)
        written += len(lines)
        valid += sum(line["valid_json"] for line in lines)
        elapsed = time.perf_counter() - start
        progress(
            f"{written}/{len(pending)} written  valid {valid / written:.1%}  "
            f"{elapsed / written:.1f} s/answer  elapsed {elapsed / 3600:.2f} h"
        )
    return TeacherRunReport(
        requested=len(requests),
        already_done=len(requests) - len(pending),
        written=written,
        valid=valid,
        seconds=time.perf_counter() - start,
        stopped_by_time_limit=stopped,
    )


def write_run_metadata(path: Path, metadata: dict) -> None:
    path.write_text(json.dumps(metadata, indent=1), encoding="utf-8")


def merge_teacher_outputs(paths: Sequence[Path]) -> tuple[list[dict], dict]:
    """Shard files -> one list sorted by (image_id, sample_idx); first answer of a pair wins.

    Refuses to mix prompt versions or teachers: they answer different questions.
    """
    merged: dict[TeacherRequest, dict] = {}
    duplicates = 0
    for path in paths:
        for line in read_teacher_lines(path):
            key = request_key(line)
            if key in merged:
                duplicates += 1
                continue
            merged[key] = line
    lines = [merged[key] for key in sorted(merged)]
    versions = {(line["teacher"], line.get("prompt_version")) for line in lines}
    if len(versions) > 1:
        raise ValueError(f"shards mix teachers / prompt versions: {sorted(versions)}")
    greedy = [line for line in lines if line["sample_idx"] == 0]
    summary = {
        "lines": len(lines),
        "duplicates_dropped": duplicates,
        "images_with_greedy_answer": len(greedy),
        "greedy_valid_fraction": (
            sum(line["valid_json"] for line in greedy) / len(greedy) if greedy else float("nan")
        ),
        "sampled_answers": len(lines) - len(greedy),
        "teacher_and_prompt": sorted(versions),
    }
    return lines, summary


def parameters_as_dict(parameters: TeacherParameters) -> dict:
    return asdict(parameters)
