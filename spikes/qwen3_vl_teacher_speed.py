"""Spike S3: Qwen3-VL as VLM teacher - seconds per image, % valid JSON, VRAM (PROJECT_PLAN §4).

Input: a folder made by `alce vlm render-samples` (per image: *_1_grid.jpg, *_2_marks.jpg,
*_marks.json, optional *_reference.json). On Kaggle the folder comes as a private dataset.

    python spikes/qwen3_vl_teacher_speed.py --samples-directory outputs/vlm_samples \
        [--model-name Qwen/Qwen3-VL-8B-Instruct] [--backend transformers|vllm] \
        [--quantization 4bit|none] [--batch-size 1] [--max-pixels 921600]

Backends
- transformers: bitsandbytes 4-bit NF4 (default) on one GPU, greedy decoding.
- vllm: fp16 weights, tensor parallel over all visible GPUs (Kaggle T4 x2), greedy decoding
  constrained to the verdict JSON schema.
T4 has no bfloat16: everything runs in float16.

Writes <outputs>/spikes/s3_qwen3_vl/<run name>/answers.jsonl + summary.json and prints the
summary. The first batch is a warm-up and is left out of the timing.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from alce import configuration
from alce.vlm.prompt import (
    PROMPT_VERSION,
    Mark,
    build_chat_messages,
    parse_verdict,
    prompt_sha256,
)
from alce.vlm.render_som import load_marks
from alce.vlm.teacher_backends import load_teacher_backend

DEFAULT_MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_MAX_PIXELS = 1280 * 720  # BDD images unchanged; lower it to trade accuracy for speed


@dataclass
class Sample:
    image_id: str
    grid_image_path: Path
    marked_image_path: Path
    marks: list[Mark]
    reference: dict | None


def load_samples(directory: Path, limit: int) -> list[Sample]:
    samples = []
    for marks_path in sorted(directory.glob("*_marks.json")):
        image_id = marks_path.name.removesuffix("_marks.json")
        reference_path = directory / f"{image_id}_reference.json"
        samples.append(
            Sample(
                image_id=image_id,
                grid_image_path=directory / f"{image_id}_1_grid.jpg",
                marked_image_path=directory / f"{image_id}_2_marks.jpg",
                marks=load_marks(marks_path),
                reference=(
                    json.loads(reference_path.read_text(encoding="utf-8"))
                    if reference_path.is_file()
                    else None
                ),
            )
        )
    return samples[:limit] if limit else samples


def compare_with_reference(answers: list[dict], samples: list[Sample]) -> dict:
    """Rough teacher-vs-GT agreement on the valid answers (20 images: indicative only)."""
    sample_by_id = {sample.image_id: sample for sample in samples}
    agreeing_boxes = total_boxes = 0
    teacher_missed, reference_missed = [], []
    teacher_verdicts: Counter = Counter()
    reference_verdict_counts: Counter = Counter()
    attributes: Counter = Counter()
    for answer in answers:
        reference = sample_by_id[answer["image_id"]].reference
        if not answer["valid_json"] or reference is None:
            continue
        reference_verdicts = {box["mark"]: box["verdict"] for box in reference["boxes"]}
        reference_verdict_counts.update(reference_verdicts.values())
        for name in ("occlusion_level", "scene_difficulty", "lighting"):
            attributes[f"{name}={answer['verdict'][name]}"] += 1
        for box in answer["verdict"]["boxes"]:
            teacher_verdicts[box["verdict"]] += 1
            total_boxes += 1
            agreeing_boxes += box["verdict"] == reference_verdicts[box["mark"]]
        teacher_missed.append(int(np.sum(answer["verdict"]["missed_per_cell"])))
        reference_missed.append(int(np.sum(reference["missed_per_cell"])))
    correlation = (
        float(spearmanr(teacher_missed, reference_missed).statistic)
        if len(teacher_missed) >= 3 and len(set(reference_missed)) > 1
        else float("nan")
    )
    return {
        "box_verdict_agreement": agreeing_boxes / total_boxes if total_boxes else float("nan"),
        "boxes_compared": total_boxes,
        "missed_total_spearman": correlation,
        "teacher_missed_total": int(np.sum(teacher_missed)),
        "reference_missed_total": int(np.sum(reference_missed)),
        # a teacher that answers the same thing for every image shows up here at once
        "teacher_missed_per_image": teacher_missed,
        "reference_missed_per_image": reference_missed,
        "teacher_verdict_counts": dict(sorted(teacher_verdicts.items())),
        "reference_verdict_counts": dict(sorted(reference_verdict_counts.items())),
        "teacher_attribute_counts": dict(sorted(attributes.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-directory", default="")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--quantization", choices=["4bit", "none"], default="4bit")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--image-limit", type=int, default=0)
    parser.add_argument("--run-name", default="")
    arguments = parser.parse_args()

    samples_directory = (
        Path(arguments.samples_directory)
        if arguments.samples_directory
        else configuration.resolve_path("outputs") / "vlm_samples"
    )
    samples = load_samples(samples_directory, arguments.image_limit)
    if not samples:
        raise SystemExit(f"no *_marks.json in {samples_directory} (run alce vlm render-samples)")
    quantization = arguments.quantization if arguments.backend == "transformers" else "none"
    run_name = arguments.run_name or (
        f"{arguments.model_name.split('/')[-1]}_{arguments.backend}_{quantization}"
        f"_batch{arguments.batch_size}_pixels{arguments.max_pixels}_prompt{PROMPT_VERSION}"
    )
    destination = configuration.resolve_path("outputs") / "spikes" / "s3_qwen3_vl" / run_name
    destination.mkdir(parents=True, exist_ok=True)
    gpu_names = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    print(f"{len(samples)} samples from {samples_directory}; GPUs {gpu_names}; run {run_name}")

    load_start = time.perf_counter()
    teacher = load_teacher_backend(
        arguments.backend, arguments.model_name, quantization, arguments.max_pixels
    )
    load_seconds = time.perf_counter() - load_start
    print(f"model loaded in {load_seconds:.0f} s")
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(index)

    answers: list[dict] = []
    timed_seconds_per_image: list[float] = []
    batches = [
        samples[start : start + arguments.batch_size]
        for start in range(0, len(samples), arguments.batch_size)
    ]
    for batch_index, batch in enumerate(batches):
        conversations = [
            build_chat_messages(
                str(sample.grid_image_path), str(sample.marked_image_path), sample.marks
            )
            for sample in batch
        ]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        generations = teacher.generate(conversations, arguments.max_new_tokens, None)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        seconds_per_image = (time.perf_counter() - start) / len(batch)
        if batch_index > 0 or len(batches) == 1:
            timed_seconds_per_image.extend([seconds_per_image] * len(batch))
        for sample, generation in zip(batch, generations, strict=True):
            parsed = parse_verdict(generation.text, sample.marks)
            answers.append(
                {
                    "image_id": sample.image_id,
                    "teacher": arguments.model_name,
                    "sample_idx": 0,
                    "valid_json": parsed.valid_json,
                    "verdict": parsed.verdict,
                    "agree_score": None,
                    "error": parsed.error,
                    "error_kind": parsed.error_kind,
                    "mark_count": len(sample.marks),
                    "seconds": seconds_per_image,
                    "input_tokens": generation.input_token_count,
                    "output_tokens": generation.output_token_count,
                    "raw_text": generation.text,
                }
            )
            print(
                f"{sample.image_id}: {len(sample.marks):>2} marks  "
                f"{seconds_per_image:6.1f} s  in {generation.input_token_count:>5} "
                f"out {generation.output_token_count:>4} tokens  "
                f"{'valid' if parsed.valid_json else 'INVALID: ' + str(parsed.error)}"
            )

    with (destination / "answers.jsonl").open("w", encoding="utf-8") as file:
        for answer in answers:
            file.write(json.dumps(answer) + "\n")
    peak_memory_megabytes = (
        [
            torch.cuda.max_memory_allocated(index) / 2**20
            for index in range(torch.cuda.device_count())
        ]
        if arguments.backend == "transformers" and torch.cuda.is_available()
        else None  # vLLM pre-allocates gpu_memory_utilization of each GPU
    )
    valid_fraction = float(np.mean([answer["valid_json"] for answer in answers]))
    seconds = np.array(timed_seconds_per_image)
    summary = {
        "run_name": run_name,
        "model_name": arguments.model_name,
        "backend": arguments.backend,
        "quantization": quantization,
        "batch_size": arguments.batch_size,
        "max_pixels": arguments.max_pixels,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": prompt_sha256(),
        "gpus": gpu_names,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "image_count": len(answers),
        "valid_json_fraction": valid_fraction,
        # S3 gate counts broken JSON / schema; consistency = parsable but self-contradictory
        "parsable_json_fraction": float(
            np.mean([answer["error_kind"] not in ("no_json", "schema") for answer in answers])
        ),
        "invalid_by_kind": {
            kind: sum(answer["error_kind"] == kind for answer in answers)
            for kind in ("no_json", "schema", "consistency")
        },
        "seconds_per_image_mean": float(seconds.mean()),
        "seconds_per_image_p50": float(np.percentile(seconds, 50)),
        "seconds_per_image_p95": float(np.percentile(seconds, 95)),
        "hours_for_10000_images": float(seconds.mean() * 10_000 / 3600),
        "model_load_seconds": load_seconds,
        "peak_memory_megabytes_per_gpu": peak_memory_megabytes,
        "input_tokens_mean": float(np.mean([answer["input_tokens"] for answer in answers])),
        "output_tokens_max": int(max(answer["output_tokens"] for answer in answers)),
        "truncated_answers": sum(
            answer["output_tokens"] >= arguments.max_new_tokens for answer in answers
        ),
        "reference_comparison": compare_with_reference(answers, samples),
    }
    try:
        import transformers

        summary["transformers"] = transformers.__version__
        import vllm

        summary["vllm"] = vllm.__version__
    except ImportError:
        pass
    (destination / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(f"wrote {destination.as_posix()}/answers.jsonl + summary.json")


if __name__ == "__main__":
    main()
