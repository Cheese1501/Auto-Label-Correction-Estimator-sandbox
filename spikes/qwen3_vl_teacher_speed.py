"""Spike S3: Qwen3-VL as VLM teacher - seconds per image, % valid JSON, VRAM (PROJECT_PLAN §4).

Prompt v4: one plain BDD photo -> occlusion level, scene difficulty, lighting. The images
and labels come from `bdd_images` / `bdd_labels` of configs/paths.yaml (on Kaggle: attach
the solesensei/solesensei_bdd100k dataset). Images are drawn evenly from the BDD
`timeofday` groups (daytime, night, dawn/dusk) so the lighting answer can be checked.

    python spikes/qwen3_vl_teacher_speed.py [--image-count 60] [--seed 0] \
        [--model-name Qwen/Qwen3-VL-8B-Instruct] [--backend transformers|vllm] \
        [--quantization 4bit|none] [--batch-size 4] [--max-pixels 921600]

Backends
- transformers: bitsandbytes 4-bit NF4 (default) on one GPU, greedy decoding.
- vllm: fp16 weights, tensor parallel over all visible GPUs (Kaggle T4 x2), greedy decoding
  constrained to the verdict JSON schema.
T4 has no bfloat16: everything runs in float16.

The answers are compared with what BDD already records (`compare_with_bdd`): lighting vs the
image's `timeofday`, occlusion vs the share of GT boxes flagged occluded, difficulty vs the
number of GT boxes. Writes <outputs>/spikes/s3_qwen3_vl/<run name>/answers.jsonl +
summary.json and prints the summary. The first batch is a warm-up, left out of the timing.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from alce import configuration
from alce.data.bdd_labels import BDDImage, load_bdd_labels
from alce.vlm.prompt import (
    CONTEXT_ATTRIBUTE_VALUES,
    PROMPT_VERSION,
    build_chat_messages,
    parse_verdict,
    prompt_sha256,
)
from alce.vlm.teacher_backends import load_teacher_backend

DEFAULT_MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_MAX_PIXELS = 1280 * 720  # BDD images unchanged; lower it to trade accuracy for speed
MINIMUM_SHORT_SIDE_PIXELS = 10  # objects below this are ignored (guideline, I6)
TIME_OF_DAY_GROUPS = ("daytime", "night", "dawn/dusk")  # BDD timeofday values used


@dataclass
class Sample:
    image_id: str
    photo_path: Path
    time_of_day: str
    object_count: int  # GT boxes of at least 10 px
    occluded_fraction: float  # share of those flagged occluded by BDD


def describe_image(image: BDDImage, images_directory: Path) -> Sample:
    kept = [
        box
        for box in image.boxes
        if min(box.x2 - box.x1, box.y2 - box.y1) >= MINIMUM_SHORT_SIDE_PIXELS
    ]
    return Sample(
        image_id=image.image_id,
        photo_path=images_directory / image.file_name,
        time_of_day=image.time_of_day,
        object_count=len(kept),
        occluded_fraction=float(np.mean([box.occluded for box in kept])) if kept else 0.0,
    )


def choose_images(images: list[BDDImage], image_count: int, seed: int) -> list[BDDImage]:
    """Same number of images from each timeofday group (fewer if a group is small)."""
    random_generator = np.random.default_rng(seed)
    groups: dict[str, list[BDDImage]] = defaultdict(list)
    for image in sorted(images, key=lambda image: image.image_id):
        if image.time_of_day in TIME_OF_DAY_GROUPS:
            groups[image.time_of_day].append(image)
    per_group = max(1, image_count // max(1, len(groups)))
    chosen = []
    for name in sorted(groups):
        members = groups[name]
        picked = random_generator.choice(len(members), min(per_group, len(members)), replace=False)
        chosen.extend(members[index] for index in sorted(picked))
    return chosen


def _spearman(first: list[float], second: list[float]) -> float:
    if len(first) < 3 or len(set(first)) < 2 or len(set(second)) < 2:
        return float("nan")
    return float(spearmanr(first, second).statistic)


def compare_with_bdd(answers: list[dict], samples: list[Sample]) -> dict:
    """Teacher answers vs BDD metadata (indicative on ~60 images; full check in P2-T4)."""
    sample_by_id = {sample.image_id: sample for sample in samples}
    valid = [answer for answer in answers if answer["valid_json"]]
    lighting_by_time_of_day: dict[str, Counter] = defaultdict(Counter)
    answer_counts: Counter = Counter()
    occlusion_ranks, occluded_fractions = [], []
    difficulty_ranks, object_counts = [], []
    occluded_by_level: dict[str, list[float]] = defaultdict(list)
    objects_by_level: dict[str, list[int]] = defaultdict(list)
    occlusion_values = CONTEXT_ATTRIBUTE_VALUES["occlusion_level"]
    difficulty_values = CONTEXT_ATTRIBUTE_VALUES["scene_difficulty"]
    for answer in valid:
        sample, verdict = sample_by_id[answer["image_id"]], answer["verdict"]
        for name, value in verdict.items():
            answer_counts[f"{name}={value}"] += 1
        lighting_by_time_of_day[sample.time_of_day][verdict["lighting"]] += 1
        occlusion_ranks.append(occlusion_values.index(verdict["occlusion_level"]))
        occluded_fractions.append(sample.occluded_fraction)
        occluded_by_level[verdict["occlusion_level"]].append(sample.occluded_fraction)
        difficulty_ranks.append(difficulty_values.index(verdict["scene_difficulty"]))
        object_counts.append(sample.object_count)
        objects_by_level[verdict["scene_difficulty"]].append(sample.object_count)
    night = lighting_by_time_of_day.get("night", Counter())
    daytime = lighting_by_time_of_day.get("daytime", Counter())
    return {
        "answer_counts": dict(sorted(answer_counts.items())),
        "lighting_by_bdd_time_of_day": {
            time_of_day: dict(sorted(counts.items()))
            for time_of_day, counts in sorted(lighting_by_time_of_day.items())
        },
        "night_answered_dark_fraction": night["dark"] / sum(night.values()) if night else None,
        "daytime_answered_dark_fraction": (
            daytime["dark"] / sum(daytime.values()) if daytime else None
        ),
        "occlusion_spearman_vs_occluded_fraction": _spearman(occlusion_ranks, occluded_fractions),
        "mean_occluded_fraction_by_level": {
            level: float(np.mean(values)) for level, values in sorted(occluded_by_level.items())
        },
        "difficulty_spearman_vs_object_count": _spearman(difficulty_ranks, object_counts),
        "mean_object_count_by_level": {
            level: float(np.mean(values)) for level, values in sorted(objects_by_level.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--quantization", choices=["4bit", "none"], default="4bit")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--run-name", default="")
    arguments = parser.parse_args()

    images_directory = configuration.resolve_path("bdd_images")
    labelled = [
        image
        for image in load_bdd_labels(configuration.resolve_path("bdd_labels"))
        if (images_directory / image.file_name).is_file()
    ]
    if not labelled:
        raise SystemExit(f"no labelled BDD images in {images_directory} (attach the BDD dataset)")
    samples = [
        describe_image(image, images_directory)
        for image in choose_images(labelled, arguments.image_count, arguments.seed)
    ]
    quantization = arguments.quantization if arguments.backend == "transformers" else "none"
    run_name = arguments.run_name or (
        f"{arguments.model_name.split('/')[-1]}_{arguments.backend}_{quantization}"
        f"_batch{arguments.batch_size}_pixels{arguments.max_pixels}_prompt{PROMPT_VERSION}"
    )
    destination = configuration.resolve_path("outputs") / "spikes" / "s3_qwen3_vl" / run_name
    destination.mkdir(parents=True, exist_ok=True)
    gpu_names = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    time_of_day_counts = Counter(sample.time_of_day for sample in samples)
    print(f"{len(samples)} images {dict(time_of_day_counts)}; GPUs {gpu_names}; run {run_name}")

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
        conversations = [build_chat_messages(str(sample.photo_path)) for sample in batch]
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
            parsed = parse_verdict(generation.text)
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
                    "bdd_time_of_day": sample.time_of_day,
                    "bdd_object_count": sample.object_count,
                    "bdd_occluded_fraction": sample.occluded_fraction,
                    "seconds": seconds_per_image,
                    "input_tokens": generation.input_token_count,
                    "output_tokens": generation.output_token_count,
                    "raw_text": generation.text,
                }
            )
            print(
                f"{sample.image_id} ({sample.time_of_day}, {sample.object_count} objects)  "
                f"{seconds_per_image:6.1f} s  out {generation.output_token_count:>3} tokens  "
                f"{parsed.verdict if parsed.valid_json else 'INVALID: ' + str(parsed.error)}"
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
        "images_per_time_of_day": dict(sorted(time_of_day_counts.items())),
        "valid_json_fraction": float(np.mean([answer["valid_json"] for answer in answers])),
        "invalid_by_kind": {
            kind: sum(answer["error_kind"] == kind for answer in answers)
            for kind in ("no_json", "schema")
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
        "comparison_with_bdd": compare_with_bdd(answers, samples),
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
