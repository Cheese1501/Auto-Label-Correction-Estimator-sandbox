"""LoRA fine-tuning and scoring of a vision-language judge (retake proposal 2(c)).

The judge sees the image with the shown pre-label boxes drawn and numbered (`render_overlay`)
plus the text prompt of `alce.judges.vlm_judge_data`, never ground truth. Training teaches the
six-line answer. Scoring does not sample text: it reads the probabilities of the first three
answer values by teacher forcing every yes / no branch, so

    p_significant_error = P(yes)
    p_person_missed     = sum over s of P(s) P(yes | s)
    p_effort_<level>    = sum over s, p of P(s) P(p | s) P(level | s, p)

are exact marginals under the model. torch, transformers, peft and bitsandbytes are imported
inside functions (not installed in CI).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alce.judges.decision_training import _save_adapter, batched_indices, learning_rate_factor

YES_NO_VALUES = ("yes", "no")
EFFORT_VALUES = ("low", "medium", "high")
SIGNIFICANT_ERROR_KEY = "significant_error:"
PERSON_MISSED_KEY = "person_missed:"
EFFORT_KEY = "effort:"
END_OF_TURN = "<|im_end|>"
SCORE_COLUMNS = [
    "sample_id",
    "image_id",
    "p_significant_error",
    "p_person_missed",
    "p_effort_low",
    "p_effort_medium",
    "p_effort_high",
    "effort_score",
]


@dataclass(frozen=True)
class VisionJudgeSettings:
    repository: str
    image_maximum_side: int = 640
    model_dtype: str = "bfloat16"
    load_in_4bit: bool = False
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: str = (
        r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    )
    learning_rate: float = 1.0e-4
    epochs: float = 1.0
    gradient_accumulation: int = 8
    warmup_ratio: float = 0.03
    seed: int = 13
    gradient_checkpointing: bool = True
    save_every_steps: int = 50
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_configuration(
        cls, configuration: Mapping[str, Any], **overrides: Any
    ) -> VisionJudgeSettings:
        model = dict(configuration.get("model", {}))
        lora = dict(configuration.get("lora", {}))
        training = dict(configuration.get("training", {}))
        values = {
            "repository": str(model["repository"]),
            "image_maximum_side": int(model.get("image_maximum_side", 640)),
            "model_dtype": str(model.get("dtype", "bfloat16")),
            "load_in_4bit": bool(model.get("load_in_4bit", False)),
            "lora_rank": int(lora.get("rank", 16)),
            "lora_alpha": int(lora.get("alpha", 32)),
            "lora_dropout": float(lora.get("dropout", 0.05)),
            "lora_target_modules": str(lora.get("target_modules", cls.lora_target_modules)),
            "learning_rate": float(training.get("learning_rate", 1.0e-4)),
            "epochs": float(training.get("epochs", 1.0)),
            "gradient_accumulation": int(training.get("gradient_accumulation", 8)),
            "warmup_ratio": float(training.get("warmup_ratio", 0.03)),
            "seed": int(training.get("seed", 13)),
            "gradient_checkpointing": bool(training.get("gradient_checkpointing", True)),
            "save_every_steps": int(training.get("save_every_steps", 50)),
        }
        values.update({key: value for key, value in overrides.items() if value is not None})
        return cls(**values)


# --- pure helpers (tested without torch) ---------------------------------------------------------


def branch_answer(significant_error: str, person_missed: str) -> str:
    """Answer prefix of one scoring branch, ending right before the effort value."""
    return (
        f"{SIGNIFICANT_ERROR_KEY} {significant_error}\n"
        f"{PERSON_MISSED_KEY} {person_missed}\n"
        f"{EFFORT_KEY}"
    )


def scoring_branches() -> list[tuple[str, str]]:
    return [(first, second) for first in YES_NO_VALUES for second in YES_NO_VALUES]


def value_token_indices(answer: str, offsets: Sequence[tuple[int, int]]) -> dict[str, int]:
    """Index (within the answer tokens) of the first token after each key's colon; the effort
    key ends the answer, so its value index is len(offsets) (the next, unseen token)."""
    indices = {}
    for key in (SIGNIFICANT_ERROR_KEY, PERSON_MISSED_KEY, EFFORT_KEY):
        end_of_key = answer.index(key) + len(key)
        position = next(
            (index for index, (start, _) in enumerate(offsets) if start >= end_of_key),
            len(offsets),
        )
        indices[key] = position
    return indices


def marginal_scores(
    significant_error_yes: float,
    person_missed_yes_given: Mapping[str, float],
    effort_given: Mapping[tuple[str, str], Sequence[float]],
) -> dict[str, float]:
    """Exact marginals from branch probabilities (all two- or three-way, already normalized).

    `person_missed_yes_given[s]` = P(person_missed = yes | significant_error = s);
    `effort_given[(s, p)]` = P(low, medium, high | s, p)."""
    probability_of = {"yes": float(significant_error_yes), "no": 1.0 - float(significant_error_yes)}
    person_missed = sum(
        probability_of[s] * float(person_missed_yes_given[s]) for s in YES_NO_VALUES
    )
    effort = np.zeros(len(EFFORT_VALUES))
    for s in YES_NO_VALUES:
        for p in YES_NO_VALUES:
            weight_p = (
                person_missed_yes_given[s] if p == "yes" else 1.0 - person_missed_yes_given[s]
            )
            effort += probability_of[s] * weight_p * np.asarray(effort_given[(s, p)], float)
    return {
        "p_significant_error": float(significant_error_yes),
        "p_person_missed": float(person_missed),
        "p_effort_low": float(effort[0]),
        "p_effort_medium": float(effort[1]),
        "p_effort_high": float(effort[2]),
        # 0 / 0.5 / 1 on the three levels: a single ordered score for ranking
        "effort_score": float(0.5 * effort[1] + effort[2]),
    }


def select_training_samples(
    samples: pd.DataFrame, maximum_samples: int | None, seed: int
) -> pd.DataFrame:
    """All samples, or a seeded random subset (same seed = same subset, so runs resume)."""
    if maximum_samples is None or maximum_samples >= len(samples):
        return samples.reset_index(drop=True)
    return samples.sample(n=int(maximum_samples), random_state=int(seed)).reset_index(drop=True)


def overlay_image(image_path: str | Path, boxes_json: str, maximum_side: int):
    """The image with the shown boxes drawn and numbered in prompt order."""
    from PIL import Image

    from alce.judges.overlay import render_overlay

    boxes = json.loads(boxes_json)
    with Image.open(image_path) as image:
        return render_overlay(
            image, [box[:4] for box in boxes], [int(box[4]) for box in boxes], maximum_side
        )


# --- model -----------------------------------------------------------------------------------


def _torch_dtype(name: str):
    import torch

    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]


class VisionJudgeModel:
    """Image-text-to-text model with its processor, optionally with a LoRA adapter."""

    def __init__(
        self,
        settings: VisionJudgeSettings,
        device: str,
        adapter_directory: Path | None = None,
        trainable: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.settings = settings
        self.device = device
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(settings.repository)
        self.tokenizer = self.processor.tokenizer
        load_arguments: dict[str, Any] = {"dtype": _torch_dtype(settings.model_dtype)}
        if settings.load_in_4bit:
            from transformers import BitsAndBytesConfig

            load_arguments["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=_torch_dtype(settings.model_dtype),
            )
            load_arguments["device_map"] = {"": device}
        model = AutoModelForImageTextToText.from_pretrained(settings.repository, **load_arguments)
        if settings.load_in_4bit and trainable:
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=settings.gradient_checkpointing
            )
        if adapter_directory is not None or trainable:
            from peft import LoraConfig, PeftModel, get_peft_model

            if adapter_directory is not None:
                model = PeftModel.from_pretrained(
                    model, str(adapter_directory), is_trainable=trainable
                )
            else:
                model = get_peft_model(
                    model,
                    LoraConfig(
                        r=settings.lora_rank,
                        lora_alpha=settings.lora_alpha,
                        lora_dropout=settings.lora_dropout,
                        target_modules=settings.lora_target_modules,
                    ),
                )
        if trainable and settings.gradient_checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            model.enable_input_require_grads()
        if not settings.load_in_4bit:
            model = model.to(device)
        self.model = model
        self.model.train(trainable)
        self.yes_no_token_ids = self._first_token_ids(YES_NO_VALUES)
        self.effort_token_ids = self._first_token_ids(EFFORT_VALUES)

    def _first_token_ids(self, values: Sequence[str]) -> list[int]:
        token_ids = [
            self.tokenizer(" " + value, add_special_tokens=False)["input_ids"][0]
            for value in values
        ]
        if len(set(token_ids)) != len(token_ids):
            raise ValueError(f"answer values {values} share a first token")
        return token_ids

    def prompt_text(self, prompt: str) -> str:
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
        ]
        return self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )

    def training_inputs(self, image, prompt: str, target: str) -> dict:
        """Inputs and labels for one sample: loss on the answer and the end-of-turn token."""
        prompt_text = self.prompt_text(prompt)
        answer = target + END_OF_TURN
        encoded = self.processor(text=[prompt_text + answer], images=[image], return_tensors="pt")
        answer_length = len(self.tokenizer(answer, add_special_tokens=False)["input_ids"])
        labels = encoded["input_ids"].clone()
        labels[:, : labels.shape[1] - answer_length] = -100
        encoded["labels"] = labels
        return {name: tensor.to(self.device) for name, tensor in encoded.items()}

    def score(self, image, prompt: str) -> dict[str, float]:
        """Branch marginals for one image (see the module docstring)."""
        torch = self.torch
        prompt_text = self.prompt_text(prompt)
        branches = scoring_branches()
        answers = [branch_answer(first, second) for first, second in branches]
        encoded = self.processor(
            text=[prompt_text + answer for answer in answers],
            images=[image] * len(answers),
            return_tensors="pt",
            padding=True,
        )
        if "attention_mask" in encoded and not bool(encoded["attention_mask"].all()):
            raise ValueError("scoring branches differ in length; answer values must be one token")
        encoded = {name: tensor.to(self.device) for name, tensor in encoded.items()}
        tokenized_answers = [
            self.tokenizer(answer, add_special_tokens=False, return_offsets_mapping=True)
            for answer in answers
        ]
        # only the answer positions are needed: full-vocabulary logits for the whole prompt
        # would take about 2 GB per image
        kept = max(len(tokenized["input_ids"]) for tokenized in tokenized_answers) + 1
        self.model.eval()
        with torch.inference_mode():
            logits = self.model(**encoded, logits_to_keep=kept).logits
        if logits.shape[1] != kept:
            raise ValueError(f"model returned {logits.shape[1]} positions, expected {kept}")
        rows = {}
        for row, (branch, answer, tokenized) in enumerate(
            zip(branches, answers, tokenized_answers, strict=True)
        ):
            answer_ids = tokenized["input_ids"]
            if encoded["input_ids"][row, -len(answer_ids) :].tolist() != answer_ids:
                raise ValueError("answer tokens do not line up with the encoded prompt")
            start = kept - len(answer_ids)
            indices = value_token_indices(answer, tokenized["offset_mapping"])
            rows[branch] = {
                key: torch.softmax(logits[row, start + index - 1, token_ids].float(), dim=-1)
                .cpu()
                .numpy()
                for key, index, token_ids in (
                    (SIGNIFICANT_ERROR_KEY, indices[SIGNIFICANT_ERROR_KEY], self.yes_no_token_ids),
                    (PERSON_MISSED_KEY, indices[PERSON_MISSED_KEY], self.yes_no_token_ids),
                    (EFFORT_KEY, indices[EFFORT_KEY], self.effort_token_ids),
                )
            }
        significant_error_yes = float(rows[("yes", "yes")][SIGNIFICANT_ERROR_KEY][0])
        person_missed_yes_given = {
            first: float(rows[(first, "yes")][PERSON_MISSED_KEY][0]) for first in YES_NO_VALUES
        }
        effort_given = {branch: rows[branch][EFFORT_KEY] for branch in branches}
        return marginal_scores(significant_error_yes, person_missed_yes_given, effort_given)


# --- training and scoring loops ----------------------------------------------------------------


def fine_tune_vision_judge(
    samples: pd.DataFrame,
    image_paths: Mapping[str, str],
    settings: VisionJudgeSettings,
    output_directory: Path,
    device: str,
    time_limit_seconds: float | None = None,
    log=print,
    resume: bool = False,
) -> dict:
    """LoRA training, batch 1 with gradient accumulation. Saves the adapter (with optimizer and
    step) every `save_every_steps` optimizer steps and at the end; `resume` continues from it
    (same samples and settings: the order is fixed by the seed)."""
    import torch

    torch.manual_seed(settings.seed)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    adapter_directory = output_directory / "adapter"
    saved_state = None
    if resume and (adapter_directory / "training_state.json").exists():
        saved_state = json.loads((adapter_directory / "training_state.json").read_text("utf-8"))
    judge = VisionJudgeModel(
        settings,
        device,
        adapter_directory=adapter_directory if saved_state else None,
        trainable=True,
    )
    model = judge.model
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=settings.learning_rate, weight_decay=0.0)
    if saved_state and (adapter_directory / "optimizer.pt").exists():
        optimizer.load_state_dict(
            torch.load(adapter_directory / "optimizer.pt", map_location="cpu")
        )
    count = len(samples)
    total_samples = math.ceil(count * settings.epochs)
    total_steps = math.ceil(total_samples / settings.gradient_accumulation)
    warmup_steps = int(total_steps * settings.warmup_ratio)
    step = int(saved_state["step"]) if saved_state else 0
    sample_number = step * settings.gradient_accumulation
    previous_minutes = float(saved_state.get("minutes", 0.0)) if saved_state else 0.0
    if saved_state:
        log(f"resuming at step {step}/{total_steps}")
    started = time.time()
    first_sample_number = sample_number
    running_loss: list[float] = []
    stopped_early = False
    model.train()

    def state_now() -> dict:
        return {
            "step": step,
            "total_steps": total_steps,
            "samples_seen": sample_number,
            "minutes": round(previous_minutes + (time.time() - started) / 60, 2),
            "loss_last_50": float(np.mean(running_loss[-50:])) if running_loss else None,
            "stopped_early": stopped_early,
            "settings": asdict(settings),
        }

    epoch = sample_number // count
    skip = sample_number - epoch * count
    while sample_number < total_samples and not stopped_early:
        order = [batch[0] for batch in batched_indices(count, 1, settings.seed + epoch)]
        for index in order[skip:]:
            if sample_number >= total_samples:
                break
            row = samples.iloc[index]
            image = overlay_image(
                image_paths[row["image_id"]], row["boxes_json"], settings.image_maximum_side
            )
            inputs = judge.training_inputs(image, row["prompt"], row["target"])
            loss = model(**inputs).loss
            (loss / settings.gradient_accumulation).backward()
            running_loss.append(float(loss.detach().float().cpu()))
            sample_number += 1
            if (
                sample_number % settings.gradient_accumulation == 0
                or sample_number == total_samples
            ):
                for group in optimizer.param_groups:
                    group["lr"] = settings.learning_rate * learning_rate_factor(
                        step, total_steps, warmup_steps
                    )
                torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                elapsed = time.time() - started
                if step % 10 == 0 or step == total_steps:
                    rate = (sample_number - first_sample_number) / max(elapsed, 1e-9)
                    log(
                        f"step {step}/{total_steps} loss {np.mean(running_loss[-50:]):.4f} "
                        f"{elapsed / 60:.1f} min, {rate:.2f} samples/s"
                    )
                if step % settings.save_every_steps == 0:
                    _save_adapter(model, adapter_directory, state_now(), optimizer)
                if time_limit_seconds is not None and elapsed > time_limit_seconds:
                    log(f"time limit reached after {step} steps")
                    stopped_early = True
                    break
        epoch += 1
        skip = 0
    state = state_now()
    _save_adapter(model, adapter_directory, state, optimizer)
    return state


def score_vision_judge(
    samples: pd.DataFrame,
    image_paths: Mapping[str, str],
    settings: VisionJudgeSettings,
    output_directory: Path,
    device: str,
    adapter_directory: Path | None = None,
    part_size: int = 100,
    time_limit_seconds: float | None = None,
    log=print,
) -> int:
    """Branch scores for every sample, written in parts (`part-<first sample>.parquet`, atomic);
    samples already in a part are skipped, so a stopped run continues. Returns rows written."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    done = set()
    for part in sorted(output_directory.glob("part-*.parquet")):
        done.update(pd.read_parquet(part, columns=["sample_id"])["sample_id"])
    remaining = samples[~samples["sample_id"].isin(done)].reset_index(drop=True)
    log(f"{len(done)} samples already scored, {len(remaining)} to go")
    if remaining.empty:
        return 0
    judge = VisionJudgeModel(settings, device, adapter_directory=adapter_directory)
    started = time.time()
    written = 0
    buffer: list[dict] = []

    def flush() -> None:
        nonlocal buffer
        if not buffer:
            return
        frame = pd.DataFrame(buffer, columns=SCORE_COLUMNS + ["seconds"])
        path = output_directory / f"part-{buffer[0]['sample_id'].replace('|', '_')}.parquet"
        temporary = path.with_suffix(".tmp")
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)
        buffer = []

    for row in remaining.itertuples(index=False):
        image_started = time.time()
        image = overlay_image(
            image_paths[row.image_id], row.boxes_json, settings.image_maximum_side
        )
        scores = judge.score(image, row.prompt)
        buffer.append(
            {
                "sample_id": row.sample_id,
                "image_id": row.image_id,
                **scores,
                "seconds": time.time() - image_started,
            }
        )
        written += 1
        if len(buffer) >= part_size:
            flush()
            elapsed = time.time() - started
            log(f"{written}/{len(remaining)} scored, {elapsed / written:.2f} s/image")
            if time_limit_seconds is not None and elapsed > time_limit_seconds:
                log("time limit reached")
                break
    flush()
    return written


def read_vision_judge_scores(directory: Path) -> pd.DataFrame:
    parts = sorted(Path(directory).glob("part-*.parquet"))
    if not parts:
        return pd.DataFrame(columns=SCORE_COLUMNS)
    return (
        pd.concat([pd.read_parquet(part) for part in parts], ignore_index=True)
        .drop_duplicates("sample_id", keep="last")
        .reset_index(drop=True)
    )
