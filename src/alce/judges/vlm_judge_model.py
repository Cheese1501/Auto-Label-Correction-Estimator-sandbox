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
    batch_size: int = 1
    gradient_accumulation: int = 8
    warmup_ratio: float = 0.03
    seed: int = 13
    gradient_checkpointing: bool = True
    save_every_steps: int = 50
    # >0 for a takeover worker: its learning rate continues the original worker's linear decay
    # as if this many steps had been done before (no warmup, a short ramp for the new optimizer).
    schedule_offset_steps: int = 0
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
            "batch_size": int(training.get("batch_size", 1)),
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

    def training_inputs(
        self, images: Sequence, prompts: Sequence[str], targets: Sequence[str]
    ) -> tuple[dict, Any]:
        """Inputs and labels for a batch. Left padding puts every answer at the end, so only the
        last positions need logits (`answer_loss`); prompt and padding labels are -100. Returns
        (inputs, labels of the kept positions)."""
        answers = [target + END_OF_TURN for target in targets]
        texts = [
            self.prompt_text(prompt) + answer
            for prompt, answer in zip(prompts, answers, strict=True)
        ]
        self.tokenizer.padding_side = "left"
        encoded = self.processor(text=texts, images=list(images), return_tensors="pt", padding=True)
        answer_lengths = [
            len(self.tokenizer(answer, add_special_tokens=False)["input_ids"]) for answer in answers
        ]
        kept = max(answer_lengths) + 1
        labels = encoded["input_ids"][:, -kept:].clone()
        for row, answer_length in enumerate(answer_lengths):
            labels[row, : kept - answer_length] = -100
        inputs = {name: tensor.to(self.device) for name, tensor in encoded.items()}
        return inputs, labels.to(self.device)

    def answer_loss(self, inputs: dict, labels) -> Any:
        """Mean cross-entropy over answer tokens, from logits of the last positions only (full
        logits for every prompt position would take several GB per batch)."""
        torch = self.torch
        kept = labels.shape[1]
        logits = self.model(**inputs, logits_to_keep=kept).logits
        # the logit at kept position j predicts token j + 1
        return torch.nn.functional.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )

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


def shard_samples(
    samples: pd.DataFrame, worker_weights: Mapping[str, float], worker_name: str, seed: int
) -> pd.DataFrame:
    """This worker's share of the samples: a seeded shuffle cut into contiguous pieces in the
    order of `worker_weights` (sizes proportional to the weights). Same inputs, same shards."""
    if worker_name not in worker_weights:
        raise KeyError(f"worker {worker_name!r} is not in {sorted(worker_weights)}")
    order = np.random.default_rng(int(seed)).permutation(len(samples))
    weights = np.asarray([float(weight) for weight in worker_weights.values()])
    if (weights <= 0).any():
        raise ValueError("worker weights must be positive")
    bounds = np.round(np.cumsum(weights) / weights.sum() * len(samples)).astype(int)
    starts = np.concatenate([[0], bounds[:-1]])
    position = list(worker_weights).index(worker_name)
    chosen = order[starts[position] : bounds[position]]
    return samples.iloc[np.sort(chosen)].reset_index(drop=True)


def parse_worker_weights(text: str) -> dict[str, float]:
    """'air:0.4,pro:0.4,zephyrus:0.2' -> {'air': 0.4, ...} (order kept)."""
    weights: dict[str, float] = {}
    for item in text.split(","):
        if not item.strip():
            continue
        name, _, weight = item.partition(":")
        weights[name.strip()] = float(weight) if weight else 1.0
    if not weights:
        raise ValueError("no workers given")
    return weights


def average_adapter_states(
    states: Sequence[Mapping[str, Any]], weights: Sequence[float]
) -> dict[str, Any]:
    """Weighted average of LoRA state dicts (computed in float32, returned in float32)."""
    import torch

    if not states:
        raise ValueError("nothing to average")
    total = float(sum(weights))
    if total <= 0:
        weights = [1.0] * len(states)
        total = float(len(states))
    keys = set(states[0])
    for state in states[1:]:
        if set(state) != keys:
            raise ValueError("adapter states have different keys")
    return {
        key: sum(
            state[key].to(torch.float32) * (float(weight) / total)
            for state, weight in zip(states, weights, strict=True)
        )
        for key in states[0]
    }


ROUND_DIRECTORY_FORMAT = "round_{:05d}"
STOP_FILE = "stop_at_step"
TAKEOVER_RAMP_STEPS = 10


def read_stop_step(output_directory: Path) -> int | None:
    """Step at which a worker hands the rest of its share to another machine: the integer in
    `<output_directory>/stop_at_step`, written while it runs; None when there is no such file."""
    path = Path(output_directory) / STOP_FILE
    try:
        return int(path.read_text("utf-8").strip())
    except (FileNotFoundError, ValueError):
        return None


def step_learning_rate_factor(
    step: int, total_steps: int, warmup_steps: int, schedule_offset_steps: int = 0
) -> float:
    """Warmup then linear decay; with an offset, the decay of the worker being taken over, with
    a ramp over the first TAKEOVER_RAMP_STEPS steps for the fresh optimizer moments."""
    if schedule_offset_steps <= 0:
        return learning_rate_factor(step, total_steps, warmup_steps)
    continued = learning_rate_factor(
        step + schedule_offset_steps, total_steps + schedule_offset_steps, 0
    )
    return continued * min(1.0, (step + 1) / TAKEOVER_RAMP_STEPS)


def parse_takeover(text: str) -> dict[str, int]:
    """'air:1480,zephyrus:1040' -> {'air': 1480, 'zephyrus': 1040} (worker: step it stops at)."""
    takeover: dict[str, int] = {}
    for item in text.split(","):
        if not item.strip():
            continue
        name, _, step = item.partition(":")
        takeover[name.strip()] = int(step)
    return takeover


def remaining_shard_samples(
    samples: pd.DataFrame,
    worker_weights: Mapping[str, float],
    worker_name: str,
    stop_step: int,
    settings: VisionJudgeSettings,
) -> tuple[pd.DataFrame, int]:
    """The samples a worker would have trained after `stop_step` (one epoch, its seeded order),
    and the size of its share. Another machine trains them when the worker stops early."""
    if settings.epochs != 1.0:
        raise ValueError("takeover needs epochs = 1")
    shard = shard_samples(samples, worker_weights, worker_name, settings.seed)
    batches = batched_indices(len(shard), max(1, int(settings.batch_size)), settings.seed)
    done_batches = int(stop_step) * settings.gradient_accumulation
    rows = [index for batch in batches[done_batches:] for index in batch]
    return shard.iloc[rows].reset_index(drop=True), len(shard)


MERGED_FILE = "merged.safetensors"
FINAL_MERGED_FILE = "final_merged.safetensors"


def latest_merged_round(sync_directory: Path) -> int | None:
    rounds = sorted(Path(sync_directory).glob("round_*/" + MERGED_FILE))
    if not rounds:
        return None
    return int(rounds[-1].parent.name.split("_")[1])


class RoundSynchronizer:
    """Local SGD across machines through files: every `round_minutes` of training a worker writes
    its LoRA weights to `<sync>/round_k/worker_<name>.safetensors` (with a json of samples and
    steps), then waits for `<sync>/round_k/merged.safetensors` (written by `merge_rounds` on the
    coordinator; files are moved between machines by a separate transport loop) and loads it.
    Optimizer moments stay local."""

    def __init__(
        self,
        sync_directory: Path,
        worker_name: str,
        round_minutes: float,
        poll_seconds: float = 10.0,
        maximum_wait_minutes: float = 60.0,
        log=print,
    ) -> None:
        self.sync_directory = Path(sync_directory)
        self.sync_directory.mkdir(parents=True, exist_ok=True)
        self.worker_name = worker_name
        self.round_seconds = float(round_minutes) * 60
        self.poll_seconds = float(poll_seconds)
        self.maximum_wait_seconds = float(maximum_wait_minutes) * 60
        self.log = log
        self.round_index = 0
        self.round_started = time.time()
        self.samples_in_round = 0
        self.steps_in_round = 0

    def _peft_functions(self):
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        return get_peft_model_state_dict, set_peft_model_state_dict

    def _load_merged(self, model, path: Path) -> None:
        from safetensors.torch import load_file

        _, set_state = self._peft_functions()
        set_state(model, load_file(str(path)))

    def start(self, model) -> None:
        """Join at the round after the latest merged one, starting from its weights."""
        latest = latest_merged_round(self.sync_directory)
        if latest is not None:
            path = self.sync_directory / ROUND_DIRECTORY_FORMAT.format(latest) / MERGED_FILE
            self._load_merged(model, path)
            self.round_index = latest + 1
            self.log(f"joined at round {self.round_index} from merged round {latest}")
        marker = self.sync_directory / f"started_{self.worker_name}.json"
        marker.write_text(
            json.dumps({"worker": self.worker_name, "start_round": self.round_index}), "utf-8"
        )
        self.round_started = time.time()

    def record(self, samples: int) -> None:
        self.samples_in_round += samples

    def after_step(self, model, finished: bool = False) -> bool:
        """Call after every optimizer step; synchronizes when the round time is up or at the end.
        Returns True when merged weights were loaded (the caller saves a checkpoint then, so a
        restart resumes from the merge instead of replaying the round)."""
        self.steps_in_round += 1
        if not finished and time.time() - self.round_started < self.round_seconds:
            return False
        self.submit(model, finished)
        if finished:
            return False
        self.wait_and_load(model)
        return True

    def submit(self, model, finished: bool) -> None:
        from safetensors.torch import save_file

        get_state, _ = self._peft_functions()
        round_directory = self.sync_directory / ROUND_DIRECTORY_FORMAT.format(self.round_index)
        round_directory.mkdir(parents=True, exist_ok=True)
        state = {
            key: value.detach().to("cpu").contiguous() for key, value in get_state(model).items()
        }
        weights_path = round_directory / f"worker_{self.worker_name}.safetensors"
        temporary = weights_path.with_name(weights_path.name + ".tmp")
        save_file(state, str(temporary))
        temporary.replace(weights_path)
        information = {
            "worker": self.worker_name,
            "round": self.round_index,
            "samples": self.samples_in_round,
            "steps": self.steps_in_round,
            "finished": bool(finished),
            "seconds": round(time.time() - self.round_started, 1),
        }
        information_path = round_directory / f"worker_{self.worker_name}.json"
        information_path.write_text(json.dumps(information), "utf-8")
        self.log(
            f"round {self.round_index}: submitted {self.samples_in_round} samples, "
            f"{self.steps_in_round} steps" + (" (finished)" if finished else "")
        )

    def wait_and_load(self, model) -> None:
        merged = self.sync_directory / ROUND_DIRECTORY_FORMAT.format(self.round_index) / MERGED_FILE
        waited = 0.0
        while not merged.exists():
            if waited > self.maximum_wait_seconds:
                self.log(f"round {self.round_index}: no merged weights, continuing alone")
                break
            time.sleep(self.poll_seconds)
            waited += self.poll_seconds
        if merged.exists():
            self._load_merged(model, merged)
            self.log(f"round {self.round_index}: loaded merged weights after {waited:.0f} s")
        self.round_index += 1
        self.round_started = time.time()
        self.samples_in_round = 0
        self.steps_in_round = 0


MERGED_INFORMATION_FILE = "merged.json"


def _round_submissions(round_directory: Path) -> dict[str, dict]:
    """Workers whose weights and json are both in a round directory: name -> json."""
    submissions = {}
    for information_path in round_directory.glob("worker_*.json"):
        worker = information_path.stem.removeprefix("worker_")
        if (round_directory / f"worker_{worker}.safetensors").exists():
            submissions[worker] = json.loads(information_path.read_text("utf-8"))
    return submissions


def merge_rounds(
    sync_directory: Path,
    expected_workers: Sequence[str],
    poll_seconds: float = 10.0,
    straggler_minutes: float = 15.0,
    log=print,
) -> None:
    """Coordinator loop: for each round, wait for the workers that have started and not finished,
    average what arrived (weighted by samples) and write `merged.safetensors` (and `merged.json`,
    the submissions it used). Ends when every expected worker has finished; then writes
    `final_merged.safetensors`.

    A worker that has not submitted `straggler_minutes` after the first arrival is left out of
    the round, but only while some worker that did arrive is waiting for the merge; when every
    arrival is a last submission (finished), nobody is blocked, so the merge waits for all
    started workers. A submission that lands in a round already merged (a straggler, or a
    worker that joined late) is averaged into the next merge instead of being lost; its
    `finished` flag counts as soon as it is seen."""
    from safetensors.torch import load_file, save_file

    sync_directory = Path(sync_directory)
    sync_directory.mkdir(parents=True, exist_ok=True)
    finished: set[str] = set()
    used: set[tuple[int, str]] = set()
    round_index = (latest_merged_round(sync_directory) or -1) + 1
    for previous in range(round_index):
        previous_directory = sync_directory / ROUND_DIRECTORY_FORMAT.format(previous)
        submissions = _round_submissions(previous_directory)
        information_path = previous_directory / MERGED_INFORMATION_FILE
        if information_path.exists():
            merged_from = json.loads(information_path.read_text("utf-8"))["workers"]
        else:
            # merged before merged.json existed: assume it used everything present
            merged_from = list(submissions)
        used.update((previous, worker) for worker in merged_from)
        for worker in merged_from:
            if submissions.get(worker, {}).get("finished"):
                finished.add(worker)

    def late_submissions() -> list[tuple[int, str, dict]]:
        late = []
        for previous in range(round_index):
            previous_directory = sync_directory / ROUND_DIRECTORY_FORMAT.format(previous)
            for worker, information in _round_submissions(previous_directory).items():
                if (previous, worker) not in used:
                    late.append((previous, worker, information))
        return late

    last_state = None
    while set(expected_workers) - finished:
        round_directory = sync_directory / ROUND_DIRECTORY_FORMAT.format(round_index)
        first_arrival = None
        logged_waiting = False
        while True:
            late = late_submissions()
            late_finished = {
                worker for _, worker, information in late if information.get("finished")
            }
            started = {}
            for marker in sync_directory.glob("started_*.json"):
                information = json.loads(marker.read_text("utf-8"))
                started[information["worker"]] = int(information["start_round"])
            active = {
                worker
                for worker, start_round in started.items()
                if start_round <= round_index
                and worker not in finished
                and worker not in late_finished
            }
            arrivals = _round_submissions(round_directory)
            arrived = set(arrivals)
            if arrived and first_arrival is None:
                first_arrival = time.time()
            if (arrived or late) and active <= arrived:
                break
            someone_waiting = any(not arrivals[worker].get("finished") for worker in arrived)
            overdue = (
                first_arrival is not None and time.time() - first_arrival > straggler_minutes * 60
            )
            if overdue and someone_waiting:
                log(f"round {round_index}: merging without {sorted(active - arrived)}")
                break
            if overdue and not logged_waiting:
                log(
                    f"round {round_index}: every arrival has finished; "
                    f"waiting for {sorted(active - arrived)}"
                )
                logged_waiting = True
            time.sleep(poll_seconds)
        contributions = [(round_index, worker, arrivals[worker]) for worker in sorted(arrived)]
        contributions += late
        states, weights = [], []
        for source_round, worker, information in contributions:
            source_directory = sync_directory / ROUND_DIRECTORY_FORMAT.format(source_round)
            states.append(load_file(str(source_directory / f"worker_{worker}.safetensors")))
            weights.append(float(information["samples"]))
            used.add((source_round, worker))
            if information.get("finished"):
                finished.add(worker)
        last_state = average_adapter_states(states, weights)
        round_directory.mkdir(parents=True, exist_ok=True)
        (round_directory / MERGED_INFORMATION_FILE).write_text(
            json.dumps(
                {
                    "workers": sorted(arrived),
                    "late": [[source_round, worker] for source_round, worker, _ in late],
                    "samples": int(sum(weights)),
                }
            ),
            "utf-8",
        )
        temporary = round_directory / (MERGED_FILE + ".tmp")
        save_file(last_state, str(temporary))
        temporary.replace(round_directory / MERGED_FILE)
        late_text = (
            f" + late {[f'{worker}@{source_round}' for source_round, worker, _ in late]}"
            if late
            else ""
        )
        log(
            f"round {round_index}: merged {sorted(arrived)}{late_text} "
            f"({int(sum(weights))} samples); finished {sorted(finished)}"
        )
        round_index += 1
    if last_state is not None:
        save_file(last_state, str(sync_directory / FINAL_MERGED_FILE))
        log("all workers finished; final weights written")


def fine_tune_vision_judge(
    samples: pd.DataFrame,
    image_paths: Mapping[str, str],
    settings: VisionJudgeSettings,
    output_directory: Path,
    device: str,
    time_limit_seconds: float | None = None,
    log=print,
    resume: bool = False,
    synchronizer: RoundSynchronizer | None = None,
) -> dict:
    """LoRA training: `batch_size` samples per forward pass, `gradient_accumulation` passes per
    optimizer step. Saves the adapter (with optimizer and position) every `save_every_steps`
    steps and at the end; `resume` continues from it (same samples and settings: the order is
    fixed by the seed). With a `synchronizer`, weights are averaged with other machines."""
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
    if synchronizer is not None:
        synchronizer.start(model)
    count = len(samples)
    batch_size = max(1, int(settings.batch_size))
    total_samples = math.ceil(count * settings.epochs)
    total_batches = math.ceil(total_samples / batch_size)
    total_steps = math.ceil(total_batches / settings.gradient_accumulation)
    warmup_steps = int(total_steps * settings.warmup_ratio)
    step = int(saved_state["step"]) if saved_state else 0
    batch_number = step * settings.gradient_accumulation
    previous_minutes = float(saved_state.get("minutes", 0.0)) if saved_state else 0.0
    if saved_state:
        log(f"resuming at step {step}/{total_steps}")
    started = time.time()
    first_batch_number = batch_number
    running_loss: list[float] = []
    stopped_early = False
    handed_over = False
    model.train()

    def state_now() -> dict:
        return {
            "step": step,
            "total_steps": total_steps,
            "samples_seen": min(batch_number * batch_size, total_samples),
            "minutes": round(previous_minutes + (time.time() - started) / 60, 2),
            "loss_last_50": float(np.mean(running_loss[-50:])) if running_loss else None,
            "stopped_early": stopped_early,
            "handed_over": handed_over,
            "settings": asdict(settings),
        }

    batches_per_epoch = math.ceil(count / batch_size)
    epoch = batch_number // batches_per_epoch
    skip = batch_number - epoch * batches_per_epoch
    while batch_number < total_batches and not stopped_early and not handed_over:
        for batch in batched_indices(count, batch_size, settings.seed + epoch)[skip:]:
            if batch_number >= total_batches:
                break
            rows = samples.iloc[batch]
            images = [
                overlay_image(image_paths[image_id], boxes_json, settings.image_maximum_side)
                for image_id, boxes_json in zip(rows["image_id"], rows["boxes_json"], strict=True)
            ]
            inputs, labels = judge.training_inputs(
                images, rows["prompt"].tolist(), rows["target"].tolist()
            )
            loss = judge.answer_loss(inputs, labels)
            (loss / settings.gradient_accumulation).backward()
            running_loss.append(float(loss.detach().float().cpu()))
            batch_number += 1
            if synchronizer is not None:
                synchronizer.record(len(batch))
            last_batch = batch_number == total_batches
            if batch_number % settings.gradient_accumulation == 0 or last_batch:
                for group in optimizer.param_groups:
                    group["lr"] = settings.learning_rate * step_learning_rate_factor(
                        step, total_steps, warmup_steps, settings.schedule_offset_steps
                    )
                torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if str(device).startswith("mps"):
                    # Variable sequence lengths fragment the MPS cache: without this the
                    # process grows to about 20 GB on a 16 GB Mac and swaps.
                    torch.mps.empty_cache()
                step += 1
                stop_step = read_stop_step(output_directory)
                handing_over = not last_batch and stop_step is not None and step >= stop_step
                elapsed = time.time() - started
                if step % 10 == 0 or step == total_steps:
                    rate = (batch_number - first_batch_number) * batch_size / max(elapsed, 1e-9)
                    log(
                        f"step {step}/{total_steps} loss {np.mean(running_loss[-50:]):.4f} "
                        f"{elapsed / 60:.1f} min, {rate:.2f} samples/s"
                    )
                synchronized = synchronizer is not None and synchronizer.after_step(
                    model, finished=last_batch or handing_over
                )
                if synchronized or step % settings.save_every_steps == 0:
                    _save_adapter(model, adapter_directory, state_now(), optimizer)
                if handing_over:
                    log(f"stopping at step {step}: the rest of this share goes to another machine")
                    handed_over = True
                    break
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
