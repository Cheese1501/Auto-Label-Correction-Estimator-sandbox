"""LoRA fine-tuning and scoring of openjev as a Jev-style decision scorer ("D-LLM").

The premise is the text state card of an image (`alce.judges.state_card`), the hypothesis a
decision statement (`alce.judges.decision_dataset.DECISION_HYPOTHESES`). The model is the
openjev NLI cross-encoder (labels 0 = contradiction, 1 = entailment, 2 = neutral); LoRA adapters
are trained on `estimator_train` pairs only. torch, transformers and peft are imported inside
functions (they are not installed in CI).
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_NLI_TEMPLATE = "Premise: {premise}\nHypothesis: {hypothesis}"
LORA_TARGET_MODULES = "all-linear"


@dataclass(frozen=True)
class DecisionTrainingSettings:
    repository: str
    checkpoint: str
    maximum_length: int = 512
    learning_rate: float = 2.0e-4
    epochs: float = 1.0
    batch_size: int = 16
    gradient_accumulation: int = 2
    warmup_ratio: float = 0.05
    seed: int = 13
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    model_dtype: str = "float32"
    gradient_checkpointing: bool = False
    save_every_steps: int = 200
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_configuration(
        cls, configuration: dict, checkpoint: str, **overrides: Any
    ) -> DecisionTrainingSettings:
        training = dict(configuration.get("training", {}))
        lora = dict(configuration.get("lora", {}))
        values = {
            "repository": configuration["repository"],
            "checkpoint": checkpoint,
            "maximum_length": int(configuration.get("maximum_length", 512)),
            "learning_rate": float(training.get("learning_rate", 2.0e-4)),
            "epochs": float(training.get("epochs", 1.0)),
            "batch_size": int(training.get("batch_size", 16)),
            "gradient_accumulation": int(training.get("gradient_accumulation", 2)),
            "warmup_ratio": float(training.get("warmup_ratio", 0.05)),
            "seed": int(training.get("seed", 13)),
            "model_dtype": str(training.get("model_dtype", "float32")),
            "gradient_checkpointing": bool(training.get("gradient_checkpointing", False)),
            "save_every_steps": int(training.get("save_every_steps", 200)),
            "lora_rank": int(lora.get("rank", 16)),
            "lora_alpha": int(lora.get("alpha", 32)),
            "lora_dropout": float(lora.get("dropout", 0.05)),
        }
        values.update({key: value for key, value in overrides.items() if value is not None})
        return cls(**values)


def learning_rate_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    """Linear warmup, then linear decay to zero."""
    if total_steps <= 0:
        return 0.0
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    remaining = max(total_steps - warmup_steps, 1)
    return max(0.0, 1.0 - (step - warmup_steps) / remaining)


def batched_indices(count: int, batch_size: int, seed: int | None) -> list[list[int]]:
    """Row indices in batches; shuffled when a seed is given."""
    order = list(range(count))
    if seed is not None:
        random.Random(seed).shuffle(order)
    return [order[start : start + batch_size] for start in range(0, count, batch_size)]


def _torch_dtype(name: str):
    import torch

    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]


class DecisionModel:
    """openjev sequence classifier, optionally with a LoRA adapter."""

    def __init__(
        self,
        settings: DecisionTrainingSettings,
        device: str,
        adapter_directory: Path | None = None,
        trainable: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.settings = settings
        self.device = device
        tokenizer = AutoTokenizer.from_pretrained(
            settings.repository, subfolder=settings.checkpoint
        )
        tokenizer.padding_side = "right"  # as in the author's training and evaluation code
        model = AutoModelForSequenceClassification.from_pretrained(
            settings.repository,
            subfolder=settings.checkpoint,
            dtype=_torch_dtype(settings.model_dtype),
        )
        model.config.get_text_config().pad_token_id = tokenizer.pad_token_id
        model.config.pad_token_id = tokenizer.pad_token_id
        self.template = str(getattr(model.config, "nli_template", None) or DEFAULT_NLI_TEMPLATE)
        if adapter_directory is not None or trainable:
            from peft import LoraConfig, PeftModel, TaskType, get_peft_model

            if adapter_directory is not None:
                model = PeftModel.from_pretrained(
                    model, str(adapter_directory), is_trainable=trainable
                )
            else:
                model = get_peft_model(
                    model,
                    LoraConfig(
                        task_type=TaskType.SEQ_CLS,
                        r=settings.lora_rank,
                        lora_alpha=settings.lora_alpha,
                        lora_dropout=settings.lora_dropout,
                        target_modules=LORA_TARGET_MODULES,
                    ),
                )
        if trainable and settings.gradient_checkpointing:
            # Non-reentrant checkpointing works with frozen base weights; LoRA inputs need grads.
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            model.enable_input_require_grads()
        self.model = model.to(device)
        self.model.train(trainable)
        self.tokenizer = tokenizer
        self.torch = torch

    def encode(self, premises: Sequence[str], hypotheses: Sequence[str]):
        texts = [
            self.template.format(premise=premise.strip(), hypothesis=hypothesis.strip())
            for premise, hypothesis in zip(premises, hypotheses, strict=True)
        ]
        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.settings.maximum_length,
            add_special_tokens=False,
        )
        return {name: tensor.to(self.device) for name, tensor in encoded.items()}

    def probabilities(
        self, premises: Sequence[str], hypotheses: Sequence[str], batch_size: int = 32
    ) -> np.ndarray:
        """Softmax rows in label order (contradiction, entailment, neutral)."""
        torch = self.torch
        self.model.eval()
        rows = []
        with torch.inference_mode():
            for batch in batched_indices(len(premises), batch_size, seed=None):
                inputs = self.encode([premises[i] for i in batch], [hypotheses[i] for i in batch])
                logits = self.model(**inputs).logits.float()
                rows.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(rows) if rows else np.empty((0, 3))


def _save_adapter(model, directory: Path, state: dict, optimizer=None) -> None:
    """Atomic save: write to a temporary folder, then swap it in. With the optimizer state a
    stopped run can resume where it was."""
    import shutil

    import torch

    temporary = directory.with_name(directory.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    model.save_pretrained(str(temporary))
    if optimizer is not None:
        torch.save(optimizer.state_dict(), temporary / "optimizer.pt")
    (temporary / "training_state.json").write_text(json.dumps(state, indent=1), "utf-8")
    shutil.rmtree(directory, ignore_errors=True)
    temporary.replace(directory)


def fine_tune(
    pairs: pd.DataFrame,
    settings: DecisionTrainingSettings,
    output_directory: Path,
    device: str,
    time_limit_seconds: float | None = None,
    log=print,
    resume: bool = False,
) -> dict:
    """LoRA fine-tuning on (premise, hypothesis, label) rows. Writes the adapter to
    `output_directory/adapter` every `save_every_steps` optimizer steps and at the end.
    With `resume`, continues from the saved adapter, optimizer and step (same pairs and
    settings: the batch order is fixed by the seed)."""
    import torch

    torch.manual_seed(settings.seed)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    adapter_directory = output_directory / "adapter"
    saved_state = None
    if resume and (adapter_directory / "training_state.json").exists():
        saved_state = json.loads((adapter_directory / "training_state.json").read_text("utf-8"))
    scorer = DecisionModel(
        settings,
        device,
        adapter_directory=adapter_directory if saved_state else None,
        trainable=True,
    )
    model = scorer.model
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=settings.learning_rate, weight_decay=0.0)
    if saved_state and (adapter_directory / "optimizer.pt").exists():
        optimizer.load_state_dict(
            torch.load(adapter_directory / "optimizer.pt", map_location=device)
        )
    premises = pairs["premise"].tolist()
    hypotheses = pairs["hypothesis"].tolist()
    labels = pairs["label"].to_numpy(np.int64)
    batches_per_epoch = math.ceil(len(pairs) / settings.batch_size)
    total_batches = math.ceil(batches_per_epoch * settings.epochs)
    total_steps = math.ceil(total_batches / settings.gradient_accumulation)
    warmup_steps = int(total_steps * settings.warmup_ratio)
    started = time.time()
    step = int(saved_state["step"]) if saved_state else 0
    batch_number = step * settings.gradient_accumulation
    previous_minutes = float(saved_state.get("minutes", 0.0)) if saved_state else 0.0
    if saved_state:
        log(f"resuming at step {step}/{total_steps}")
    running_loss = []
    stopped_early = False
    model.train()
    epoch = batch_number // batches_per_epoch
    skip = batch_number - epoch * batches_per_epoch
    while batch_number < total_batches and not stopped_early:
        for batch in batched_indices(len(pairs), settings.batch_size, settings.seed + epoch)[skip:]:
            if batch_number >= total_batches:
                break
            inputs = scorer.encode([premises[i] for i in batch], [hypotheses[i] for i in batch])
            target = torch.as_tensor(labels[batch], device=device)
            logits = model(**inputs).logits.float()
            loss = torch.nn.functional.cross_entropy(logits, target)
            (loss / settings.gradient_accumulation).backward()
            running_loss.append(float(loss.detach().cpu()))
            batch_number += 1
            if batch_number % settings.gradient_accumulation == 0 or batch_number == total_batches:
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
                    done_here = batch_number - (int(saved_state["step"]) if saved_state else 0) * (
                        settings.gradient_accumulation
                    )
                    pairs_per_second = done_here * settings.batch_size / elapsed
                    log(
                        f"step {step}/{total_steps} loss {np.mean(running_loss[-50:]):.4f} "
                        f"{elapsed / 60:.1f} min, {pairs_per_second:.1f} pairs/s"
                    )
                state = {
                    "step": step,
                    "total_steps": total_steps,
                    "pairs_seen": batch_number * settings.batch_size,
                    "minutes": round(previous_minutes + elapsed / 60, 2),
                    "loss_last_50": float(np.mean(running_loss[-50:])),
                    "settings": asdict(settings),
                }
                if step % settings.save_every_steps == 0:
                    _save_adapter(model, adapter_directory, state, optimizer)
                if time_limit_seconds is not None and elapsed > time_limit_seconds:
                    log(f"time limit reached after {step} steps")
                    stopped_early = True
                    break
        epoch += 1
        skip = 0
    state = {
        "step": step,
        "total_steps": total_steps,
        "pairs_seen": batch_number * settings.batch_size,
        "minutes": round(previous_minutes + (time.time() - started) / 60, 2),
        "loss_last_50": float(np.mean(running_loss[-50:])) if running_loss else None,
        "stopped_early": stopped_early,
        "settings": asdict(settings),
    }
    _save_adapter(model, adapter_directory, state, optimizer)
    return state
