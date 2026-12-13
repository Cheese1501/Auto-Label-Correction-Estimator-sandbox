"""Scorer interface and transformers backend for the openjev 3-class NLI cross-encoder.

openjev (AlexWortega/openjev, subfolder qwen3.5-4b-nli-v2) is a Qwen3.5 sequence-classification
cross-encoder that outputs 3 logits in LABEL_ORDER: contradiction, entailment, neutral. Heavy
dependencies (torch, transformers) are imported only inside methods so offline CI runs cleanly.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from PIL import Image

LABEL_ORDER = ("contradiction", "entailment", "neutral")
CONTRADICTION_INDEX = 0
ENTAILMENT_INDEX = 1
NEUTRAL_INDEX = 2

DEFAULT_NLI_TEMPLATE = "Premise: {premise}\nHypothesis: {hypothesis}"
VISION_START_TOKEN = "<|vision_start|>"
IMAGE_PAD_TOKEN = "<|image_pad|>"
VISION_END_TOKEN = "<|vision_end|>"
PROBABILITY_SUM_TOLERANCE = 1e-3
# openjev v2 saw every training image as 320x240 (code/train.py probes the token count on a
# 320x240 image); inputs are letterboxed onto that canvas so the image-token count matches.
TRAINING_IMAGE_SIZE = (320, 240)
LETTERBOX_FILL = (128, 128, 128)


def letterbox(image: Image.Image, size: tuple[int, int] = TRAINING_IMAGE_SIZE) -> Image.Image:
    """Fit the image inside `size` keeping its aspect ratio, padded with grey (as in training)."""
    image = image.convert("RGB")
    width, height = size
    scale = min(width / image.width, height / image.height)
    resized_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    resized = image.resize(resized_size, Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", size, LETTERBOX_FILL)
    canvas.paste(resized, ((width - resized_size[0]) // 2, (height - resized_size[1]) // 2))
    return canvas


def validate_probabilities(array: np.ndarray, count: int) -> np.ndarray:
    """Validate a probability array of shape (count, 3) in LABEL_ORDER."""
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    values = np.asarray(array, dtype=np.float64)
    expected_shape = (count, len(LABEL_ORDER))
    if values.shape != expected_shape:
        raise ValueError(f"expected probability shape {expected_shape}, got {values.shape}")
    if count == 0:
        return values
    if not np.isfinite(values).all():
        raise ValueError("probabilities must be finite (no NaN or infinite values)")
    if (values < 0.0).any():
        raise ValueError("probabilities must be non-negative")
    row_sums = values.sum(axis=1)
    if (np.abs(row_sums - 1.0) > PROBABILITY_SUM_TOLERANCE).any():
        raise ValueError(f"probability rows must sum to 1 within {PROBABILITY_SUM_TOLERANCE}")
    return values


class OpenJevScorer(Protocol):
    """Protocol for scoring hypotheses against one image into 3-class NLI probabilities."""

    def score(self, image: Image.Image, hypotheses: Sequence[str]) -> np.ndarray:
        """Return an array of shape (len(hypotheses), 3) with rows in LABEL_ORDER."""
        ...


class TransformersOpenJevScorer:
    """Hugging Face transformers scorer for AlexWortega/openjev (Qwen3.5 NLI cross-encoder).

    This backend is untested until executed on a GPU (Kaggle). Unit tests substitute a fake
    OpenJevScorer so CI runs without torch, transformers, or model downloads.
    """

    def __init__(
        self,
        repository: str,
        subfolder: str,
        image_processor_name: str,
        premise_template: str,
        maximum_length: int,
        device: str = "cuda",
        batch_size: int = 16,
    ) -> None:
        if "{image}" not in premise_template:
            raise ValueError("premise_template must contain the '{image}' placeholder")
        if maximum_length <= 0:
            raise ValueError(f"maximum_length must be positive, got {maximum_length}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.repository = repository
        self.subfolder = subfolder
        self.image_processor_name = image_processor_name
        self.premise_template = premise_template
        self.maximum_length = int(maximum_length)
        self.device = device
        self.batch_size = int(batch_size)

        self._model: Any = None
        self._tokenizer: Any = None
        self._image_processor: Any = None
        self._image_pad_token_id: int | None = None
        self._nli_template: str = DEFAULT_NLI_TEMPLATE

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import (
            AutoImageProcessor,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        tokenizer = AutoTokenizer.from_pretrained(self.repository, subfolder=self.subfolder)
        tokenizer.padding_side = "right"  # as in the author's eval_image_nli.py
        image_pad_token_id = tokenizer.convert_tokens_to_ids(IMAGE_PAD_TOKEN)
        if image_pad_token_id is None or image_pad_token_id == tokenizer.unk_token_id:
            raise ValueError(f"tokenizer does not define {IMAGE_PAD_TOKEN!r}")

        image_processor = AutoImageProcessor.from_pretrained(self.image_processor_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.repository,
            subfolder=self.subfolder,
            dtype=torch.bfloat16,
        )
        model = model.to(self.device).eval()
        model.config.get_text_config().pad_token_id = tokenizer.pad_token_id
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        self._tokenizer = tokenizer
        self._image_processor = image_processor
        self._model = model
        self._image_pad_token_id = int(image_pad_token_id)
        self._nli_template = str(getattr(model.config, "nli_template", DEFAULT_NLI_TEMPLATE))

    def score(self, image: Image.Image, hypotheses: Sequence[str]) -> np.ndarray:
        """Score hypotheses sharing one image, returning validated probabilities in LABEL_ORDER."""
        return self.score_pairs([image] * len(hypotheses), hypotheses)

    def score_pairs(self, images: Sequence[Image.Image], hypotheses: Sequence[str]) -> np.ndarray:
        """Score (image, hypothesis) pairs in batches of `batch_size`: one forward pass for many
        box crops instead of one per box. Every image is letterboxed to the training size, so all
        rows carry the same number of image tokens."""
        if len(images) != len(hypotheses):
            raise ValueError(f"{len(images)} images for {len(hypotheses)} hypotheses")
        if not hypotheses:
            return np.empty((0, len(LABEL_ORDER)), dtype=np.float64)

        import torch

        self._ensure_loaded()
        merge_size = int(self._image_processor.merge_size)
        device_type = torch.device(self.device).type
        probability_batches: list[np.ndarray] = []
        for start_index in range(0, len(hypotheses), self.batch_size):
            batch_images = [
                letterbox(image) for image in images[start_index : start_index + self.batch_size]
            ]
            batch_hypotheses = hypotheses[start_index : start_index + self.batch_size]
            image_inputs = self._image_processor(images=batch_images, return_tensors="pt")
            token_counts = image_inputs["image_grid_thw"].prod(-1) // (merge_size**2)
            texts = []
            for token_count, hypothesis in zip(
                token_counts.tolist(), batch_hypotheses, strict=True
            ):
                placeholder = (
                    f"{VISION_START_TOKEN}{IMAGE_PAD_TOKEN * int(token_count)}{VISION_END_TOKEN}"
                )
                premise = self.premise_template.format(image=placeholder)
                texts.append(self._nli_template.format(premise=premise, hypothesis=hypothesis))
            encoded = self._tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.maximum_length,
                add_special_tokens=False,
            )
            input_ids = encoded["input_ids"].to(self.device)
            attention_mask = encoded["attention_mask"].to(self.device)
            mm_token_type_ids = (input_ids == self._image_pad_token_id).long()
            if int(mm_token_type_ids.sum()) != int(token_counts.sum()):
                raise ValueError("image tokens were truncated: raise maximum_length")
            autocast_context = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if device_type == "cuda"
                else contextlib.nullcontext()
            )
            with torch.inference_mode(), autocast_context:
                outputs = self._model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=image_inputs["pixel_values"].to(self.device),
                    image_grid_thw=image_inputs["image_grid_thw"].to(self.device),
                    mm_token_type_ids=mm_token_type_ids,
                )
                probabilities = torch.softmax(outputs.logits.float(), dim=-1)
            probability_batches.append(probabilities.cpu().numpy())

        stacked = np.vstack(probability_batches)
        return validate_probabilities(stacked, len(hypotheses))
