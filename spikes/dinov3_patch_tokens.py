"""Spike S2: DINOv3 ViT-S/16 patch tokens for a 640x352 image.

Run from the repo root (after accepting the DINOv3 license on Hugging Face and `hf auth login`):
    python spikes/dinov3_patch_tokens.py [--image-count 5] [--device cuda]

What it shows
- model name, revision, weights sha256, config (hidden size, patch size, register tokens)
- last_hidden_state layout: [CLS, registers..., patches...] -> patch tokens (1, 880, 384)
- our manual preprocessing (resize 640x352 + ImageNet normalisation) == AutoImageProcessor
- fp16 vs fp32 patch tokens (the cache is stored in fp16)
- PyTorch latency P50/P95 + peak VRAM (TensorRT numbers belong to spike S5)
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIRECTORY = REPOSITORY_ROOT / "tests/fixtures/bdd/images"
DEFAULT_MODEL_NAME = "facebook/dinov3-vits16-pretrain-lvd1689m"
INPUT_WIDTH, INPUT_HEIGHT = 640, 352  # PROJECT_PLAN section 3: 40 x 22 = 880 patches
WARM_UP_ITERATIONS = 20
TIMED_ITERATIONS = 100


def preprocess_image(
    path: Path, image_mean: list[float], image_standard_deviation: list[float]
) -> torch.Tensor:
    """RGB image -> (1, 3, 352, 640) float tensor, resized directly (no letterbox, no crop)."""
    image = Image.open(path).convert("RGB")
    resized = image.resize((INPUT_WIDTH, INPUT_HEIGHT), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    pixels = (pixels - np.array(image_mean, dtype=np.float32)) / np.array(
        image_standard_deviation, dtype=np.float32
    )
    return torch.from_numpy(pixels.transpose(2, 0, 1)).unsqueeze(0)


def split_tokens(
    last_hidden_state: torch.Tensor, register_token_count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """[CLS, registers..., patches...] -> (CLS (B, D), patch tokens (B, N, D))."""
    return last_hidden_state[:, 0], last_hidden_state[:, 1 + register_token_count :]


def measure_latency(
    model: torch.nn.Module, batch: torch.Tensor, device: str, use_half_precision: bool
) -> tuple[float, float, float]:
    """Return (P50 ms, P95 ms, peak VRAM MB) for single-image forward passes."""
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    durations_ms = []
    with (
        torch.inference_mode(),
        torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_half_precision),
    ):
        for iteration in range(WARM_UP_ITERATIONS + TIMED_ITERATIONS):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            start = time.perf_counter()
            model(pixel_values=batch)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            if iteration >= WARM_UP_ITERATIONS:
                durations_ms.append((time.perf_counter() - start) * 1000.0)
    peak_megabytes = (
        torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else float("nan")
    )
    return (
        float(np.percentile(durations_ms, 50)),
        float(np.percentile(durations_ms, 95)),
        peak_megabytes,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-count", type=int, default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    arguments = parser.parse_args()
    device = arguments.device

    weights_path = Path(hf_hub_download(arguments.model_name, "model.safetensors"))
    weights_sha256 = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    revision = weights_path.parent.name  # snapshot folder name = commit hash
    print(f"transformers {transformers.__version__}  torch {torch.__version__}  device {device}")
    print(f"model {arguments.model_name}  revision {revision}")
    print(
        f"weights {weights_path.name}  {weights_path.stat().st_size} bytes  sha256 {weights_sha256}"
    )

    model = AutoModel.from_pretrained(arguments.model_name).to(device).float().eval()
    configuration = model.config
    register_token_count = int(getattr(configuration, "num_register_tokens", 0))
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"hidden_size {configuration.hidden_size}  patch_size {configuration.patch_size}  "
        f"register tokens {register_token_count}  layers {configuration.num_hidden_layers}  "
        f"parameters {parameter_count / 1e6:.2f}M"
    )

    image_processor = AutoImageProcessor.from_pretrained(arguments.model_name)
    print(
        f"processor default size {image_processor.size}  mean {image_processor.image_mean}  "
        f"std {image_processor.image_std}"
    )
    expected_patch_count = (INPUT_WIDTH // configuration.patch_size) * (
        INPUT_HEIGHT // configuration.patch_size
    )

    image_paths = sorted(IMAGES_DIRECTORY.glob("*.jpg"))[: arguments.image_count]
    batch = None
    for path in image_paths:
        batch = preprocess_image(path, image_processor.image_mean, image_processor.image_std)
        processor_batch = image_processor(
            images=Image.open(path).convert("RGB"),
            size={"height": INPUT_HEIGHT, "width": INPUT_WIDTH},
            return_tensors="pt",
        )["pixel_values"]
        preprocessing_difference = (batch - processor_batch).abs().max().item()
        batch = batch.to(device)

        with torch.inference_mode():
            outputs_full_precision = model(pixel_values=batch)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs_half_precision = model(pixel_values=batch)
        hidden_state = outputs_full_precision.last_hidden_state
        cls_token, patch_tokens = split_tokens(hidden_state, register_token_count)
        _, patch_tokens_half = split_tokens(
            outputs_half_precision.last_hidden_state.float(), register_token_count
        )
        # what the cache would hold: fp32 tokens rounded to fp16
        stored_tokens = patch_tokens.half().float()
        cosine_similarity = torch.nn.functional.cosine_similarity(
            patch_tokens, patch_tokens_half, dim=-1
        )
        pooler_matches_cls = outputs_full_precision.pooler_output is not None and torch.allclose(
            outputs_full_precision.pooler_output, cls_token, atol=1e-5
        )
        print(f"\n== {path.name}  input {tuple(batch.shape)}")
        print(
            f"  preprocessing vs AutoImageProcessor: max|difference| {preprocessing_difference:.2e}"
        )
        print(
            f"  last_hidden_state {tuple(hidden_state.shape)} -> CLS {tuple(cls_token.shape)}  "
            f"patch tokens {tuple(patch_tokens.shape)}  "
            f"expected {expected_patch_count}: {patch_tokens.shape[1] == expected_patch_count}"
        )
        print(f"  pooler_output == CLS token: {pooler_matches_cls}")
        rounding_difference = (stored_tokens - patch_tokens).abs().max().item()
        print(
            f"  patch token |value| max {patch_tokens.abs().max().item():.1f}  "
            f"rounding to fp16 max|difference| {rounding_difference:.2e}"
        )
        print(
            f"  autocast fp16 forward vs fp32: max|difference| "
            f"{(patch_tokens_half - patch_tokens).abs().max().item():.2e}  "
            f"cosine min {cosine_similarity.min().item():.5f} "
            f"mean {cosine_similarity.mean().item():.5f}"
        )

    token_count = expected_patch_count + 1  # patches + CLS
    bytes_per_image = token_count * configuration.hidden_size * 2
    print(
        f"\ncache per image fp16 ({token_count} tokens x {configuration.hidden_size}): "
        f"{bytes_per_image} bytes = {bytes_per_image / 2**20:.3f} MiB; "
        f"10,000 images = {bytes_per_image * 10_000 / 2**30:.2f} GiB"
    )

    if batch is not None:
        for use_half_precision in (False, True):
            p50, p95, peak_megabytes = measure_latency(model, batch, device, use_half_precision)
            label = "fp16 autocast" if use_half_precision else "fp32"
            print(
                f"PyTorch {label}: P50 {p50:.2f} ms  P95 {p95:.2f} ms  "
                f"peak VRAM {peak_megabytes:.0f} MB  ({TIMED_ITERATIONS} runs, batch 1)"
            )


if __name__ == "__main__":
    main()
