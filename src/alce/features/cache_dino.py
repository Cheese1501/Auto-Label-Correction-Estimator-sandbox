"""DINOv3 ViT-S/16 tokens for the feature cache and the online path (spike S2; P2-T1).

One preprocessing for cache AND service: OpenCV-decoded image (BGR, like YOLO) -> RGB ->
PIL bilinear resize to 640x352 (no letterbox, no crop) -> ImageNet normalisation.
Output per image: [CLS, 880 patch tokens] = (881, 384); the 4 register tokens are dropped.
Patch tokens are row-major over a 22 x 40 grid of the full image.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # DINOv3 processor values
IMAGENET_STANDARD_DEVIATION = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_for_dino(image_bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """OpenCV BGR uint8 image -> (3, height, width) float32 normalised tensor data."""
    rgb = Image.fromarray(np.ascontiguousarray(image_bgr[..., ::-1]))
    resized = np.asarray(rgb.resize((width, height), Image.Resampling.BILINEAR), np.float32)
    normalized = (resized / 255.0 - IMAGENET_MEAN) / IMAGENET_STANDARD_DEVIATION
    return np.ascontiguousarray(normalized.transpose(2, 0, 1))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class DinoRunner:
    """Frozen DINOv3 at a pinned revision; weights checked against configs/data.yaml (like I4)."""

    def __init__(
        self,
        model_name: str,
        revision: str,
        expected_sha256: str,
        width: int,
        height: int,
        register_token_count: int,
        device: str,
    ) -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel

        weights_path = Path(hf_hub_download(model_name, "model.safetensors", revision=revision))
        actual_sha256 = file_sha256(weights_path)
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"DINOv3 weights sha256 {actual_sha256} != configured {expected_sha256}"
            )
        self.torch = torch
        self.model = AutoModel.from_pretrained(model_name, revision=revision).to(device)
        self.model = self.model.float().eval()
        self.device = device
        self.width, self.height = width, height
        self.register_token_count = register_token_count
        self.sha256 = expected_sha256
        self.revision = revision
        self.model_name = model_name

    @classmethod
    def from_configuration(cls, device: str = "cuda") -> DinoRunner:
        from alce.configuration import load_configuration

        dino = load_configuration("data")["dino"]
        return cls(
            model_name=dino["model_name"],
            revision=dino["revision"],
            expected_sha256=dino["sha256"],
            width=int(dino["input_width"]),
            height=int(dino["input_height"]),
            register_token_count=int(dino["register_token_count"]),
            device=device,
        )

    @property
    def token_count(self) -> int:
        return 1 + (self.width // 16) * (self.height // 16)

    def __call__(self, images_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Images -> (B, 881, 384) float32: CLS then patch tokens, computed in fp32."""
        torch = self.torch
        batch = np.stack(
            [preprocess_for_dino(image, self.width, self.height) for image in images_bgr]
        )
        with torch.inference_mode():
            hidden = self.model(pixel_values=torch.from_numpy(batch).to(self.device))
        tokens = hidden.last_hidden_state
        first_patch = 1 + self.register_token_count
        kept = torch.cat([tokens[:, :1], tokens[:, first_patch:]], dim=1)
        if kept.shape[1] != self.token_count:
            raise ValueError(f"expected {self.token_count} tokens, got {kept.shape[1]}")
        return kept.float().cpu().numpy()
