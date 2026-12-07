"""VLM inference backends shared by spike S3 and `alce vlm run-teacher` (offline only, I7).

- TransformersTeacher: Hugging Face transformers, optional bitsandbytes 4-bit NF4.
- VllmTeacher: vLLM, fp16, tensor parallel over all visible GPUs, output constrained to the
  verdict JSON schema.
T4 has no bfloat16: both run in float16. Images may be file paths or PIL images.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from alce.vlm.prompt import verdict_json_schema


@dataclass(frozen=True)
class SamplingSettings:
    """None = greedy decoding (sample_idx 0)."""

    temperature: float
    top_p: float
    seed: int


@dataclass
class Generation:
    text: str
    input_token_count: int
    output_token_count: int


class TeacherBackend(Protocol):
    def generate(
        self,
        conversations: list[list[dict]],
        max_new_tokens: int,
        sampling: SamplingSettings | None,
    ) -> list[Generation]: ...


class TransformersTeacher:
    def __init__(self, model_name: str, quantization: str, max_pixels: int) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        self.torch = torch
        quantization_configuration = None
        if quantization == "4bit":
            quantization_configuration = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            dtype=torch.float16,
            device_map="auto",
            quantization_config=quantization_configuration,
            use_kernels=False,  # hub kernels need triton (absent on Windows)
        ).eval()
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.processor.tokenizer.padding_side = "left"  # batched generation
        self.processor.image_processor.size = {"shortest_edge": 32 * 32, "longest_edge": max_pixels}

    def generate(
        self,
        conversations: list[list[dict]],
        max_new_tokens: int,
        sampling: SamplingSettings | None,
    ) -> list[Generation]:
        torch = self.torch
        inputs = self.processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        ).to(self.model.device)
        decoding: dict[str, Any] = {"do_sample": False}
        if sampling is not None:
            torch.manual_seed(sampling.seed)
            decoding = {
                "do_sample": True,
                "temperature": sampling.temperature,
                "top_p": sampling.top_p,
            }
        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, **decoding)
        new_ids = output_ids[:, inputs["input_ids"].shape[1] :]
        texts = self.processor.batch_decode(new_ids, skip_special_tokens=True)
        pad_id = self.processor.tokenizer.pad_token_id
        return [
            Generation(
                text=text,
                input_token_count=int(inputs["attention_mask"][index].sum()),
                output_token_count=int((new_ids[index] != pad_id).sum()),
            )
            for index, text in enumerate(texts)
        ]


def image_as_data_url(image: Any) -> str:
    """File path or PIL image -> JPEG data URL (vLLM chat input)."""
    if isinstance(image, str | Path):
        payload = Path(image).read_bytes()
    else:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=92)
        payload = buffer.getvalue()
    return "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii")


def to_openai_messages(conversation: list[dict]) -> list[dict]:
    """Hugging Face chat format -> OpenAI format with data URLs (vLLM `LLM.chat`)."""
    converted = []
    for message in conversation:
        parts = []
        for part in message["content"]:
            if part["type"] == "image":
                url = image_as_data_url(part["image"])
                parts.append({"type": "image_url", "image_url": {"url": url}})
            else:
                parts.append(part)
        converted.append({"role": message["role"], "content": parts})
    return converted


class VllmTeacher:
    def __init__(self, model_name: str, max_pixels: int) -> None:
        import torch
        from vllm import LLM

        self.llm = LLM(
            model=model_name,
            dtype="half",
            tensor_parallel_size=max(torch.cuda.device_count(), 1),
            max_model_len=8192,
            limit_mm_per_prompt={"image": 2},
            mm_processor_kwargs={"max_pixels": max_pixels},
            gpu_memory_utilization=0.9,
            seed=0,
        )
        schema = verdict_json_schema()
        try:  # vLLM >= 0.11
            from vllm.sampling_params import StructuredOutputsParams

            self.constraint = {"structured_outputs": StructuredOutputsParams(json=schema)}
        except ImportError:
            from vllm.sampling_params import GuidedDecodingParams

            self.constraint = {"guided_decoding": GuidedDecodingParams(json=schema)}

    def generate(
        self,
        conversations: list[list[dict]],
        max_new_tokens: int,
        sampling: SamplingSettings | None,
    ) -> list[Generation]:
        from vllm import SamplingParams

        if sampling is None:
            parameters = SamplingParams(
                temperature=0.0, max_tokens=max_new_tokens, **self.constraint
            )
        else:
            parameters = SamplingParams(
                temperature=sampling.temperature,
                top_p=sampling.top_p,
                seed=sampling.seed,
                max_tokens=max_new_tokens,
                **self.constraint,
            )
        outputs = self.llm.chat(
            [to_openai_messages(conversation) for conversation in conversations],
            parameters,
            use_tqdm=False,
        )
        return [
            Generation(
                text=output.outputs[0].text,
                input_token_count=len(output.prompt_token_ids or []),
                output_token_count=len(output.outputs[0].token_ids),
            )
            for output in outputs
        ]


def load_teacher_backend(
    backend: str, model_name: str, quantization: str, max_pixels: int
) -> TeacherBackend:
    if backend == "transformers":
        return TransformersTeacher(model_name, quantization, max_pixels)
    if backend == "vllm":
        return VllmTeacher(model_name, max_pixels)
    raise ValueError(f"unknown VLM backend {backend!r} (transformers | vllm)")
