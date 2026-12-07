"""Spike S5: online latency on the RTX 4050 - YOLO26-s, DINOv3-S, Student stand-in (§4).

Run from the repo root:  python spikes/latency_rtx4050.py [--iterations 200] [--rebuild]

For each network: PyTorch fp32, PyTorch fp16 and TensorRT fp16 (warm-up 50, then P50 / P95
over --iterations single-image runs, CUDA-synchronised), peak VRAM, and TensorRT-vs-PyTorch
fp32 output agreement. Then the whole online chain on TensorRT (YOLO -> DINO -> Student, one
stream) and the CPU preprocessing of one JPEG. Budget to confirm: YOLO + DINO + Student <= 30 ms.

TensorRT 11 only builds strongly typed networks (no FP16 builder flag): the fp16 engine comes
from an ONNX export of the half-precision model.

The Student does not exist yet (P4-T2): `StudentLatencyStandIn` follows PROJECT_PLAN §10
(d=256, 8 heads, 2 layers per block, 24 FN queries, ~3-5 M parameters) with the real input
shapes, so its latency is representative; the attention biases (box masks, coverage) are
omitted (element-wise adds).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import tensorrt
import torch
from torch import nn

from alce import configuration

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIRECTORY = REPOSITORY_ROOT / "tests/fixtures/bdd/images"
WARM_UP_ITERATIONS = 50
LATENCY_BUDGET_MS = 30.0
YOLO_INPUT_SHAPE = (1, 3, 384, 640)  # rectangular letterbox of 1280x720 (spike S1)
DINO_INPUT_SHAPE = (1, 3, 352, 640)  # direct resize (spike S2)
BOX_FEATURE_COUNT = 32  # F_box placeholder until P4-T1 fixes the box features
MAXIMUM_BOXES = 100


class YoloForExport(nn.Module):
    """Unfused YOLO26-s: P3/P4/P5 + raw outputs of both heads, as the online path needs."""

    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network = network

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        _, raw_heads = self.network(images)
        p3, p4, p5 = raw_heads["one2one"]["feats"]
        return (
            p3,
            p4,
            p5,
            raw_heads["one2one"]["boxes"],
            raw_heads["one2one"]["scores"],
            raw_heads["one2many"]["boxes"],
            raw_heads["one2many"]["scores"],
        )


class DinoForExport(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=images).last_hidden_state


class AttentionLayer(nn.Module):
    """Pre-norm attention (self or cross) + feed-forward."""

    def __init__(self, width: int, head_count: int, feed_forward_width: int) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, head_count, batch_first=True)
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, feed_forward_width),
            nn.GELU(),
            nn.Linear(feed_forward_width, width),
        )

    def forward(
        self,
        queries: torch.Tensor,
        memory: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normalized_queries = self.query_norm(queries)
        keys = normalized_queries if memory is None else self.memory_norm(memory)
        attended, _ = self.attention(
            normalized_queries, keys, keys, key_padding_mask=padding_mask, need_weights=False
        )
        queries = queries + attended
        return queries + self.feed_forward(queries)


class StudentLatencyStandIn(nn.Module):
    """Shape- and size-faithful stand-in of the Student (PROJECT_PLAN §10) for timing only."""

    def __init__(self, width: int = 256, head_count: int = 8, feed_forward_width: int = 512):
        super().__init__()
        self.p4_projection = nn.Conv2d(256, width, 1)
        self.p5_projection = nn.Conv2d(512, width, 1)
        self.level_embedding = nn.Parameter(torch.zeros(2, width))
        self.dino_projection = nn.Linear(384, width)
        self.box_projection = nn.Sequential(
            nn.Linear(BOX_FEATURE_COUNT, width), nn.GELU(), nn.Linear(width, width)
        )
        self.heatmap_fusion = nn.Sequential(
            nn.Conv2d(12 + 128, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, width, 1)
        )
        self.statistics_projection = nn.Sequential(
            nn.Linear(64, width), nn.GELU(), nn.Linear(width, width)
        )

        def layers() -> nn.ModuleList:
            return nn.ModuleList(
                AttentionLayer(width, head_count, feed_forward_width) for _ in range(2)
            )

        self.box_to_image = layers()  # block 1: boxes -> DINO + P4/P5
        self.box_to_box = layers()  # block 2: self-attention between boxes
        self.false_negative_queries = nn.Parameter(torch.randn(24, width) * 0.02)
        self.queries_to_patches = layers()  # block 3: 24 FN queries -> patches + heatmap map
        self.per_box_head = nn.Linear(width, 3)  # p_TP, IoU_hat, p_swapped
        self.false_negative_head = nn.Linear(width, 1 + 11 + 4)  # p_obj, class, box
        self.gate = nn.Linear(4 * width, 4 * width)  # block 4: gated fusion
        self.fusion = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, width), nn.GELU()
        )
        self.image_heads = nn.Linear(width, 1 + 2 + 1 + 4 + 8 + 16)  # Q, T50/90, T_manual, ...

    def forward(
        self,
        p3: torch.Tensor,
        p4: torch.Tensor,
        p5: torch.Tensor,
        dino_tokens: torch.Tensor,
        box_features: torch.Tensor,
        box_padding_mask: torch.Tensor,
        heatmap: torch.Tensor,
        image_statistics: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        p4_tokens = self.p4_projection(p4).flatten(2).transpose(1, 2) + self.level_embedding[0]
        p5_tokens = self.p5_projection(p5).flatten(2).transpose(1, 2) + self.level_embedding[1]
        dino = self.dino_projection(dino_tokens)
        image_memory = torch.cat([dino, p4_tokens, p5_tokens], dim=1)  # 885 + 1200 tokens
        boxes = self.box_projection(box_features)
        for layer in self.box_to_image:
            boxes = layer(boxes, image_memory)
        for layer in self.box_to_box:
            boxes = layer(boxes, padding_mask=box_padding_mask)
        heatmap_map = self.heatmap_fusion(torch.cat([heatmap, p3], dim=1))  # 256 x 48 x 80
        heatmap_tokens = nn.functional.avg_pool2d(heatmap_map, 2).flatten(2).transpose(1, 2)
        patch_memory = torch.cat([dino, heatmap_tokens], dim=1)
        queries = self.false_negative_queries.unsqueeze(0).expand(p3.shape[0], -1, -1)
        for layer in self.queries_to_patches:
            queries = layer(queries, patch_memory)
        statistics = self.statistics_projection(image_statistics)
        valid = (~box_padding_mask).unsqueeze(-1).to(boxes.dtype)
        pooled = [
            dino.mean(1),
            (boxes * valid).sum(1) / valid.sum(1).clamp(min=1.0),
            queries.mean(1),
            statistics,
        ]
        stacked = torch.cat(pooled, dim=-1)
        gates = torch.sigmoid(self.gate(stacked)).view(stacked.shape[0], 4, -1)
        fused = self.fusion((gates * torch.stack(pooled, dim=1)).sum(1))
        return self.image_heads(fused), self.per_box_head(boxes), self.false_negative_head(queries)


class Float32LayerNorm(nn.LayerNorm):
    """LayerNorm computed in fp32 inside an fp16 network.

    DINOv3 activations reach ~1,700 (outlier channels): their squares overflow fp16, and a
    strongly typed TensorRT engine computes LayerNorm in the input type -> NaN. PyTorch's fp16
    LayerNorm hides this by accumulating in fp32 internally.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = None if self.weight is None else self.weight.float()
        bias = None if self.bias is None else self.bias.float()
        output = nn.functional.layer_norm(
            input.float(), self.normalized_shape, weight, bias, self.eps
        )
        return output.to(input.dtype)


def keep_layer_norm_in_float32(module: nn.Module) -> int:
    """Swap every nn.LayerNorm for Float32LayerNorm in place; returns how many."""
    count = 0
    for child in module.modules():
        if type(child) is nn.LayerNorm:
            child.__class__ = Float32LayerNorm
            count += 1
    return count


FLOAT32_MODULE_CLASSES = {"DINOv3ViTAttention"}


def _cast_floating(value, dtype: torch.dtype):
    if isinstance(value, torch.Tensor) and value.is_floating_point():
        return value.to(dtype)
    if isinstance(value, tuple | list):
        return type(value)(_cast_floating(item, dtype) for item in value)
    return value


def keep_attention_in_float32(module: nn.Module) -> int:
    """Run attention blocks (QK^T, softmax, RoPE) in fp32 inside an fp16 network.

    DINOv3 query / key vectors are large enough for QK^T to overflow fp16 in TensorRT (NaN);
    PyTorch's SDPA hides it by accumulating in fp32. Inputs are cast up, outputs back down.
    """
    count = 0
    for child in module.modules():
        if type(child).__name__ in FLOAT32_MODULE_CLASSES:
            child.float()
            child.register_forward_pre_hook(
                lambda _module, args, kwargs: (
                    _cast_floating(args, torch.float32),
                    _cast_floating(kwargs, torch.float32),
                ),
                with_kwargs=True,
            )
            child.register_forward_hook(
                lambda _module, _args, output: _cast_floating(output, torch.float16)
            )
            count += 1
    return count


def student_example_inputs(device: str, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device="cpu").manual_seed(0)

    def random(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).to(device=device, dtype=dtype)

    padding_mask = torch.zeros(1, MAXIMUM_BOXES, dtype=torch.bool, device=device)
    padding_mask[:, 12:] = True  # a typical image: 12 pre-label boxes, rest padding
    return (
        random(1, 128, 48, 80),
        random(1, 256, 24, 40),
        random(1, 512, 12, 20),
        random(1, 885, 384),
        random(1, MAXIMUM_BOXES, BOX_FEATURE_COUNT),
        padding_mask,
        random(1, 12, 48, 80),
        random(1, 64),
    )


def percentiles(function: Callable[[], object], iterations: int) -> tuple[float, float]:
    durations = []
    for iteration in range(WARM_UP_ITERATIONS + iterations):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function()
        torch.cuda.synchronize()
        if iteration >= WARM_UP_ITERATIONS:
            durations.append((time.perf_counter() - start) * 1000.0)
    return float(np.percentile(durations, 50)), float(np.percentile(durations, 95))


def measure_pytorch(module: nn.Module, inputs: tuple, iterations: int) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        p50, p95 = percentiles(lambda: module(*inputs), iterations)
    return {"p50_ms": p50, "p95_ms": p95, "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20}


def export_onnx(module: nn.Module, inputs: tuple, path: Path, input_names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(
            module, inputs, str(path), input_names=input_names, opset_version=20, dynamo=True
        )
    except Exception as error:  # the dynamo exporter still misses some ops: legacy path
        print(f"  dynamo export failed ({type(error).__name__}); using the TorchScript exporter")
        torch.onnx.export(
            module, inputs, str(path), input_names=input_names, opset_version=17, dynamo=False
        )


class TensorRtEngine:
    """Strongly typed TensorRT engine with torch tensors as I/O buffers."""

    _TORCH_DTYPES = {
        tensorrt.DataType.FLOAT: torch.float32,
        tensorrt.DataType.HALF: torch.float16,
        tensorrt.DataType.BOOL: torch.bool,
        tensorrt.DataType.INT32: torch.int32,
        tensorrt.DataType.INT64: torch.int64,
    }

    def __init__(self, onnx_path: Path, engine_path: Path, rebuild: bool) -> None:
        logger = tensorrt.Logger(tensorrt.Logger.WARNING)
        if rebuild or not engine_path.is_file():
            builder = tensorrt.Builder(logger)
            network = builder.create_network(
                1 << int(tensorrt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
            )
            parser = tensorrt.OnnxParser(network, logger)
            if not parser.parse_from_file(str(onnx_path)):
                errors = [str(parser.get_error(index)) for index in range(parser.num_errors)]
                raise RuntimeError(f"ONNX parse failed for {onnx_path.name}: {errors}")
            builder_configuration = builder.create_builder_config()
            builder_configuration.set_memory_pool_limit(tensorrt.MemoryPoolType.WORKSPACE, 2 << 30)
            build_start = time.perf_counter()
            serialized = builder.build_serialized_network(network, builder_configuration)
            if serialized is None:
                raise RuntimeError(f"TensorRT build failed for {onnx_path.name}")
            engine_path.write_bytes(bytes(serialized))
            print(f"  built {engine_path.name} in {time.perf_counter() - build_start:.0f} s")
        runtime = tensorrt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        self.context = self.engine.create_execution_context()
        self.inputs: dict[str, torch.Tensor] = {}
        self.outputs: dict[str, torch.Tensor] = {}
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = self._TORCH_DTYPES[self.engine.get_tensor_dtype(name)]
            buffer = torch.zeros(shape, dtype=dtype, device="cuda")
            self.context.set_tensor_address(name, buffer.data_ptr())
            is_input = self.engine.get_tensor_mode(name) == tensorrt.TensorIOMode.INPUT
            (self.inputs if is_input else self.outputs)[name] = buffer
        self.engine_megabytes = engine_path.stat().st_size / 2**20
        self.activation_megabytes = self.engine.device_memory_size_v2 / 2**20

    def set_inputs(self, tensors: tuple[torch.Tensor, ...]) -> None:
        for buffer, tensor in zip(self.inputs.values(), tensors, strict=True):
            buffer.copy_(tensor.to(buffer.dtype))

    def run(self) -> list[torch.Tensor]:
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return list(self.outputs.values())


def compare_outputs(reference: tuple | list, candidate: list[torch.Tensor]) -> dict:
    """Max |difference| relative to the reference range + worst cosine, over all outputs.

    Any NaN / Inf in the candidate is reported explicitly (Python's max / min silently skip
    NaN, which once made a NaN engine look identical to PyTorch).
    """
    worst_relative, worst_cosine = 0.0, 1.0
    non_finite_values = 0
    for expected, actual in zip(reference, candidate, strict=True):
        expected, actual = expected.float().flatten(), actual.float().flatten()
        non_finite_values += int((~torch.isfinite(actual)).sum())
        scale = expected.abs().max().clamp(min=1e-6)
        worst_relative = max(worst_relative, float((expected - actual).abs().max() / scale))
        cosine = torch.nn.functional.cosine_similarity(expected, actual, dim=0)
        worst_cosine = min(worst_cosine, float(cosine))
    if non_finite_values:
        return {"non_finite_values": non_finite_values, "max_relative_difference": float("nan")}
    return {
        "non_finite_values": 0,
        "max_relative_difference": worst_relative,
        "minimum_cosine": worst_cosine,
    }


def measure_network(
    name: str,
    build_module: Callable[[], nn.Module],
    example_inputs: Callable[[torch.dtype], tuple],
    input_names: list[str],
    work_directory: Path,
    iterations: int,
    rebuild: bool,
) -> tuple[dict, TensorRtEngine]:
    print(f"\n== {name}")
    module = build_module().cuda().float().eval()
    parameter_count = sum(parameter.numel() for parameter in module.parameters())
    inputs_full = example_inputs(torch.float32)
    with torch.inference_mode():
        reference = module(*inputs_full)
    reference = reference if isinstance(reference, tuple | list) else (reference,)
    result: dict = {"parameters_millions": parameter_count / 1e6}
    result["pytorch_fp32"] = measure_pytorch(module, inputs_full, iterations)
    module_half = module.half()
    result["float32_layer_norms"] = keep_layer_norm_in_float32(module_half)
    result["float32_attention_blocks"] = keep_attention_in_float32(module_half)
    inputs_half = example_inputs(torch.float16)
    result["pytorch_fp16"] = measure_pytorch(module_half, inputs_half, iterations)

    onnx_path = work_directory / f"{name}_fp16.onnx"
    engine_path = work_directory / f"{name}_fp16.engine"
    if rebuild or not onnx_path.is_file():
        with torch.inference_mode(False), torch.no_grad():
            export_onnx(module_half, inputs_half, onnx_path, input_names)
    del module, module_half
    torch.cuda.empty_cache()
    engine = TensorRtEngine(onnx_path, engine_path, rebuild)
    engine.set_inputs(inputs_full)
    torch.cuda.reset_peak_memory_stats()
    p50, p95 = percentiles(engine.run, iterations)
    result["tensorrt_fp16"] = {
        "p50_ms": p50,
        "p95_ms": p95,
        "engine_mb": engine.engine_megabytes,
        "activation_mb": engine.activation_megabytes,
    }
    result["tensorrt_vs_pytorch_fp32"] = compare_outputs(reference, engine.run())
    for mode in ("pytorch_fp32", "pytorch_fp16", "tensorrt_fp16"):
        timing = result[mode]
        print(f"  {mode:<14} P50 {timing['p50_ms']:6.2f} ms  P95 {timing['p95_ms']:6.2f} ms")
    print(
        f"  parameters {result['parameters_millions']:.2f} M  {result['tensorrt_vs_pytorch_fp32']}"
    )
    return result, engine


def measure_cpu_preprocessing(iterations: int) -> dict:
    """JPEG decode + YOLO letterbox + DINO resize + normalisation of one 1280x720 image."""
    paths = sorted(IMAGES_DIRECTORY.glob("*.jpg"))
    durations = []
    for iteration in range(iterations):
        start = time.perf_counter()
        image = cv2.imread(str(paths[iteration % len(paths)]))
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        yolo_input = cv2.copyMakeBorder(
            cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_LINEAR),
            12,
            12,
            0,
            0,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        dino_input = cv2.resize(rgb, (640, 352), interpolation=cv2.INTER_LINEAR)
        np.ascontiguousarray(yolo_input.transpose(2, 0, 1), dtype=np.float32) / 255.0
        np.ascontiguousarray(dino_input.transpose(2, 0, 1), dtype=np.float32) / 255.0
        durations.append((time.perf_counter() - start) * 1000.0)
    return {
        "p50_ms": float(np.percentile(durations, 50)),
        "p95_ms": float(np.percentile(durations, 95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--rebuild", action="store_true", help="Re-export ONNX + rebuild engines.")
    arguments = parser.parse_args()
    torch.backends.cudnn.benchmark = True
    work_directory = configuration.resolve_path("outputs") / "spikes" / "s5_latency"
    work_directory.mkdir(parents=True, exist_ok=True)
    data_configuration = configuration.load_configuration("data")
    print(
        f"GPU {torch.cuda.get_device_name()}  torch {torch.__version__}  "
        f"TensorRT {tensorrt.__version__}"
    )

    def build_yolo() -> nn.Module:
        from ultralytics import YOLO

        weights = (
            configuration.resolve_path("weights") / data_configuration["detector"]["model_file"]
        )
        return YoloForExport(YOLO(str(weights)).model)

    def build_dino() -> nn.Module:
        from transformers import AutoModel

        dino = data_configuration["dino"]
        return DinoForExport(
            AutoModel.from_pretrained(dino["model_name"], revision=dino["revision"])
        )

    def image_input(shape: tuple[int, ...]) -> Callable[[torch.dtype], tuple]:
        def make(dtype: torch.dtype) -> tuple:
            generator = torch.Generator(device="cpu").manual_seed(0)
            return (torch.rand(*shape, generator=generator).to("cuda", dtype),)

        return make

    results: dict = {}
    engines: dict[str, TensorRtEngine] = {}
    for name, build, inputs, input_names in (
        ("yolo26s", build_yolo, image_input(YOLO_INPUT_SHAPE), ["images"]),
        ("dinov3_vits16", build_dino, image_input(DINO_INPUT_SHAPE), ["pixel_values"]),
        (
            "student_stand_in",
            StudentLatencyStandIn,
            lambda dtype: student_example_inputs("cuda", dtype),
            ["p3", "p4", "p5", "dino", "boxes", "box_padding_mask", "heatmap", "statistics"],
        ),
    ):
        results[name], engines[name] = measure_network(
            name,
            build,
            inputs,
            input_names,
            work_directory,
            arguments.iterations,
            arguments.rebuild,
        )

    # whole online chain on TensorRT, one stream: YOLO -> DINO -> Student (inputs wired by shape)
    yolo, dino, student = engines["yolo26s"], engines["dinov3_vits16"], engines["student_stand_in"]
    yolo.set_inputs(image_input(YOLO_INPUT_SHAPE)(torch.float32))
    dino.set_inputs(image_input(DINO_INPUT_SHAPE)(torch.float32))
    student.set_inputs(student_example_inputs("cuda", torch.float32))
    student_inputs = list(student.inputs.values())

    def run_chain() -> None:
        p3, p4, p5, *_ = yolo.run()
        student_inputs[0].copy_(p3)
        student_inputs[1].copy_(p4)
        student_inputs[2].copy_(p5)
        student_inputs[3].copy_(dino.run()[0])
        student.run()

    torch.cuda.reset_peak_memory_stats()
    chain_p50, chain_p95 = percentiles(run_chain, arguments.iterations)
    results["tensorrt_chain"] = {
        "p50_ms": chain_p50,
        "p95_ms": chain_p95,
        "within_budget": chain_p95 <= LATENCY_BUDGET_MS,
        "budget_ms": LATENCY_BUDGET_MS,
        "vram_allocated_mb": torch.cuda.memory_allocated() / 2**20
        + sum(engine.activation_megabytes for engine in engines.values()),
    }
    results["cpu_preprocessing"] = measure_cpu_preprocessing(arguments.iterations)
    results["environment"] = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "tensorrt": tensorrt.__version__,
        "iterations": arguments.iterations,
        "warm_up_iterations": WARM_UP_ITERATIONS,
    }
    print(
        f"\nTensorRT chain YOLO -> DINO -> Student: P50 {chain_p50:.2f} ms  P95 {chain_p95:.2f} ms"
    )
    print(f"CPU preprocessing: {results['cpu_preprocessing']}")
    (work_directory / "summary.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"wrote {(work_directory / 'summary.json').as_posix()}")


if __name__ == "__main__":
    main()
