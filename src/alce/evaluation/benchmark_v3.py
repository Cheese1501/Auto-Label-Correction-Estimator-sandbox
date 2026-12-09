"""Measure local single-image inference for three cached estimators, without GT or Jev."""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from alce.configuration import resolve_path
from alce.data.prepare import relocate_image_paths
from alce.estimators.estimator import ImageEstimator
from alce.evaluation.audit_v3 import write_json
from alce.features.dinov3 import DinoRunner, DinoSettings
from alce.routing.binary import BinaryRoutingPolicy
from alce.service.inference import InferenceEngine


def benchmark(sample_count: int, device: str) -> None:
    data = resolve_path("data")
    manifest = pd.read_parquet(data / "manifests" / "manifest.parquet")
    rows = manifest[manifest.split.eq("final_test")]
    rows = relocate_image_paths(rows, {"val": resolve_path("bdd_images_val")})
    images = rows.sample(n=sample_count + 1, random_state=42)
    if not images.path.map(lambda path: Path(path).is_file()).all():
        raise FileNotFoundError("benchmark sample requires the corresponding BDD100K images")
    base = InferenceEngine.from_artifacts(device=device)
    dino = DinoRunner(DinoSettings.from_configuration(), device)
    names = ("B5_operation", "B6_dinov3_global", "B7_dinov3_dense")
    results = {}
    for name in names:
        estimator = ImageEstimator.load(
            resolve_path("models") / "estimator" / name / "estimator.pkl"
        )
        groups = estimator.feature_groups
        engine = InferenceEngine(
            base.detector,
            estimator,
            BinaryRoutingPolicy(),
            f"{name}@benchmark",
            base.detector_version,
            replace(base.settings, with_dense="dinov3_dense" in groups),
            dino if "dinov3_global" in groups else None,
            density_scale=base.density_scale,
        )
        records = []
        for row in images.itertuples():
            start = time.perf_counter()
            answer = engine.predict(Path(row.path), row.image_id)
            elapsed = (time.perf_counter() - start) * 1000
            records.append({"image_id": row.image_id, "total_ms": elapsed, **answer["timings_ms"]})
        warm = pd.DataFrame(records[1:]).drop(columns=["image_id"])
        results[name] = {
            "warmup_ms": records[0]["total_ms"],
            "warm_median_ms": warm.median().to_dict(),
            "warm_p90_ms": warm.quantile(0.90).to_dict(),
            "rows": records,
        }
        print(f"{name}: {np.median(warm.total_ms):.1f} ms median", flush=True)
    write_json(
        resolve_path("experiments") / "v3" / "inference_benchmark.json",
        {"device": device, "seed": 42, "count_per_method": sample_count, "methods": results},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    benchmark(args.count, args.device)
