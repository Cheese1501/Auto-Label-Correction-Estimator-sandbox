"""One-image inference with the locked pipeline (PROJECT_PLAN §5.2, §9.3).

image -> YOLO26s pre-label -> features (the same `build_feature_frame` as extract-features) ->
locked estimator -> locked routing policy -> response JSON. No GT, target or oracle is read.
Jev is not called here: a served answer is the base estimate (jev_called = false).

Models are loaded once; `InferenceEngine.from_artifacts` reads the locked policy, the estimator
of the locked variant, the fine-tuned detector and, when the estimator uses DINOv3 features,
the frozen DINOv3 model. Detector and DINOv3 runner can be injected (tests, other devices).
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from alce.data.schema import BDD_CLASSES
from alce.estimators.estimator import ImageEstimator
from alce.features.extract import build_feature_frame
from alce.routing.decide import build_decisions, final_estimates
from alce.routing.policy import RoutingPolicy, locked_routing_policy
from alce.simulator.cost import CostProfile, load_cost_profile

DISCLAIMER = "Simulated costs, not measured human annotation time"
UNKNOWN_ATTRIBUTE = "undefined"  # served images carry no BDD weather / scene / time labels
DINOV3_GROUPS = ("dinov3_global", "dinov3_dense")

# detector(image paths, image ids) -> one prediction-rows frame per image
Detector = Callable[[Sequence[Path], Sequence[str]], list[pd.DataFrame]]


@dataclass(frozen=True)
class ServingSettings:
    prelabel_confidence_threshold: float
    include_metadata: bool
    dinov3_batch_size: int
    with_dense: bool
    context_ring_patches: int
    default_cost_profile: str

    @classmethod
    def from_configuration(cls) -> ServingSettings:
        from alce.configuration import load_configuration

        dinov3 = load_configuration("dinov3")
        return cls(
            prelabel_confidence_threshold=float(
                load_configuration("detector")["predict"]["prelabel_confidence_threshold"]
            ),
            include_metadata=bool(load_configuration("dataset")["use_metadata_features"]),
            dinov3_batch_size=int(dinov3["batch_size"]),
            with_dense=bool(dinov3["dense"]["enabled"]),
            context_ring_patches=int(dinov3["dense"]["context_ring_patches"]),
            default_cost_profile=str(load_configuration("cost_profiles")["default_profile"]),
        )


class InferenceEngine:
    def __init__(
        self,
        detector: Detector,
        estimator: ImageEstimator,
        policy: RoutingPolicy,
        model_version: str,
        detector_version: str,
        settings: ServingSettings,
        dinov3_runner: Callable | None = None,
        cost_profile_loader: Callable[[str], CostProfile] = load_cost_profile,
    ):
        if any(group in estimator.feature_groups for group in DINOV3_GROUPS) and not dinov3_runner:
            raise ValueError("the locked estimator uses DINOv3 features: a runner is required")
        self.detector = detector
        self.estimator = estimator
        self.policy = policy
        self.model_version = model_version
        self.detector_version = detector_version
        self.settings = settings
        self.dinov3_runner = dinov3_runner
        self.cost_profile_loader = cost_profile_loader
        self._lock = threading.Lock()  # one image at a time on the shared GPU models

    @classmethod
    def from_artifacts(
        cls,
        device: str = "cpu",
        detector: Detector | None = None,
        dinov3_runner: Callable | None = None,
    ) -> InferenceEngine:
        """Load the locked artifacts from configs/paths.yaml locations."""
        from alce.configuration import resolve_path

        locked_path = resolve_path("models") / "policy" / "locked_policy.json"
        if not locked_path.is_file():
            raise FileNotFoundError(f"{locked_path} missing: run tune-gate and calibrate first")
        locked = json.loads(locked_path.read_text(encoding="utf-8"))
        variant = locked["variant"]
        estimator = ImageEstimator.load(
            resolve_path("models") / "estimator" / variant / "estimator.pkl"
        )
        detector_version = getattr(detector, "detector_version", "injected")
        if detector is None:
            from alce.detectors.infer import PredictionSettings, YoloDetector

            yolo = YoloDetector(
                resolve_path("detector_weights"),
                PredictionSettings.from_configuration(),
                device=yolo_device_of(device),
            )
            detector, detector_version = yolo, yolo.detector_version
        if dinov3_runner is None and any(
            group in estimator.feature_groups for group in DINOV3_GROUPS
        ):
            from alce.features.dinov3 import DinoRunner, DinoSettings

            dinov3_runner = DinoRunner(DinoSettings.from_configuration(), device=device)
        return cls(
            detector,
            estimator,
            locked_routing_policy(locked),  # base model only: needs the base check
            model_version=f"{variant}@{locked['locked_at']}",
            detector_version=detector_version,
            settings=ServingSettings.from_configuration(),
            dinov3_runner=dinov3_runner,
        )

    def predict(
        self, image_path: Path, image_id: str, cost_profile_name: str | None = None
    ) -> dict:
        profile_name = cost_profile_name or self.settings.default_cost_profile
        profile = self.cost_profile_loader(profile_name)
        timings: dict[str, float] = {}
        with self._lock:
            start = time.perf_counter()
            predictions = self.detector([Path(image_path)], [image_id])[0]
            timings["detector_ms"] = (time.perf_counter() - start) * 1000
            with Image.open(image_path) as image:
                width, height = image.size
            manifest_row = pd.DataFrame(
                [
                    {
                        "image_id": image_id,
                        "path": str(image_path),
                        "width": width,
                        "height": height,
                        "weather": UNKNOWN_ATTRIBUTE,
                        "scene": UNKNOWN_ATTRIBUTE,
                        "time_of_day": UNKNOWN_ATTRIBUTE,
                    }
                ]
            )
            start = time.perf_counter()
            features = build_feature_frame(
                manifest_row,
                predictions,
                self.settings.prelabel_confidence_threshold,
                self.settings.include_metadata,
                self.dinov3_runner,
                self.settings.dinov3_batch_size,
                self.settings.with_dense,
                self.settings.context_ring_patches,
            )
            timings["features_ms"] = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            estimates = final_estimates(
                self.estimator.predict(features, profile), np.zeros(1, dtype=bool)
            )
            decision = build_decisions(
                estimates, self.policy, self.model_version, profile_name
            ).iloc[0]
            timings["estimator_and_policy_ms"] = (time.perf_counter() - start) * 1000
        prelabels = predictions[predictions["is_prelabel"]]
        return response_body(decision, estimates.iloc[0], prelabels, self.detector_version, timings)


def yolo_device_of(device: str) -> str:
    """Torch-style device ("cpu", "cuda", "cuda:1") -> Ultralytics device ("cpu", "0", "1")."""
    if not device.startswith("cuda"):
        return device
    return device.split(":", 1)[1] if ":" in device else "0"


def _number(value) -> float | None:
    value = float(value)
    return None if np.isnan(value) else round(value, 4)


def response_body(
    decision: pd.Series,
    estimate: pd.Series,
    prelabels: pd.DataFrame,
    detector_version: str,
    timings: dict[str, float],
) -> dict:
    """The §9.3 response, plus the pre-label boxes and timings for the dashboard."""
    low, high = _number(decision["delta_low"]), _number(decision["delta_high"])
    return {
        "image_id": decision["image_id"],
        "quality_score": _number(decision["quality"]),
        "n_predictions": int(decision["n_pred"]),
        "expected_errors": {
            name: _number(decision[f"expected_{name}"])
            for name in ("add", "delete", "resize", "relabel")
        },
        "expected_operations": _number(estimate["expected_operations"]),
        "estimated_gt_count": _number(estimate["estimated_gt_count"]),
        "proxy_correction_seconds": _number(decision["cost_correction"]),
        "proxy_manual_seconds": _number(decision["cost_manual"]),
        "proxy_delta_seconds": _number(estimate["delta"]),
        "proxy_delta_interval_90": [low, high],
        "p_bad": _number(decision["p_bad"]),
        "p_critical_miss": _number(decision["p_critical_miss"]),
        "proxy_accept_seconds": 0.0,
        "ood_score": _number(decision["ood_score"]),
        "route": decision["route"],
        "reason": decision["reason"],
        "cvat_sync_status": "not_sent",
        "jev_called": False,
        "jev_status": "not_called",
        "cost_profile": decision["cost_profile"],
        "model_version": decision["model_version"],
        "detector_version": detector_version,
        "prelabels": [
            {
                "class_name": BDD_CLASSES[int(row.class_id)],
                "confidence": round(float(row.confidence), 4),
                "box_xyxy": [round(float(value), 1) for value in (row.x1, row.y1, row.x2, row.y2)],
            }
            for row in prelabels.itertuples()
        ],
        "timings_ms": {name: round(value, 1) for name, value in timings.items()},
        "disclaimer": DISCLAIMER,
    }
