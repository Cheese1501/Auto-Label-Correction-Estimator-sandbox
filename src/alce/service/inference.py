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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from alce.data.schema import bdd_class_name
from alce.estimators.estimator import ImageEstimator
from alce.estimators.uncertainty import ConformalInterval
from alce.features.extract import build_feature_frame
from alce.features.second_opinion import OPINION_KIND_BY_GROUP
from alce.routing.binary import EXPERIMENT_VERSION, BinaryRoutingPolicy, uncertainty_status
from alce.routing.decide import build_decisions, final_estimates
from alce.routing.policy import RoutingPolicy, locked_routing_policy
from alce.simulator.cost import CostProfile, load_cost_profile, load_quick_review

DISCLAIMER = "Simulated costs, not measured human annotation time"
UNKNOWN_ATTRIBUTE = "undefined"  # served images carry no BDD weather / scene / time labels
DINOV3_GROUPS = ("dinov3_global", "dinov3_dense")

# detector(image paths, image ids) -> one prediction-rows frame per image
Detector = Callable[[Sequence[Path], Sequence[str]], list[pd.DataFrame]]


def opinion_kinds_of(estimator: ImageEstimator) -> list[str]:
    """Opinion kinds (`second`, `flip`) whose feature groups the estimator reads."""
    return [
        OPINION_KIND_BY_GROUP[group]
        for group in OPINION_KIND_BY_GROUP
        if group in estimator.feature_groups
    ]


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
        policy: RoutingPolicy | BinaryRoutingPolicy,
        model_version: str,
        detector_version: str,
        settings: ServingSettings,
        dinov3_runner: Callable | None = None,
        cost_profile_loader: Callable[[str], CostProfile] = load_cost_profile,
        density_scale: float | None = None,
        opinion_detectors: Mapping[str, Detector] | None = None,
    ):
        if any(group in estimator.feature_groups for group in DINOV3_GROUPS) and not dinov3_runner:
            raise ValueError("the locked estimator uses DINOv3 features: a runner is required")
        opinion_detectors = dict(opinion_detectors or {})
        missing = sorted(set(opinion_kinds_of(estimator)) - set(opinion_detectors))
        if missing:
            raise ValueError(
                f"the locked estimator uses opinion features {missing}: a detector is required"
            )
        self.detector = detector
        self.estimator = estimator
        self.policy = policy
        self.model_version = model_version
        self.detector_version = detector_version
        self.settings = settings
        self.dinov3_runner = dinov3_runner
        self.cost_profile_loader = cost_profile_loader
        self.density_scale = density_scale
        # only the runs the estimator reads (B13: 1280 px + mirrored image), in a fixed order
        self.opinion_detectors = {
            kind: opinion_detectors[kind] for kind in opinion_kinds_of(estimator)
        }
        self._lock = threading.Lock()  # one image at a time on the shared GPU models

    @classmethod
    def from_artifacts(
        cls,
        device: str = "cpu",
        detector: Detector | None = None,
        dinov3_runner: Callable | None = None,
        legacy: bool = False,
        opinion_detectors: Mapping[str, Detector] | None = None,
    ) -> InferenceEngine:
        """Load the locked artifacts from configs/paths.yaml locations. When the locked estimator
        reads second-opinion groups, the same fine-tuned detector is also run with each opinion's
        settings (`detector.yaml`: second_opinion 1280 px, flip_opinion mirrored image)."""
        from alce.configuration import resolve_path

        locked_path = (
            resolve_path("models")
            / "policy"
            / ("locked_policy.json" if legacy else "binary_v3.json")
        )
        if not locked_path.is_file():
            command = "tune-gate and calibrate" if legacy else "python -m alce.evaluation.binary_v3"
            raise FileNotFoundError(f"{locked_path} missing: run {command} first")
        locked = json.loads(locked_path.read_text(encoding="utf-8"))
        variant = locked["variant"]
        estimator_path = resolve_path("models") / "estimator" / variant / "estimator.pkl"
        provenance = locked.get("provenance", {})
        if provenance:
            from alce.detectors.infer import verify_weight_checksum

            verify_weight_checksum(estimator_path, provenance["estimator_sha256"])
            if detector is None:
                verify_weight_checksum(
                    resolve_path("detector_weights"), provenance["detector_sha256"]
                )
        estimator = ImageEstimator.load(estimator_path)
        if not legacy:
            estimator.delta_interval = ConformalInterval.from_dict(locked["delta_interval"])
        detector_version = getattr(detector, "detector_version", "injected")
        if detector is None:
            from alce.detectors.infer import PredictionSettings, YoloDetector

            yolo = YoloDetector(
                resolve_path("detector_weights"),
                PredictionSettings.from_configuration(),
                device=yolo_device_of(device),
            )
            detector, detector_version = yolo, yolo.detector_version
        opinion_detectors = dict(opinion_detectors or {})
        for kind in opinion_kinds_of(estimator):
            if kind not in opinion_detectors:
                from alce.detectors.infer import YoloDetector
                from alce.features.second_opinion import opinion_prediction_settings

                prediction_settings, opinion = opinion_prediction_settings(kind)
                opinion_detectors[kind] = YoloDetector(
                    resolve_path("detector_weights"),
                    prediction_settings,
                    device=yolo_device_of(device),
                    horizontal_flip=opinion.horizontal_flip,
                )
        if dinov3_runner is None and any(
            group in estimator.feature_groups for group in DINOV3_GROUPS
        ):
            from alce.features.dinov3 import DinoRunner, DinoSettings

            dinov3_runner = DinoRunner(DinoSettings.from_configuration(), device=device)
        return cls(
            detector,
            estimator,
            locked_routing_policy(locked) if legacy else BinaryRoutingPolicy(),
            model_version=f"{variant}@{locked['locked_at'] if legacy else EXPERIMENT_VERSION}",
            detector_version=detector_version,
            settings=replace(
                ServingSettings.from_configuration(),
                with_dense="dinov3_dense" in estimator.feature_groups,
            ),
            dinov3_runner=dinov3_runner,
            density_scale=None if legacy else locked["density"]["scale"],
            opinion_detectors=opinion_detectors,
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
            opinions = {}
            for kind, opinion_detector in self.opinion_detectors.items():
                start = time.perf_counter()
                opinions[kind] = opinion_detector([Path(image_path)], [image_id])[0]
                timings[f"{kind}_opinion_ms"] = (time.perf_counter() - start) * 1000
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
                opinion_predictions=opinions,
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
        answer = response_body(
            decision, estimates.iloc[0], prelabels, self.detector_version, timings
        )
        answer["candidate_boxes"] = candidate_boxes(predictions, prelabels, opinions)
        if isinstance(self.policy, BinaryRoutingPolicy):
            from alce.service.schema import BinaryPrediction, density_fields

            assisted = estimates["cost_correction"].iat[0]
            manual = estimates["cost_manual"].iat[0]
            ratio = assisted / manual if manual > 0 else None
            interval = [
                float(value) if np.isfinite(value) else None
                for value in (decision["delta_low"], decision["delta_high"])
            ]
            operations = {
                name: float(decision[f"expected_{name}"])
                for name in ("add", "delete", "resize", "relabel")
            }
            object_count = float(estimates["estimated_gt_count"].iat[0])
            del answer["proxy_accept_seconds"]
            answer.update(
                {
                    "experiment_version": EXPERIMENT_VERSION,
                    "assisted_cost_seconds": float(assisted),
                    "manual_cost_seconds": float(manual),
                    "cost_difference_seconds": float(manual - assisted),
                    "cost_difference_interval_90": interval,
                    "proxy_correction_seconds": float(assisted),
                    "proxy_manual_seconds": float(manual),
                    "proxy_delta_seconds": float(manual - assisted),
                    "proxy_delta_interval_90": interval,
                    "expected_errors": operations,
                    "estimated_gt_count": object_count,
                    "effort_ratio": float(ratio) if ratio is not None else None,
                    "effort_score": float(min(1, ratio)) if ratio is not None else None,
                    "uncertainty": uncertainty_status(*interval).item(),
                    "reason_codes": [answer["reason"]],
                    "decision_explanation": {
                        "ASSISTED_LOWER_COST": "Reviewing the image with AI labels costs less.",
                        "MANUAL_LOWER_COST": "Labeling from scratch costs less.",
                        "EQUAL_COST_MANUAL": "The estimated costs are equal. Label from scratch.",
                    }[answer["reason"]],
                    "operations_source": "estimated",
                    "fusion_enabled": False,
                    "jev_status": "research_only",
                    **density_fields(object_count, self.density_scale),
                }
            )
            answer = BinaryPrediction.model_validate(answer).model_dump(mode="json")
        return answer


CANDIDATE_SOURCES = {"low_confidence": None, "second": "second", "flip": "flip"}
MAXIMUM_CANDIDATES = 40


def candidate_boxes(
    predictions: pd.DataFrame, prelabels: pd.DataFrame, opinions: Mapping[str, pd.DataFrame]
) -> list[dict]:
    """Boxes that may be missed objects, for display only: detections of the 640 px run below
    the pre-label threshold, and boxes of the opinion runs (1280 px, mirrored image), that no
    pre-label overlaps. Same match rule as the second-opinion features; never reads GT."""
    from alce.features.second_opinion import SecondOpinionSettings, unmatched_boxes

    rows = []
    sources = {"low_confidence": predictions[~predictions["is_prelabel"]], **opinions}
    for source, frame in sources.items():
        settings = SecondOpinionSettings.from_configuration(
            "second" if source == "low_confidence" else source
        )
        minimum = settings.store_confidence_threshold
        if source != "low_confidence":
            minimum = min(settings.confidence_levels)
        found = unmatched_boxes(prelabels, frame, settings.match_iou, minimum)
        rows += [
            {
                "source": source,
                "class_name": bdd_class_name(row.class_id),
                "confidence": round(float(row.confidence), 4),
                "box_xyxy": [float(value) for value in (row.x1, row.y1, row.x2, row.y2)],
            }
            for row in found.itertuples()
        ]
    rows.sort(key=lambda row: row["confidence"], reverse=True)
    return rows[:MAXIMUM_CANDIDATES]


def yolo_device_of(device: str) -> str:
    """Torch-style device ("cpu", "cuda", "cuda:1") -> Ultralytics device ("cpu", "0", "1")."""
    if not device.startswith("cuda"):
        return device
    return device.split(":", 1)[1] if ":" in device else "0"


def _number(value) -> float | None:
    if value is None:
        return None
    value = float(value)
    return round(value, 4) if np.isfinite(value) else None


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
        "effort_index": _number(estimate.get("effort", np.nan)),
        "proxy_accept_seconds": _number(load_quick_review().cost(int(decision["n_pred"]))),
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
                "class_name": bdd_class_name(row.class_id),
                "confidence": round(float(row.confidence), 4),
                "box_xyxy": [float(value) for value in (row.x1, row.y1, row.x2, row.y2)],
            }
            for row in prelabels.itertuples()
        ],
        "timings_ms": {name: round(value, 1) for name, value in timings.items()},
        "disclaimer": DISCLAIMER,
    }
