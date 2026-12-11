"""Public V3 prediction fields and density mapping shared by uploads and evaluation."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from alce.configuration import load_configuration


class OperationEstimate(BaseModel):
    add: float
    delete: float
    resize: float
    relabel: float


class BinaryPrediction(BaseModel):
    model_config = ConfigDict(extra="allow")  # retain historical numeric aliases during migration

    image_id: str
    experiment_version: Literal["v3"]
    model_version: str
    detector_version: str
    cost_profile: str
    route: Literal["AI_ASSISTED", "MANUAL"]
    decision_explanation: str
    reason_codes: list[str]
    quality_score: float
    expected_errors: OperationEstimate
    operations_source: Literal["estimated"]
    estimated_gt_count: float
    difficulty: float | None
    level: Literal["EASY", "MEDIUM", "HARD"] | None
    effort_index: float | None = None
    level_source: Literal["effort", "density"] | None = None
    assisted_cost_seconds: float
    manual_cost_seconds: float
    cost_difference_seconds: float
    cost_difference_interval_90: tuple[float | None, float | None]
    effort_ratio: float | None
    effort_score: float | None
    uncertainty: str
    fusion_enabled: bool
    jev_called: bool
    jev_status: str
    cvat_sync_status: str


def density_fields(count, scale: float | None) -> dict:
    if count is None or scale is None:
        return {"difficulty": None, "level": None}
    settings = load_configuration("web")["difficulty"]
    count = np.asarray(count, dtype=float)
    score = count / (count + scale)
    level = np.where(
        score >= settings["hard_threshold"],
        "HARD",
        np.where(score >= settings["medium_threshold"], "MEDIUM", "EASY"),
    )
    return (
        {"difficulty": score.item(), "level": level.item()}
        if level.ndim == 0
        else {
            "difficulty": score,
            "level": level,
        }
    )
