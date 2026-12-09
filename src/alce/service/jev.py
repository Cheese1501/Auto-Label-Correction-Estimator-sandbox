"""Manual Jev reviews from the local web UI, separate from the evaluation pipeline."""

from __future__ import annotations

import os
from dataclasses import replace
from functools import cached_property
from threading import Lock
from typing import TYPE_CHECKING

from fastapi import HTTPException

from alce.configuration import read_environment_file
from alce.data.prepare import file_sha256
from alce.data.schema import CLASS_ID_BY_NAME
from alce.judges.cache import JudgmentCache
from alce.judges.jev_adapter import JevClient, JevSettings
from alce.judges.questions import box_summary

if TYPE_CHECKING:
    from alce.service.web import ResearchData

ERRORS = {
    "error:401": (502, "Jev authentication failed."),
    "error:403": (502, "Jev access was denied."),
    "error:404": (502, "The configured Jev model or endpoint is unavailable."),
    "error:429": (429, "Jev rate limit reached."),
    "timeout": (504, "Jev review timed out."),
}
SIGNALS = ("p_missing", "p_many_missing", "p_delete", "p_resize", "p_relabel", "p_bad")
ROUTES = ("ACCEPT", "CORRECTION", "MANUAL")


def route_proposal(judgments: dict) -> tuple[dict, str | None]:
    scores = {}
    for route in ROUTES:
        value = judgments.get(f"p_route_{route.lower()}")
        scores[route] = value if isinstance(value, int | float) and 0 <= value <= 1 else None
    if any(value is None for value in scores.values()):
        return scores, None
    first, second, _ = sorted(scores, key=scores.get, reverse=True)
    return scores, first if scores[first] > scores[second] else None


class WebJevReview:
    def __init__(self, data: ResearchData):
        self.data = data
        self.settings = replace(JevSettings.from_configuration(), maximum_retries=0)
        self.lock = Lock()

    @cached_property
    def client(self) -> JevClient:
        return JevClient(
            self.settings, JudgmentCache(self.data.directory / "jev" / "web_judgments.jsonl")
        )

    def configured(self) -> bool:
        read_environment_file()
        return bool(os.environ.get(self.settings.api_key_environment_variable))

    def review_inputs(self, image_id: str) -> tuple:
        try:
            path = self.data.asset(image_id)
            boxes = self.data.prelabels(image_id)
            if image_id.startswith("upload-"):
                answer = self.data.upload(image_id)["answer"]
                quality, risk = answer["quality_score"], answer["p_bad"]
            else:
                row = self.data.catalog.loc[image_id]
                quality, risk = row["quality"], row["p_bad"]
        except FileNotFoundError as error:
            raise HTTPException(404, "Image or YOLO predictions are unavailable.") from error

        base_scores = {
            name: round(float(value), 3)
            for name, value in {"quality": quality, "p_bad": risk}.items()
            if value is not None and 0 <= value <= 1
        }
        return (
            path,
            file_sha256(path),
            [box["xyxy"] for box in boxes],
            [CLASS_ID_BY_NAME[box["label"]] for box in boxes],
            [box["confidence"] for box in boxes]
            if all(box.get("confidence") is not None for box in boxes)
            else None,
            base_scores or None,
        )

    def review(self, image_id: str) -> dict:
        if not self.configured():
            raise HTTPException(503, "TypeSafe API key is missing.")
        if not self.lock.acquire(blocking=False):
            raise HTTPException(409, "Another Jev review is in progress.")
        try:
            record = self.client.evaluate(image_id, *self.review_inputs(image_id))
        except (OSError, ValueError, TypeError, AttributeError) as error:
            raise HTTPException(502, "Jev did not return a usable review.") from error
        finally:
            self.lock.release()
        if record["status"] != "ok":
            status, detail = ERRORS.get(
                record["status"], (502, "Jev did not return a usable review.")
            )
            raise HTTPException(status, detail)
        judgments = record["normalized_judgments"]
        route_scores, proposal = route_proposal(judgments)
        scores = {}
        for key in SIGNALS:
            value = judgments.get(key)
            scores[key] = value if value is not None and 0 <= value <= 1 else None
        if all(value is None for value in (*scores.values(), *route_scores.values())):
            raise HTTPException(502, "Jev did not return a usable review.")
        return {
            "scores": scores,
            "routeScores": route_scores,
            "proposedRoute": proposal,
            "reviewId": record["request_hash"],
            "model": record.get("version") or self.settings.model,
            "latencyMs": record.get("latency_ms"),
            "fromCache": record["from_cache"],
            "sentImage": record["send_image"],
            "manyMissingThreshold": self.settings.many_missing_threshold,
        }

    def reviewed_route(self, image_id: str, review_id: str) -> str:
        _, digest, boxes, classes, confidences, base_scores = self.review_inputs(image_id)
        key = self.client.judgment_key(
            digest, box_summary(boxes, classes, confidences), base_scores
        )
        record = self.client.cache.get(key) if key == review_id else None
        if record is None:
            raise HTTPException(409, "Review this image with Jev again before applying its route.")
        _, route = route_proposal(record["normalized_judgments"])
        if route is None:
            raise HTTPException(409, "Jev did not select a definitive route.")
        return route
