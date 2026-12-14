"""Web demo of the three-route locked policy (ACCEPT = quick review / CORRECTION / MANUAL).

Endpoints under /demo, used by the React frontend in three-route mode:

    GET  /demo/summary                         locked policy + stored evidence (web bundle)
    GET  /demo/batches                         batches of uploaded images
    POST /demo/batches                         new batch {name}
    GET  /demo/batches/{id}                    review queue, workload, routes of the batch
    POST /demo/batches/{id}/images             upload one image -> analysed with the engine
    GET  /demo/batches/{id}/images/{image}     one analysed image
    GET  /demo/batches/{id}/files/{image}      the image file
    POST /demo/batches/{id}/cvat               send the batch to CVAT (when enabled)
    GET  /demo/timing ; POST /demo/timing      timed tasks of the pilot (one row per task)
    GET  /demo/timing.csv                      the pilot log, for `alce fit-pilot-seconds`

Uploaded images have no GT: the page shows estimates only. The stored evidence (policy
results, review-queue recall, failure slices, workload residuals) comes from the web bundle
written by `alce export-web-bundle` on the calibration split, never on final_test.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from alce.annotation.uploaded_batch import read_batch, save_batch
from alce.data.schema import ROUTE_ACCEPT, ROUTE_CORRECTION, ROUTE_MANUAL

BUNDLE_SUMMARY = "summary.json"
BUNDLE_RESIDUALS = "residuals.json"
TIMING_LOG = "pilot_log.csv"
TIMING_COLUMNS = (
    "recorded_at",
    "batch_id",
    "image_id",
    "source_name",
    "annotator",
    "task",
    "seconds",
    "flagged",
    "route",
    "predicted_seconds",
)
MAXIMUM_BATCH_IMAGES = 300
BATCH_PATTERN = r"batch-[a-f0-9]{32}"
IMAGE_PATTERN = r"[A-Za-z0-9_.-]{1,80}"


class NewBatch(BaseModel):
    name: str = Field(default="", max_length=80)


class TimedTask(BaseModel):
    batch_id: str
    image_id: str
    annotator: str = Field(min_length=1, max_length=40, pattern=r"^[A-Za-z0-9_. -]+$")
    task: Literal["quick_review", "correction", "manual"]
    seconds: float = Field(gt=0, le=4 * 3600)
    flagged: bool | None = None  # quick review: True = sent on to correction


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def finite_json(value):
    """The same structure with NaN and infinite numbers as None (browsers reject them)."""
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [finite_json(item) for item in value]
    if isinstance(value, float | np.floating) and not np.isfinite(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def read_bundle(directory: Path) -> tuple[dict, np.ndarray]:
    """(summary, calibration residuals in seconds); empty when no bundle was exported."""
    summary_path = Path(directory) / BUNDLE_SUMMARY
    if not summary_path.is_file():
        return {}, np.zeros(0)
    summary = finite_json(json.loads(summary_path.read_text(encoding="utf-8")))
    residuals_path = Path(directory) / BUNDLE_RESIDUALS
    residuals = (
        np.asarray(json.loads(residuals_path.read_text(encoding="utf-8")), dtype=np.float64)
        if residuals_path.is_file()
        else np.zeros(0)
    )
    return summary, residuals


def enrich_answer(answer: dict, warning_threshold: float) -> dict:
    """Missed-person warning and the predicted seconds of the chosen route (the workload rule:
    a quick review also pays the expected fix of a bad image)."""
    from alce.evaluation.workload import predicted_route_seconds
    from alce.simulator.cost import load_false_acceptance_penalty, load_quick_review

    critical = answer.get("p_critical_miss")
    estimates = pd.DataFrame(
        [
            {
                "cost_correction": answer["proxy_correction_seconds"],
                "cost_manual": answer["proxy_manual_seconds"],
                "p_bad": answer["p_bad"] if answer.get("p_bad") is not None else 1.0,
                "n_pred": answer["n_predictions"],
            }
        ]
    )
    seconds = predicted_route_seconds(
        estimates, [answer["route"]], load_quick_review(), load_false_acceptance_penalty()
    )[0]
    return {
        **answer,
        "missed_person_warning": critical is None or critical > warning_threshold,
        "predicted_route_seconds": float(seconds),
    }


def batch_view(batch: dict, residuals: np.ndarray, confidence: float = 0.9) -> dict:
    """Queue (warning first, then p_bad), route counts and the batch workload interval."""
    from alce.evaluation.workload import batch_total_interval

    analysed = [image for image in batch["images"] if image.get("answer")]
    queue = sorted(
        analysed,
        key=lambda image: (
            not image["answer"]["missed_person_warning"],
            -(image["answer"].get("p_bad") or 0.0),
            image["image_id"],
        ),
    )
    seconds = np.array([image["answer"]["predicted_route_seconds"] for image in analysed])
    interval = batch_total_interval(seconds, residuals, confidence) if len(seconds) else None
    by_route = {
        route: {
            "images": sum(image["answer"]["route"] == route for image in analysed),
            "predicted_seconds": float(
                sum(
                    image["answer"]["predicted_route_seconds"]
                    for image in analysed
                    if image["answer"]["route"] == route
                )
            ),
        }
        for route in (ROUTE_ACCEPT, ROUTE_CORRECTION, ROUTE_MANUAL)
    }
    always_correct = float(sum(image["answer"]["proxy_correction_seconds"] for image in analysed))

    def clean(value):
        return None if value is None or not np.isfinite(value) else float(value)

    return {
        "id": batch["id"],
        "name": batch.get("name", ""),
        "created_at": batch.get("created_at"),
        "image_count": len(batch["images"]),
        "failed": [
            {"image_id": image["image_id"], "error": image["error"]}
            for image in batch["images"]
            if image.get("error")
        ],
        "queue": [{"rank": rank, **summary_of(image)} for rank, image in enumerate(queue, start=1)],
        "by_route": by_route,
        "workload": None
        if interval is None
        else {
            "images": interval["images"],
            "predicted_seconds": clean(interval["predicted_seconds"]),
            "lower": clean(interval.get("lower")),
            "upper": clean(interval.get("upper")),
            "confidence": confidence,
            "always_correct_seconds": always_correct,
            "residuals_available": bool(len(residuals)),
        },
        "warnings": sum(image["answer"]["missed_person_warning"] for image in analysed),
        "cvat": batch.get("cvat"),
    }


def summary_of(image: dict) -> dict:
    answer = image["answer"]
    return {
        "image_id": image["image_id"],
        "source_name": image.get("source_name"),
        "width": image["width"],
        "height": image["height"],
        "route": answer["route"],
        "reason": answer["reason"],
        "p_bad": answer.get("p_bad"),
        "p_critical_miss": answer.get("p_critical_miss"),
        "effort_index": answer.get("effort_index"),
        "missed_person_warning": answer["missed_person_warning"],
        "n_predictions": answer["n_predictions"],
        "candidate_count": len(answer.get("candidate_boxes", [])),
        "predicted_route_seconds": answer["predicted_route_seconds"],
        "proxy_accept_seconds": answer.get("proxy_accept_seconds"),
        "proxy_correction_seconds": answer["proxy_correction_seconds"],
        "proxy_manual_seconds": answer["proxy_manual_seconds"],
    }


def read_timing_log(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=list(TIMING_COLUMNS))
    return pd.read_csv(path)


def timing_summary(log: pd.DataFrame) -> list[dict]:
    """Per task: measured against predicted seconds (simulated proxy) on the timed images."""
    rows = []
    for task, group in log.groupby("task"):
        measured = group["seconds"].astype(float)
        predicted = pd.to_numeric(group["predicted_seconds"], errors="coerce")
        rows.append(
            {
                "task": task,
                "count": int(len(group)),
                "measured_mean_seconds": float(measured.mean()),
                "predicted_mean_seconds": float(predicted.mean())
                if predicted.notna().any()
                else None,
                "flagged_share": float(group["flagged"].astype(float).mean())
                if task == "quick_review" and group["flagged"].notna().any()
                else None,
            }
        )
    return rows


def create_demo_router(
    engine: Callable[[], object],
    decode_upload: Callable[[bytes], tuple[bytes, str, tuple[int, int]]],
    data_directory: Path,
    bundle_directory: Path,
    cvat_enabled: bool = False,
) -> APIRouter:
    """`engine()` returns the loaded InferenceEngine; `decode_upload(content)` checks an
    uploaded file and returns (bytes to store, suffix, (width, height))."""
    from alce.configuration import load_configuration

    router = APIRouter(prefix="/demo")
    root = Path(data_directory) / "demo_batches"
    lock = Lock()
    warning_threshold = float(
        load_configuration("routing")["review_priority"]["missed_person_warning_threshold"]
    )

    def batch_directory(batch_id: str) -> Path:
        if not re.fullmatch(BATCH_PATTERN, batch_id):
            raise HTTPException(404, "Batch not found.")
        directory = root / batch_id
        if not (directory / "batch.json").is_file():
            raise HTTPException(404, "Batch not found.")
        return directory

    def find_image(batch: dict, image_id: str) -> dict:
        image = next((image for image in batch["images"] if image["image_id"] == image_id), None)
        if image is None:
            raise HTTPException(404, "Image not found.")
        return image

    @router.get("/summary")
    def summary() -> dict:
        from alce.service.web import cvat_availability

        bundle, residuals = read_bundle(bundle_directory)
        loaded = engine()
        return {
            "model_version": loaded.model_version,
            "detector_version": loaded.detector_version,
            "opinion_runs": list(getattr(loaded, "opinion_detectors", {})),
            "missed_person_warning_threshold": warning_threshold,
            "cvat": cvat_availability(cvat_enabled),
            "bundle": bundle or None,
            "residual_count": len(residuals),
        }

    @router.get("/batches")
    def batches() -> list[dict]:
        rows = []
        for path in sorted(root.glob("batch-*/batch.json"), reverse=True):
            batch = read_batch(path.parent)
            rows.append(
                {
                    "id": batch["id"],
                    "name": batch.get("name", ""),
                    "created_at": batch.get("created_at"),
                    "image_count": len(batch["images"]),
                    "sent_to_cvat": bool(batch.get("cvat")),
                }
            )
        return sorted(rows, key=lambda row: row["created_at"] or "", reverse=True)

    @router.post("/batches")
    def new_batch(body: NewBatch) -> dict:
        batch_id = "batch-" + uuid4().hex
        directory = root / batch_id
        directory.mkdir(parents=True)
        batch = {
            "id": batch_id,
            "name": body.name.strip(),
            "created_at": utc_now(),
            "cost_profile": None,
            "workflow": "routed",
            "finished": True,
            "images": [],
        }
        save_batch(directory, batch)
        return batch_view(batch, np.zeros(0))

    @router.get("/batches/{batch_id}")
    def batch(batch_id: str) -> dict:
        _, residuals = read_bundle(bundle_directory)
        return batch_view(read_batch(batch_directory(batch_id)), residuals)

    @router.post("/batches/{batch_id}/images")
    def upload(
        batch_id: str, image: Annotated[UploadFile, File(description="JPEG or PNG image")]
    ) -> dict:
        from alce.service.api import MAXIMUM_UPLOAD_BYTES, safe_image_id

        directory = batch_directory(batch_id)
        content = image.file.read(MAXIMUM_UPLOAD_BYTES + 1)
        if len(content) > MAXIMUM_UPLOAD_BYTES:
            raise HTTPException(413, "image larger than 25 MB")
        stored_bytes, suffix, size = decode_upload(content)
        with lock:
            batch = read_batch(directory)
            if batch.get("cvat") or batch.get("cvat_started_at"):
                raise HTTPException(409, "This batch was sent to CVAT; start a new batch.")
            if len(batch["images"]) >= MAXIMUM_BATCH_IMAGES:
                raise HTTPException(409, f"A batch holds at most {MAXIMUM_BATCH_IMAGES} images.")
            taken = {row["image_id"] for row in batch["images"]}
            stem = safe_image_id(image.filename, "image")
            image_id, counter = stem, 1
            while image_id in taken:
                counter += 1
                image_id = f"{stem}-{counter}"
            stored_name = image_id + suffix
            (directory / stored_name).write_bytes(stored_bytes)
            row = {
                "image_id": image_id,
                "source_name": Path(image.filename or "").name[:120],
                "stored_name": stored_name,
                "width": size[0],
                "height": size[1],
                "uploaded_at": utc_now(),
            }
            try:
                answer = engine().predict(directory / stored_name, image_id)
                row["answer"] = enrich_answer(answer, warning_threshold)
                row["error"] = None
            except (ValueError, OSError) as error:
                row["error"] = str(error)
            batch["images"].append(row)
            save_batch(directory, batch)
        if row["error"]:
            raise HTTPException(422, row["error"])
        return {**row, "batch_id": batch_id}

    @router.get("/batches/{batch_id}/images/{image_id}")
    def image_details(batch_id: str, image_id: str) -> dict:
        image = find_image(read_batch(batch_directory(batch_id)), image_id)
        return {**image, "batch_id": batch_id}

    @router.get("/batches/{batch_id}/files/{image_id}")
    def image_file(batch_id: str, image_id: str) -> FileResponse:
        directory = batch_directory(batch_id)
        image = find_image(read_batch(directory), image_id)
        return FileResponse(directory / image["stored_name"])

    @router.post("/batches/{batch_id}/cvat")
    def send_to_cvat(batch_id: str) -> dict:
        from alce.annotation.uploaded_batch import send_batch_to_cvat
        from alce.service.web import cvat_availability

        if cvat_availability(cvat_enabled) != "Configured":
            raise HTTPException(409, "CVAT is not configured on this server.")
        try:
            return send_batch_to_cvat(batch_directory(batch_id))
        except ValueError as error:
            raise HTTPException(409, str(error)) from error

    @router.get("/timing")
    def timing() -> dict:
        log = read_timing_log(root / TIMING_LOG)
        return {
            "rows": json.loads(log.tail(200).to_json(orient="records")),
            "summary": timing_summary(log),
        }

    @router.get("/timing.csv")
    def timing_file() -> FileResponse:
        path = root / TIMING_LOG
        if not path.is_file():
            raise HTTPException(404, "No timed task yet.")
        return FileResponse(path, media_type="text/csv", filename=TIMING_LOG)

    @router.post("/timing")
    def record_timing(body: TimedTask) -> dict:
        batch = read_batch(batch_directory(body.batch_id))
        image = find_image(batch, body.image_id)
        answer = image.get("answer")
        if answer is None:
            raise HTTPException(409, "This image has no analysis.")
        if body.task == "quick_review" and body.flagged is None:
            raise HTTPException(422, "A quick review needs flagged = true or false.")
        predicted = {
            "quick_review": answer.get("proxy_accept_seconds"),
            "correction": answer["proxy_correction_seconds"],
            "manual": answer["proxy_manual_seconds"],
        }[body.task]
        row = {
            "recorded_at": utc_now(),
            "batch_id": body.batch_id,
            # the original file stem: for BDD pilot images it is the image id the targets use
            "image_id": Path(image.get("source_name") or image["image_id"]).stem,
            "source_name": image.get("source_name"),
            "annotator": body.annotator.strip(),
            "task": body.task,
            "seconds": round(body.seconds, 2),
            "flagged": "" if body.flagged is None else int(body.flagged),
            "route": answer["route"],
            "predicted_seconds": predicted,
        }
        path = root / TIMING_LOG
        with lock:
            root.mkdir(parents=True, exist_ok=True)
            new_file = not path.is_file()
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=TIMING_COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
            with path.open("a", encoding="utf-8", newline="") as file:
                file.write(buffer.getvalue())
        return row

    return router
