"""Internal HTTP API (PROJECT_PLAN §9.3, step 1): `alce serve` after `pip install -e .[api]`.

    GET  /health            loaded model versions
    POST /predict           multipart image (+ optional image_id, cost_profile) -> §9.3 JSON
    GET  /metrics?split=    stored evaluation report (policy results, estimator metrics,
                            paired comparisons, compute cost, sensitivity summaries)

The engine is loaded once at start-up. Nothing here reads GT: /metrics only serves the reports
that `alce evaluate` and `alce sensitivity` already wrote.
"""

from __future__ import annotations

import io
import json
import re
import tempfile
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from alce.service.inference import InferenceEngine

MAXIMUM_UPLOAD_BYTES = 25 * 1024 * 1024
IMAGE_FORMATS = {"JPEG": ".jpg", "PNG": ".png"}
SplitWithReport = Literal["final_test", "estimator_val", "calibration"]


def safe_image_id(file_name: str | None, fallback: str) -> str:
    stem = Path(file_name or "").stem
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", stem)[:80]
    return cleaned or fallback


def read_metrics(experiments_directory: Path, split: str) -> dict:
    directory = Path(experiments_directory) / split
    results_path = directory / "policy_results.csv"
    if not results_path.is_file():
        raise FileNotFoundError(f"no evaluation for {split}: run `alce evaluate --split {split}`")
    results = pd.read_csv(results_path)
    body: dict = {
        "split": split,
        "policy_results": json.loads(results.to_json(orient="records")),
    }
    report_path = directory / "report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for key in ("evaluated_at", "estimator_metrics", "paired_comparisons", "compute"):
            body[key] = report.get(key)
        body["locked_variant"] = (report.get("locked_policy") or {}).get("variant")
        body["disclaimer"] = report.get("disclaimer")
    sensitivity = directory / "sensitivity"
    body["sensitivity"] = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(sensitivity.glob("summary_*.json"))
    }
    return body


def create_app(
    engine_loader: Callable[[], InferenceEngine], experiments_directory: Path | None = None
) -> FastAPI:
    """`engine_loader` runs once at start-up (tests pass an engine with fake models)."""
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["engine"] = engine_loader()
        yield
        state.clear()

    app = FastAPI(
        title="ALCE internal API",
        description="Pre-label quality, simulated correction cost and route for one image.",
        lifespan=lifespan,
    )

    def experiments() -> Path:
        if experiments_directory is not None:
            return Path(experiments_directory)
        from alce.configuration import resolve_path

        return resolve_path("experiments")

    @app.get("/health")
    def health() -> dict:
        engine: InferenceEngine = state["engine"]
        return {
            "status": "ok",
            "model_version": engine.model_version,
            "detector_version": engine.detector_version,
            "uses_dinov3": engine.dinov3_runner is not None,
        }

    @app.post("/predict")
    def predict(
        image: Annotated[UploadFile, File(description="JPEG or PNG image")],
        image_id: Annotated[str | None, Form()] = None,
        cost_profile: Annotated[str | None, Form()] = None,
    ) -> dict:
        content = image.file.read(MAXIMUM_UPLOAD_BYTES + 1)
        if len(content) > MAXIMUM_UPLOAD_BYTES:
            raise HTTPException(413, "image larger than 25 MB")
        try:
            with Image.open(io.BytesIO(content)) as opened:
                image_format = opened.format
                opened.verify()
        except (UnidentifiedImageError, OSError) as error:
            raise HTTPException(400, "not a readable image") from error
        if image_format not in IMAGE_FORMATS:
            raise HTTPException(415, f"only JPEG or PNG, got {image_format}")
        engine: InferenceEngine = state["engine"]
        identifier = image_id or safe_image_id(image.filename, "uploaded_image")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / f"{identifier}{IMAGE_FORMATS[image_format]}"
            path.write_bytes(content)
            try:
                return engine.predict(path, identifier, cost_profile)
            except (KeyError, FileNotFoundError) as error:
                raise HTTPException(400, f"unknown cost profile {cost_profile}") from error
            except ValueError as error:  # e.g. a direct estimator asked for another profile
                raise HTTPException(400, str(error)) from error

    @app.get("/metrics")
    def metrics(split: SplitWithReport = "final_test") -> dict:
        try:
            return read_metrics(experiments(), split)
        except FileNotFoundError as error:
            raise HTTPException(404, str(error)) from error

    return app
