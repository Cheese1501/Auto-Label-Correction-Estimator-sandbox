"""Internal HTTP API (PROJECT_PLAN §9.3, step 1): `alce serve` after `pip install -e .[api]`.

    GET  /health            loaded model versions
    POST /predict           multipart image (+ optional image_id, cost_profile) -> §9.3 JSON
    GET  /metrics?split=    stored evaluation report (policy results, estimator metrics,
                            paired comparisons, compute cost, sensitivity summaries)

Public demo (`alce serve --public-demo`): only the endpoints the React demo needs, nothing stored
on the server, no dataset browsing; the built frontend is served at / and the API also under /api.

    GET  /web/demo/policy   thresholds of the locked policy
    GET  /web/demo/samples  always empty (no BDD100K images are published)
    POST /web/predict       like /predict, plus the web display fields; web_id is null
    POST /web/cvat/package  zip to open the image and its pre-labels in the visitor's own CVAT

The engine is loaded once at start-up. Nothing here reads GT: /metrics only serves the reports
that `alce evaluate` and `alce sensitivity` already wrote.
"""

from __future__ import annotations

import io
import json
import re
import tempfile
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError

from alce.service.inference import InferenceEngine
from alce.service.schema import BinaryPrediction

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
    engine_loader: Callable[[], InferenceEngine],
    experiments_directory: Path | None = None,
    web_directory: Path | None = None,
    cvat_enabled: bool = False,
    jev_enabled: bool = False,
    binary: bool = False,
    public_demo: bool = False,
    frontend_directory: Path | None = None,
) -> FastAPI:
    """`engine_loader` runs once at start-up (tests pass an engine with fake models).

    public_demo serves the demo endpoints without web_directory (no stored uploads, no CVAT or
    Jev calls from the server); frontend_directory (a `vite build` output) is served at /."""
    if public_demo and (web_directory is not None or cvat_enabled or jev_enabled or binary):
        raise ValueError("the public demo serves the three-route policy without web extensions")
    state: dict = {}
    engine_lock = threading.Lock()  # one image at a time through the detector and estimator

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["engine"] = engine_loader()
        yield
        state.clear()

    app = FastAPI(
        title="ALCE internal API",
        description="Pre-label quality, simulated correction cost and route for one image.",
        lifespan=lifespan,
        **({"docs_url": None, "redoc_url": None, "openapi_url": None} if public_demo else {}),
    )

    def experiments() -> Path:
        if experiments_directory is not None:
            return Path(experiments_directory)
        from alce.configuration import resolve_path

        return resolve_path("experiments")

    if web_directory is not None:
        from alce.service.jev import WebJevReview
        from alce.service.web import ResearchData, create_web_router, cvat_availability

        web_data = ResearchData(Path(web_directory), experiments(), binary=binary)
        jev = WebJevReview(web_data) if jev_enabled else None
        app.include_router(create_web_router(web_data, cvat_enabled, jev))

    @app.get("/health")
    def health() -> dict:
        engine: InferenceEngine = state["engine"]
        return {
            "status": "ok",
            "model_version": engine.model_version,
            "detector_version": engine.detector_version,
            "uses_dinov3": engine.dinov3_runner is not None,
            "experiment_version": "v3" if binary else "legacy",
            **(
                {
                    "web_extensions": True,
                    "cvat": cvat_availability(cvat_enabled),
                    "jev": "Disabled"
                    if jev is None
                    else "Configured"
                    if jev.configured()
                    else "Unavailable",
                    "jev_sends_image": jev.settings.send_image if jev is not None else False,
                }
                if web_directory is not None
                else {}
            ),
            **({"public_demo": True, "cvat": "LocalPackage"} if public_demo else {}),
        }

    @app.post("/predict", response_model=BinaryPrediction if binary else None)
    def predict(
        image: Annotated[UploadFile, File(description="JPEG or PNG image")],
        image_id: Annotated[str | None, Form()] = None,
        cost_profile: Annotated[str | None, Form()] = None,
    ) -> dict:
        return predict_upload(image, image_id, cost_profile)

    def predict_upload(
        image: UploadFile, image_id: str | None, cost_profile: str | None, web_id: str | None = None
    ) -> dict:
        return analyse_upload(image, image_id, cost_profile, web_id)[0]

    def analyse_upload(
        image: UploadFile, image_id: str | None, cost_profile: str | None, web_id: str | None = None
    ) -> tuple[dict, bytes, str, tuple[int, int]]:
        """Answer, the analysed image bytes, their suffix and size (EXIF orientation applied)."""
        content = image.file.read(MAXIMUM_UPLOAD_BYTES + 1)
        if len(content) > MAXIMUM_UPLOAD_BYTES:
            raise HTTPException(413, "image larger than 25 MB")
        try:
            with Image.open(io.BytesIO(content)) as opened:
                image_format = opened.format
                size = opened.size
                opened.verify()
        except (UnidentifiedImageError, OSError) as error:
            raise HTTPException(400, "not a readable image") from error
        if image_format not in IMAGE_FORMATS:
            raise HTTPException(415, f"only JPEG or PNG, got {image_format}")
        engine: InferenceEngine = state["engine"]
        if image_id and not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", image_id):
            raise HTTPException(400, "invalid image_id")
        identifier = image_id or safe_image_id(image.filename, "uploaded_image")
        with tempfile.TemporaryDirectory() as directory:
            # PIL statistics, detector, browser and CVAT must share the same pixel axes.
            # Leave ordinary files byte-for-byte intact. Normalize only oriented inputs.
            with Image.open(io.BytesIO(content)) as decoded:
                if decoded.getexif().get(274, 1) in (2, 3, 4, 5, 6, 7, 8):
                    normalized = ImageOps.exif_transpose(decoded).convert("RGB")
                    size = normalized.size
                    path = Path(directory) / "image.png"
                    normalized.save(path)
                else:
                    path = Path(directory) / ("image" + IMAGE_FORMATS[image_format])
                    path.write_bytes(content)
            try:
                with engine_lock:
                    answer = engine.predict(path, identifier, cost_profile)
            except (KeyError, FileNotFoundError) as error:
                raise HTTPException(400, f"unknown cost profile {cost_profile}") from error
            except ValueError as error:  # e.g. a direct estimator asked for another profile
                raise HTTPException(400, str(error)) from error
            if web_id is not None:
                from alce.service.web import persist_prediction, prediction_difficulty

                answer = {
                    **answer,
                    "web_id": web_id,
                    "uses_dinov3": engine.dinov3_runner is not None,
                    **(
                        {"estimated_object_count": answer["estimated_gt_count"]}
                        if binary
                        else prediction_difficulty(answer)
                    ),
                }
                persist_prediction(web_data.uploads, web_id, path, answer, size)
            return answer, path.read_bytes(), path.suffix, size

    if web_directory is not None:

        @app.post("/web/predict", response_model=BinaryPrediction if binary else None)
        def web_predict(
            image: Annotated[UploadFile, File(description="JPEG or PNG image")],
            cost_profile: Annotated[str | None, Form()] = None,
        ) -> dict:
            return predict_upload(image, None, cost_profile, "upload-" + uuid4().hex)

    if public_demo:
        register_public_demo(app, analyse_upload, binary)

    @app.get("/metrics")
    def metrics(split: SplitWithReport = "final_test") -> dict:
        try:
            if binary:
                report = experiments() / "v3" / split / "report.json"
                if not report.is_file():
                    raise FileNotFoundError(
                        f"no evaluation for {split}: run python -m alce.evaluation.binary_v3"
                    )
                return json.loads(report.read_text(encoding="utf-8"))
            return read_metrics(experiments(), split)
        except FileNotFoundError as error:
            raise HTTPException(404, str(error)) from error

    if frontend_directory is not None:
        register_frontend(app, Path(frontend_directory))
    return app


def register_public_demo(app: FastAPI, analyse_upload: Callable, binary: bool) -> None:
    """Demo endpoints of the public site: the answer is returned, never stored."""
    from alce.annotation.local_cvat_package import build_local_cvat_package
    from alce.service.web import demo_policy_summary, prediction_difficulty

    @app.get("/web/demo/policy")
    def demo_policy() -> dict:
        from alce.configuration import resolve_path

        path = resolve_path("models") / "policy" / "locked_policy.json"
        if not path.is_file():
            raise HTTPException(404, "no locked policy")
        return demo_policy_summary(json.loads(path.read_text(encoding="utf-8")))

    @app.get("/web/demo/samples")
    def demo_samples() -> dict:
        return {"samples": []}

    @app.post("/web/predict")
    def public_predict(
        image: Annotated[UploadFile, File(description="JPEG or PNG image")],
    ) -> dict:
        answer = analyse_upload(image, None, None)[0]
        return {**answer, "web_id": None, "uses_dinov3": False, **prediction_difficulty(answer)}

    @app.post("/web/cvat/package")
    def cvat_package(
        image: Annotated[UploadFile, File(description="JPEG or PNG image")],
    ) -> Response:
        answer, content, suffix, (width, height) = analyse_upload(image, None, None)
        answer = {**answer, **prediction_difficulty(answer)}
        name = safe_image_id(image.filename, "image")
        archive = build_local_cvat_package(content, name + suffix, width, height, answer)
        return Response(
            archive,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="alce-cvat-{name}.zip"'},
        )


def register_frontend(app: FastAPI, directory: Path) -> None:
    """Serve a `vite build` output: files as they are, any other GET path -> index.html (the
    React router handles /results, /how-it-works, ...). Registered last, after the API."""
    from fastapi.staticfiles import StaticFiles

    root = directory.resolve()
    index = root / "index.html"
    if not index.is_file():
        raise FileNotFoundError(f"{index} is missing: run `npm run build` in frontend/")
    if (root / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=root / "assets"), name="frontend-assets")

    @app.get("/{requested:path}", include_in_schema=False)
    def frontend(requested: str):
        candidate = (root / requested).resolve()
        if requested and candidate.is_relative_to(root) and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(index)


class StripApiPrefix:
    """ASGI wrapper: /api/... reaches the app as /... (the frontend calls /api, as with the Vite
    proxy in development), so one process serves both the page and the API."""

    def __init__(self, application) -> None:
        self.application = application

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] in ("http", "websocket"):
            path = scope["path"]
            if path == "/api" or path.startswith("/api/"):
                stripped = path[4:] or "/"
                scope = {**scope, "path": stripped, "raw_path": stripped.encode()}
        await self.application(scope, receive, send)
