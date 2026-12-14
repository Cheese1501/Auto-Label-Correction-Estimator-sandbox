"""One process for the hosted demo: the API under /api and the built React frontend at /.

The frontend calls `/api/...` (the Vite dev server rewrites that prefix the same way), so the
built `frontend/dist` works unchanged. Unknown paths outside /api return index.html (the
React router handles them). With a password, every request needs HTTP Basic auth (any user
name): the browser asks once and sends it again for the API calls of the same origin.
"""

from __future__ import annotations

import base64
import hmac
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

REALM = 'Basic realm="ALCE demo", charset="UTF-8"'


def password_matches(header: str | None, password: str) -> bool:
    if not header or not header.startswith("Basic "):
        return False
    try:
        decoded = base64.b64decode(header[6:], validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return False
    _, _, given = decoded.partition(":")
    return hmac.compare_digest(given.encode(), password.encode())


def create_production_app(
    api: FastAPI, static_directory: Path | None, password: str | None = None
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # a mounted app's start-up does not run by itself: load the engine here
        async with api.router.lifespan_context(api):
            yield

    app = FastAPI(
        title="ALCE demo", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan
    )

    @app.middleware("http")
    async def require_password(request: Request, call_next):
        # /healthz stays open for the platform's probe
        if (
            password
            and request.url.path != "/healthz"
            and not password_matches(request.headers.get("authorization"), password)
        ):
            return Response(status_code=401, headers={"WWW-Authenticate": REALM})
        return await call_next(request)

    @app.get("/healthz")
    def health_probe() -> dict:
        return {"status": "ok"}

    app.mount("/api", api)
    if static_directory is not None:
        static_directory = Path(static_directory)
        index = static_directory / "index.html"
        if not index.is_file():
            raise FileNotFoundError(f"{index} missing: run `npm run build` in frontend/")
        app.mount("/assets", StaticFiles(directory=static_directory / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def frontend(path: str):
            candidate = (static_directory / path).resolve()
            if (
                path
                and candidate.is_file()
                and candidate.is_relative_to(static_directory.resolve())
            ):
                return FileResponse(candidate)
            return FileResponse(index)

    return app
