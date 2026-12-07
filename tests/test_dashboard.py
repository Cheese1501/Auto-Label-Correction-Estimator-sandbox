"""Every dashboard page renders, and the live demo gets an answer from the API.

Needs the dashboard and api extras (skipped in CI, which installs .[dev] only).
"""

import socket
import threading
import time
from pathlib import Path

import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
pytest.importorskip("requests")
uvicorn = pytest.importorskip("uvicorn")

from alce.service.api import create_app  # noqa: E402
from test_service import served, workspace  # noqa: E402, F401  (module fixtures)

DASHBOARD = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")
STORED_PAGES = (
    "Overview",
    "Image inspection",
    "Offline evaluation",
    "Experiments",
    "Batch inference",
)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(scope="module")
def dashboard_environment(served):  # noqa: F811
    root, engine = served
    port = free_port()
    monkeypatch = pytest.MonkeyPatch()
    for key, folder in (("DATA", "data"), ("MODELS", "models"), ("EXPERIMENTS", "experiments")):
        monkeypatch.setenv(f"ALCE_PATH_{key}", str(root / folder))
    monkeypatch.setenv("ALCE_API_URL", f"http://127.0.0.1:{port}")
    from test_pipeline_end_to_end import run

    run(["decide"], root, monkeypatch)
    server = uvicorn.Server(
        uvicorn.Config(create_app(lambda: engine), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield
    server.should_exit = True
    thread.join(timeout=5)
    monkeypatch.undo()


@pytest.mark.parametrize("page", STORED_PAGES)
def test_stored_output_pages_render(dashboard_environment, page):
    application = streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=60)
    application.run()
    application.sidebar.radio[0].set_value(page).run()
    assert not application.exception, [item.value for item in application.exception]


def test_live_demo_analyses_a_test_image(dashboard_environment):
    application = streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=60)
    application.run()
    assert application.success and "API ready" in application.success[0].value
    [image_source] = [radio for radio in application.radio if radio.label == "Image"]
    image_source.set_value("BDD test image").run()
    [analyse] = [button for button in application.button if button.label == "Analyse"]
    analyse.click().run()
    assert not application.exception and not application.error
    route_lines = [item.value for item in application.markdown if item.value.startswith("## ")]
    assert route_lines and any(
        route in route_lines[0] for route in ("ACCEPT", "CORRECTION", "MANUAL")
    )
    labels = {item.label for item in application.expander}
    assert "API response (JSON)" in labels
