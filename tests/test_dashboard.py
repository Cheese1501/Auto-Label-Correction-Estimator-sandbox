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
    "Tổng quan",
    "Xem từng ảnh",
    "Đánh giá offline",
    "Thí nghiệm",
    "Xử lý theo lô",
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


def analysis_button(application):
    [analyse] = [button for button in application.button if button.label == "Phân tích ảnh"]
    return analyse


def route_cards(application) -> list[str]:
    return [item.value for item in application.markdown if 'class="alce-route"' in item.value]


def test_analysis_page_waits_for_a_click(dashboard_environment):
    application = streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=60)
    application.run()
    assert not application.exception
    assert any("Đã kết nối API" in item.value for item in application.markdown)
    # a sample image is chosen but nothing is analysed before the click
    assert not analysis_button(application).disabled
    assert not route_cards(application)
    assert any("Phân tích ảnh" in item.value for item in application.info)


def test_analysis_page_analyses_a_test_image(dashboard_environment):
    application = streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=60)
    application.run()
    analysis_button(application).click().run()
    assert not application.exception and not application.error
    [card] = route_cards(application)
    assert any(name in card for name in ("Giữ nguyên", "Sửa nhãn", "Gán nhãn từ đầu"))
    costs = [item.value for item in application.markdown if 'class="alce-costs"' in item.value]
    assert costs and "giây" in costs[0] and "Gán từ đầu" in costs[0]
    labels = {item.label for item in application.expander}
    assert {"Chi tiết phân tích", "Phản hồi API (JSON)"} <= labels
    # the result was live, not the stored sample
    assert not any("KẾT QUẢ MẪU" in item.value for item in application.markdown)


def test_analysis_page_without_api_offers_only_the_stored_sample(dashboard_environment):
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("ALCE_API_URL", f"http://127.0.0.1:{free_port()}")
    try:
        application = streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=60)
        application.run()
        assert application.warning and "Chưa kết nối được API" in application.warning[0].value
        analysis_button(application).click().run()
        assert not application.exception
        stored = any("KẾT QUẢ MẪU" in item.value for item in application.markdown)
        missing = any("Không có kết quả tính sẵn" in item.value for item in application.warning)
        assert stored or missing
        # uploads need the API: the button stays disabled
        [source] = [radio for radio in application.radio if radio.label == "Nguồn ảnh"]
        source.set_value("Tải ảnh lên").run()
        assert analysis_button(application).disabled
    finally:
        monkeypatch.undo()
