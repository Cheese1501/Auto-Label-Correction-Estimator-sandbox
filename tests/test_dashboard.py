"""Every dashboard page renders, and the live demo gets an answer from the API.

Needs the dashboard and api extras (skipped in CI, which installs .[dev] only).
"""

import socket
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
pytest.importorskip("requests")
uvicorn = pytest.importorskip("uvicorn")

from alce.service.api import create_app  # noqa: E402
from test_service import served, workspace  # noqa: E402, F401  (module fixtures)

DASHBOARD = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")
STORED_PAGES = (
    ("overview", "Tổng quan"),
    ("history", "Ảnh đã phân tích"),
    ("evaluation", "Đối chiếu nhãn gốc"),
    ("experiments", "Thí nghiệm"),
    ("batch", "Lô gán nhãn"),
    ("review", "Hàng đợi kiểm tra & nhóm ảnh khó"),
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


@pytest.mark.parametrize(("page_id", "title"), STORED_PAGES)
def test_stored_output_pages_render(dashboard_environment, page_id, title):
    application = streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=60)
    application.run()
    application.sidebar.button(key=f"navigate_{page_id}").click().run()
    assert not application.exception, [item.value for item in application.exception]
    assert application.title[0].value == title
    assert application.sidebar.button(key=f"navigate_{page_id}").proto.type == "primary"


def analysis_button(application):
    [analyse] = [button for button in application.button if button.label == "Phân tích ảnh"]
    return analyse


def route_cards(application) -> list[str]:
    return [item.value for item in application.markdown if 'class="alce-route"' in item.value]


def test_analysis_page_waits_for_a_click(dashboard_environment):
    application = streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=60)
    application.run()
    application.sidebar.button(key="navigate_analysis").click().run()
    assert not application.exception
    assert any("Đã kết nối API" in item.value for item in application.markdown)
    # a sample image is chosen but nothing is analysed before the click
    assert not analysis_button(application).disabled
    assert not route_cards(application)
    assert any("Phân tích ảnh" in item.value for item in application.info)


def test_analysis_page_analyses_a_test_image(dashboard_environment):
    application = streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=60)
    application.run()
    application.sidebar.button(key="navigate_analysis").click().run()
    analysis_button(application).click().run()
    assert not application.exception and not application.error
    [card] = route_cards(application)
    assert any(name in card for name in ("Duyệt nhanh", "Sửa nhãn", "Gán nhãn từ đầu"))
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
        application.sidebar.button(key="navigate_analysis").click().run()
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


def test_demo_opens_sample_batch_and_compares_to_ground_truth(dashboard_environment, monkeypatch):
    from alce.annotation import uploaded_batch

    staged = []

    def capture_sample_batch(directory, sandbox):
        assert sandbox is True
        staged.append(uploaded_batch.read_batch(directory))

    monkeypatch.setattr(uploaded_batch, "send_batch_to_cvat", capture_sample_batch)
    application = streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=60).run()
    application.sidebar.button(key="navigate_batch").click().run()
    assert not application.exception, [item.value for item in application.exception]
    assert application.title[0].value == "Lô gán nhãn"
    assert application.sidebar.button(key="navigate_batch").proto.type == "primary"
    assert route_cards(application)
    assert not application.file_uploader
    assert any("Công sửa dự kiến:" in item.value for item in application.markdown)
    assert not any("Đề xuất theo nhãn chuẩn:" in item.value for item in application.markdown)

    application.toggle(key="demo_reference").set_value(True).run()
    assert not application.exception, [item.value for item in application.exception]
    assert any("Đề xuất theo nhãn chuẩn:" in item.value for item in application.markdown)

    application.button(key="send_demo_batch").click().run()
    assert not application.exception, [item.value for item in application.exception]
    assert not application.error, [item.value for item in application.error]
    [batch] = staged
    assert batch["finished"] and len(batch["images"]) == len(application.dataframe[0].value)
    assert all("prelabels" in image["answer"] for image in batch["images"])


def test_uploaded_batch_saves_multiple_results_and_reuses_cvat_tasks(
    dashboard_environment, monkeypatch
):
    from alce.annotation import uploaded_batch
    from alce.annotation.formats import FrameMapping
    from alce.configuration import resolve_path

    sent_plans = []

    class FakeCvatAdapter:
        def __init__(self, client, settings, project_name):
            assert project_name == settings.sandbox_project_name

        def create_routed_tasks(self, plans, boxes, sizes):
            sent_plans.extend(plans)
            return [
                FrameMapping(image_id, 1, index, 2, plan.route, "pending_correction")
                for plan in plans
                for index, image_id in enumerate(plan.image_ids)
            ]

        def sync_task_status(self, names):
            assert names == [plan.name for plan in sent_plans]
            return pd.DataFrame([{"task_id": 1, "job_id": 2, "state": "completed"}])

    monkeypatch.setattr(uploaded_batch, "CvatAdapter", FakeCvatAdapter)
    monkeypatch.setattr(uploaded_batch, "connect_to_cvat", lambda url: nullcontext())

    image_directory = Path(__file__).parent / "fixtures" / "bdd" / "images"
    images = sorted(image_directory.glob("*.jpg"))[:2]
    application = streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=60).run()
    application.sidebar.button(key="navigate_batch").click().run()
    application.button_group(key="batch_view").set_value("upload").run()
    application.selectbox[0].set_value("always_correct")
    application.file_uploader(key="batch_uploads").set_value(
        [("same-name.jpg", image.read_bytes(), "image/jpeg") for image in images]
        + [("broken.png", b"not an image", "image/png")]
    )
    next(button for button in application.button if button.label == "Phân tích lô").click().run()
    assert not application.exception and not application.error

    root = resolve_path("data") / "uploaded_batches"
    [directory] = list(root.iterdir())
    batch = uploaded_batch.read_batch(directory)
    assert batch["finished"] and sum(bool(image.get("answer")) for image in batch["images"]) == 2
    assert batch["images"][-1]["error"] and not batch["images"][-1].get("stored_name")
    assert batch["images"][0]["stored_name"] != batch["images"][1]["stored_name"]

    application.button(key=f"send_cvat_{batch['id']}").click().run()
    assert not application.exception and not application.error
    assert len(sent_plans) == 1 and sent_plans[0].import_prelabels
    assert len(sent_plans[0].image_ids) == 2
    assert uploaded_batch.send_batch_to_cvat(directory, sandbox=True)["tasks"][0]["id"] == 1
    assert len(sent_plans) == 1

    application.button(key=f"refresh_cvat_{batch['id']}").click().run()
    assert not application.exception and not application.error
    assert uploaded_batch.read_batch(directory)["cvat"]["jobs"][0]["state"] == "completed"

    inputs = {widget.label: widget for widget in application.number_input}
    inputs["Số phút thao tác"].set_value(3.0)
    inputs["Ảnh đã duyệt"].set_value(2)
    inputs["Ảnh đạt ngay lần đầu"].set_value(1)
    inputs["Ảnh phải mở lại để sửa"].set_value(1)
    next(button for button in application.button if button.label == "Lưu kết quả").click().run()
    assert not application.exception and not application.error
    assert uploaded_batch.read_batch(directory)["review"]["first_pass"] == 1


DEMO_PAGES = (
    ("demo", "Hệ thống tự đánh giá nhãn ảnh"),
    ("retake", "Retake: trước và sau"),
    ("results", "Kết quả mô hình"),
    ("evidence", "Cách tính & dẫn chứng"),
)


@pytest.mark.parametrize(("page_id", "title"), DEMO_PAGES)
def test_presentation_pages_render(dashboard_environment, page_id, title):
    """The demo opens first; the reference pages render with or without data/demo/*.json."""
    application = streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=60)
    application.run()
    if page_id != "demo":
        application.sidebar.button(key=f"navigate_{page_id}").click().run()
    assert not application.exception, [item.value for item in application.exception]
    assert application.title[0].value == title


def test_demo_page_analyses_a_sample_and_sends_it_to_cvat(dashboard_environment, monkeypatch):
    """Analyse a sample through the API, then hand it to a fake CVAT: one routed image, no GT."""
    from alce.annotation import uploaded_batch

    sent = []

    def fake_send_batch_to_cvat(directory, sandbox=False):
        batch = uploaded_batch.read_batch(directory)
        sent.append(batch)
        return {
            "url": "http://cvat.test",
            "images": [{"image_id": "image_000001", "task_id": 7, "job_id": 11}],
        }

    monkeypatch.setattr(uploaded_batch, "send_batch_to_cvat", fake_send_batch_to_cvat)
    application = streamlit_testing.AppTest.from_file(DASHBOARD, default_timeout=60).run()
    next(button for button in application.button if button.label == "Chọn ảnh này").click().run()
    next(button for button in application.button if button.label == "Phân tích ảnh").click().run()
    assert not application.exception, [item.value for item in application.exception]
    send = [button for button in application.button if button.label == "Gửi ảnh này sang CVAT"]
    if not send:  # an ACCEPT answer is never sent to CVAT
        return
    send[0].click().run()
    assert not application.exception, [item.value for item in application.exception]
    assert len(sent) == 1
    image = sent[0]["images"][0]
    assert image["answer"]["route"] in ("CORRECTION", "MANUAL")
    assert not {"n_add", "oracle_route", "proxy_corr"} & set(image["answer"])
