"""ALCE dashboard (PROJECT_PLAN §9.1), Vietnamese interface.

Run `streamlit run dashboard/app.py` from the repository root (it reads `.streamlit/config.toml`
for the theme) after `pip install -e .[dashboard]`.

The main page "Phân tích ảnh" sends one image to the internal API (`alce serve`, address in
ALCE_API_URL, default http://127.0.0.1:8000), which runs the locked pipeline. When the API is not
answering, a BDD sample can still show its stored decision from `alce decide`, labelled "Kết quả
mẫu". The other pages read only stored outputs (decisions, predictions, policy results,
sensitivity); the dashboard never runs a model itself. GT appears only on the offline-evaluation
page and in the clearly marked offline check of a BDD sample.
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import math
import os
import sys
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pyarrow.parquet as parquet
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from alce.annotation.cvat_adapter import CvatSettings
from alce.annotation.uploaded_batch import (
    analyse_batch,
    assignment_route,
    cvat_destination,
    read_batch,
    record_batch_review,
    refresh_cvat_status,
    save_batch,
    send_batch_to_cvat,
    utc_now,
)
from alce.configuration import load_configuration, resolve_path
from alce.data.schema import BDD_CLASSES, ROUTES

API_URL = os.environ.get("ALCE_API_URL", "http://127.0.0.1:8000").rstrip("/")
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
MAXIMUM_UPLOAD_BYTES = 25 * 1024 * 1024  # same limit as the API
SAMPLE_IMAGE_LIMIT = 300
DEMO_IMAGE_COUNT = 6
DISCLAIMER = (
    "Thời gian là giây mô phỏng, tính từ số thao tác sửa theo bảng đơn giá giả định; "
    "không phải thời gian người gán nhãn đo được."
)
NO_DATA = "Chưa có dữ liệu"

ROUTE_LABELS = {"ACCEPT": "Duyệt nhanh", "CORRECTION": "Sửa nhãn", "MANUAL": "Gán nhãn từ đầu"}
BATCH_ROUTE_LABELS = {**ROUTE_LABELS, "ACCEPT": "Kiểm tra nhanh"}
BATCH_WORKFLOWS = {
    "alce": "Phân luồng bằng ALCE",
    "always_correct": "Đối chứng · luôn kiểm tra và sửa",
}
PROFILE_LABELS = {"base_v1": "Tiêu chuẩn", "fast": "Thao tác nhanh", "careful": "Cẩn thận"}
OPERATION_LABELS = {
    "add": "Thêm khung bị sót",
    "delete": "Xóa khung thừa",
    "resize": "Chỉnh khung lệch",
    "relabel": "Đổi lớp sai",
}
CLASS_LABELS = {
    "pedestrian": "người đi bộ",
    "rider": "người lái xe",
    "car": "ô tô",
    "truck": "xe tải",
    "bus": "xe buýt",
    "train": "tàu hỏa",
    "motorcycle": "xe máy",
    "bicycle": "xe đạp",
    "traffic light": "đèn giao thông",
    "traffic sign": "biển báo",
}
BOX_COLOR = "#F59E0B"  # amber outline, visible on day and night road scenes
PAGES = {
    "demo": "Phân tích ảnh + CVAT",
    "retake": "Số liệu: Retake trước và sau",
    "results": "Số liệu: Kết quả mô hình",
    "evidence": "Số liệu: Cách tính & dẫn chứng",
    "batch": "Lô gán nhãn",
    "review": "Hàng đợi kiểm tra & nhóm ảnh khó",
    "analysis": "Kiểm tra ảnh",
    "history": "Ảnh đã phân tích",
    "overview": "Tổng quan",
    "evaluation": "Đối chiếu nhãn gốc",
    "experiments": "Thí nghiệm",
}
SPLIT_LABELS = {
    "final_test": "final_test (tập kiểm tra cuối)",
    "calibration": "calibration (tập hiệu chỉnh)",
    "estimator_val": "estimator_val (tập chọn tham số)",
}

STYLES = """
<style>
:root {
  --alce-border: #D8DFD4;
  --alce-muted: #4F6157;
  --alce-primary: #30604F;
}
.block-container { max-width: 1280px; padding-top: clamp(2rem, 5vw, 4rem); }
h1 { font-size: clamp(1.8rem, 4vw, 2.65rem) !important; font-weight: 650 !important;
  letter-spacing: -0.04em; }
h2 { font-size: 1.25rem !important; font-weight: 600 !important; }
h3 { font-size: 1.05rem !important; font-weight: 600 !important; }
*:focus-visible { outline: 2px solid var(--alce-primary) !important; outline-offset: 2px; }
.alce-lead { color: var(--alce-muted); margin: -0.25rem 0 0.65rem; line-height: 1.6; }
[data-testid="stVerticalBlockBorderWrapper"] > div { border-radius: 1.1rem; }
.st-key-image_controls button[kind="primary"] { min-height: 2.85rem; padding-inline: 1.35rem; }
.st-key-image_controls button[kind="primary"]:hover:not(:disabled) { background: #244C3D; }
.st-key-image_workspace [data-testid="stImage"] img { border-radius: 1rem; }
.st-key-page_navigation [data-testid="stVerticalBlock"] { gap: 0.35rem; }
.st-key-page_navigation button {
  min-height: 2.75rem; justify-content: flex-start; text-align: left;
  padding-inline: 0.9rem; border-radius: 0.85rem;
}
.st-key-page_navigation button[kind="secondary"] { background: #F7F9F3; color: #34483E; }
.st-key-page_navigation button[kind="secondary"]:hover { background: #D8E4D8; color: #26372E; }
.st-key-page_navigation button[kind="primary"] { font-weight: 650; }
.alce-status { font-size: 0.875rem; color: var(--alce-muted); }
.alce-status strong { color: var(--alce-primary); }
.alce-tag {
  display: inline-block; border-radius: 999px; padding: 0.25rem 0.7rem;
  font-size: 0.76rem; font-weight: 600; color: #4A503F; background: #F3EAD5;
  margin-bottom: 0.5rem;
}
.alce-route {
  border: 1px solid var(--alce-border); background: var(--route-surface);
  border-radius: 1.25rem; padding: clamp(1rem, 3vw, 1.5rem);
}
.alce-route .eyebrow { font-size: 0.85rem; color: var(--alce-muted); }
.alce-route .name { font-size: clamp(1.5rem, 3vw, 2rem); font-weight: 700;
  color: var(--route-color); line-height: 1.25; margin: 0.35rem 0 0.65rem; }
.alce-route .reason { margin: 0; color: #34483E; line-height: 1.6; }
.alce-costs { padding: 0.25rem 0.15rem 0.75rem; }
.alce-costs .title { font-weight: 600; margin-bottom: 0.5rem; }
.alce-cost-row { margin: 0.5rem 0; }
.alce-cost-row .label { display: flex; justify-content: space-between; gap: 0.5rem;
  font-size: 0.95rem; }
.alce-cost-row .value { font-variant-numeric: tabular-nums; font-weight: 600; }
.alce-cost-row .track { height: 6px; background: #E6EBE1; border-radius: 999px;
  margin-top: 0.25rem; }
.alce-cost-row .bar { height: 6px; background: #83978B; border-radius: 999px; }
.alce-cost-row.chosen .bar { background: var(--alce-primary); }
.alce-cost-row.chosen .label { font-weight: 600; }
.alce-costs .note { font-size: 0.85rem; color: var(--alce-muted); margin-top: 0.5rem;
  line-height: 1.45; }
</style>
"""
ROUTE_COLORS = {
    "ACCEPT": ("#24583D", "#E7F0E5"),
    "CORRECTION": ("#28555B", "#E4EFED"),
    "MANUAL": ("#745025", "#F5EAD9"),
}


# ---------------------------------------------------------------- stored outputs
@st.cache_data
def read_parquet(path: str) -> pd.DataFrame:
    return parquet.read_table(path).to_pandas()


@st.cache_data(show_spinner="Đang tải danh sách ảnh...")
def read_manifest(path: str) -> pd.DataFrame:
    """Manifest indexed by image id, image paths moved to this machine's BDD folders."""
    from alce.data.prepare import relocate_image_paths

    manifest = read_parquet(path)
    directories = {
        official_split: resolve_path(f"bdd_images_{official_split}")
        for official_split in manifest["official_split"].unique()
    }
    return relocate_image_paths(manifest, directories).set_index("image_id")


@st.cache_data(show_spinner="Đang tải khung YOLO đã lưu...")
def read_split_predictions(directory: str) -> pd.DataFrame:
    paths = sorted(Path(directory).glob("*.parquet"))
    if not paths:
        return pd.DataFrame(columns=["image_id", "is_prelabel"])
    return pd.concat([read_parquet(str(path)) for path in paths], ignore_index=True)


def existing(path: Path) -> Path | None:
    return path if path.exists() else None


def route_label(route: str) -> str:
    return ROUTE_LABELS.get(route, route)


# ---------------------------------------------------------------- API
@st.cache_data(ttl=15, show_spinner=False)
def api_health(api_url: str) -> dict | None:
    import requests

    try:
        response = requests.get(f"{api_url}/health", timeout=3)
        return response.json() if response.ok else None
    except requests.RequestException:
        return None


class AnalysisError(RuntimeError):
    """A failed analysis, with a message for the user."""


def api_predict(content: bytes, file_name: str, image_id: str | None, profile: str) -> dict:
    import requests

    data = {"cost_profile": profile}
    if image_id:
        data["image_id"] = image_id
    try:
        response = requests.post(
            f"{API_URL}/predict", files={"image": (file_name, content)}, data=data, timeout=300
        )
    except requests.ConnectionError as error:
        raise AnalysisError(
            f"Mất kết nối tới API ({API_URL}). Kiểm tra `alce serve` còn chạy không."
        ) from error
    except requests.Timeout as error:
        raise AnalysisError(
            "API không trả lời sau 5 phút. Thử lại hoặc dùng ảnh nhỏ hơn."
        ) from error
    except requests.RequestException as error:
        raise AnalysisError("Không nhận được phản hồi đầy đủ từ API. Hãy thử lại.") from error
    if response.status_code in (400, 413, 415):
        try:
            detail = response.json().get("detail", "")
        except (ValueError, AttributeError):
            detail = ""
        raise AnalysisError(f"API từ chối tệp này ({response.status_code}): {detail}")
    if not response.ok:
        raise AnalysisError(f"API báo lỗi {response.status_code}: {response.text[:300]}")
    try:
        answer = response.json()
    except ValueError as error:
        raise AnalysisError("API trả kết quả không đọc được.") from error
    if not isinstance(answer, dict) or answer.get("route") not in ROUTES:
        raise AnalysisError("API trả kết quả phân luồng không hợp lệ.")
    return answer


# ---------------------------------------------------------------- drawing
def label_font(image_width: int):
    try:
        return ImageFont.load_default(size=max(14, image_width // 70))
    except TypeError:  # Pillow < 10.1: fixed bitmap font
        return ImageFont.load_default()


def draw_numbered_boxes(image: Image.Image, boxes: list[tuple], show_numbers: bool) -> Image.Image:
    """boxes: (x1, y1, x2, y2) in image pixels, numbered 1.. in the given order."""
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    width = max(2, image.width // 400)
    font = label_font(image.width)
    for number, (x1, y1, x2, y2) in enumerate(boxes, start=1):
        draw.rectangle([x1, y1, x2, y2], outline=BOX_COLOR, width=width)
        if show_numbers:
            text = str(number)
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
            label_top = max(y1 - (bottom - top) - 6, 0)
            draw.rectangle(
                [x1, label_top, x1 + (right - left) + 6, label_top + (bottom - top) + 6],
                fill=BOX_COLOR,
            )
            draw.text((x1 + 3 - left, label_top + 3 - top), text, fill="#111827", font=font)
    return image


def draw_boxes(image_path: str, boxes: pd.DataFrame, color: str) -> Image.Image:
    """Stored boxes (predictions or GT) on a BDD image, with English class names."""
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for row in boxes.itertuples():
        draw.rectangle([row.x1, row.y1, row.x2, row.y2], outline=color, width=3)
        draw.text((row.x1, max(row.y1 - 12, 0)), BDD_CLASSES[int(row.class_id)], fill=color)
    return image


# ---------------------------------------------------------------- wording
def number_text(value, digits: int = 1, suffix: str = "") -> str:
    if value is None or pd.isna(value):
        return NO_DATA
    text = f"{float(value):,.{digits}f}".replace(",", " ").replace(".", ",")
    return f"{text}{suffix}"


def percent_text(value) -> str:
    if value is None or pd.isna(value):
        return NO_DATA
    return number_text(100 * float(value), 1, " %")


def route_explanation(answer: dict) -> str:
    """Explain the route using the available costs without inferring which boxes are wrong."""
    route = answer.get("route")
    correction = answer.get("proxy_correction_seconds")
    manual = answer.get("proxy_manual_seconds")
    if route == "ACCEPT":
        return "Bộ nhãn hiện tại đạt các điều kiện để duyệt nhanh."
    costs_available = pd.notna(correction) and pd.notna(manual)
    if route == "CORRECTION":
        if costs_available and correction < manual:
            return "Sửa các khung có sẵn dự kiến ít tốn công hơn gán lại từ đầu."
        return "Hệ thống đề xuất kiểm tra và sửa các khung có sẵn."
    if route == "MANUAL":
        if costs_available and manual <= correction:
            return "Theo ước lượng, gán từ đầu tốn ít công hơn hoặc bằng sửa nhãn."
        return "Mức tiết kiệm dự kiến khi sửa chưa đủ để ưu tiên dùng lại các khung có sẵn."
    return "Chưa có đề xuất cho ảnh này."


def route_card_html(answer: dict) -> str:
    route = answer.get("route", "")
    color, surface = ROUTE_COLORS.get(route, ("#34483E", "#E7EDE2"))
    return (
        f'<div class="alce-route" style="--route-color: {color}; --route-surface: {surface}" '
        'role="status" aria-live="polite">'
        '<div class="eyebrow">Đề xuất cho ảnh này</div>'
        f'<div class="name">{html.escape(route_label(route) or "Chưa có đề xuất")}</div>'
        f'<p class="reason">{html.escape(route_explanation(answer))}</p>'
        "</div>"
    )


def cost_comparison_html(answer: dict) -> str:
    route = answer.get("route")
    rows = [
        ("CORRECTION", "Sửa nhãn", answer.get("proxy_correction_seconds")),
        ("MANUAL", "Gán từ đầu", answer.get("proxy_manual_seconds")),
    ]
    if route == "ACCEPT":
        rows.insert(0, ("ACCEPT", "Duyệt nhanh", answer.get("proxy_accept_seconds", 0.0)))
    known = [float(value) for _, _, value in rows if value is not None and not pd.isna(value)]
    largest = max(known) if known and max(known) > 0 else 1.0
    parts = ['<div class="alce-costs"><div class="title">Chi phí dự kiến (giây mô phỏng)</div>']
    for code, label, value in rows:
        missing = value is None or pd.isna(value)
        share = 0 if missing else max(float(value) / largest * 100, 0)
        chosen = code == route
        marker = " · đề xuất" if chosen else ""
        value_text = NO_DATA if missing else f"{number_text(value)} giây"
        parts.append(
            f'<div class="alce-cost-row{" chosen" if chosen else ""}">'
            f'<div class="label"><span>{label}{marker}</span>'
            f'<span class="value">{value_text}</span></div>'
            f'<div class="track" aria-hidden="true"><div class="bar" style="width:{share:.1f}%">'
            "</div></div></div>"
        )
    profile = html.escape(str(answer.get("cost_profile", "")))
    parts.append(
        f'<div class="note">Theo bảng đơn giá <strong>{profile}</strong>. {DISCLAIMER}</div></div>'
    )
    return "".join(parts)


# ---------------------------------------------------------------- analysis page
def sample_images(data_directory: Path) -> pd.DataFrame:
    """BDD final_test images present on this machine (image_id, path), else the test fixtures."""
    manifest_path = data_directory / "manifests" / "manifest.parquet"
    if manifest_path.exists():
        manifest = read_manifest(str(manifest_path))
        test_images = manifest[manifest["split"] == "final_test"].sort_index()
        paths = test_images["path"].head(SAMPLE_IMAGE_LIMIT)
        present = [(image_id, path) for image_id, path in paths.items() if Path(path).is_file()]
        if present:
            return pd.DataFrame(present, columns=["image_id", "path"])
    fixtures = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "bdd" / "images"
    paths = sorted(fixtures.glob("*.jpg"))
    return pd.DataFrame({"image_id": [path.stem for path in paths], "path": list(map(str, paths))})


def stored_answer(data_directory: Path, image_id: str) -> dict | None:
    """The stored `alce decide` result of a final_test image, shaped like the API answer."""
    decisions_path = data_directory / "decisions" / "decisions_final_test.parquet"
    if not decisions_path.exists():
        return None
    decisions = read_parquet(str(decisions_path)).set_index("image_id")
    if image_id not in decisions.index:
        return None
    row = decisions.loc[image_id]
    predictions = read_split_predictions(str(data_directory / "predictions" / "final_test"))
    boxes = predictions[(predictions["image_id"] == image_id) & predictions["is_prelabel"]]
    return stored_prediction(row, boxes, image_id)


def stored_prediction(row: pd.Series, boxes: pd.DataFrame, image_id: str) -> dict:
    """Build the same display fields for saved decisions and BDD demo images."""
    expected = {name: number_or_none(row[f"expected_{name}"]) for name in OPERATION_LABELS}
    correction = number_or_none(row["cost_correction"])
    manual = number_or_none(row["cost_manual"])
    return {
        "image_id": image_id,
        "route": row["route"],
        "reason": row["reason"],
        "quality_score": number_or_none(row["quality"]),
        "p_bad": number_or_none(row["p_bad"]),
        "p_critical_miss": number_or_none(row["p_critical_miss"]),
        "n_predictions": int(row["n_pred"]),
        "expected_errors": expected,
        "expected_operations": sum(expected.values()) if None not in expected.values() else None,
        "estimated_gt_count": None,
        "proxy_correction_seconds": correction,
        "proxy_manual_seconds": manual,
        "proxy_delta_seconds": manual - correction if None not in (manual, correction) else None,
        "proxy_delta_interval_90": [
            number_or_none(row["delta_low"]),
            number_or_none(row["delta_high"]),
        ],
        "proxy_accept_seconds": 0.0,
        "ood_score": number_or_none(row["ood_score"]),
        "cost_profile": row["cost_profile"],
        "model_version": row["model_version"],
        "jev_called": bool(row["called_jev"]),
        "jev_status": row["jev_status"],
        "prelabels": [
            {
                "class_name": BDD_CLASSES[int(box.class_id)],
                "confidence": round(float(box.confidence), 4),
                "box_xyxy": [float(box.x1), float(box.y1), float(box.x2), float(box.y2)],
            }
            for box in boxes.sort_values("confidence", ascending=False).itertuples()
        ],
    }


def number_or_none(value) -> float | None:
    number = float(value) if pd.notna(value) else math.nan
    return number if math.isfinite(number) else None


def read_upload(upload) -> tuple[bytes | None, str | None]:
    """(content, error message) for an uploaded file."""
    content = upload.getvalue()
    if len(content) > MAXIMUM_UPLOAD_BYTES:
        return None, "Tệp lớn hơn 25 MB. Chọn ảnh nhỏ hơn."
    try:
        with Image.open(io.BytesIO(content)) as opened:
            image_format = opened.format
            opened.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        return None, "Không đọc được tệp này như một ảnh. Chọn tệp JPEG hoặc PNG khác."
    if image_format not in ("JPEG", "PNG"):
        return None, f"Chỉ nhận ảnh JPEG hoặc PNG (tệp này là {image_format})."
    return content, None


def show_details(answer: dict) -> None:
    with st.expander("Chi tiết phân tích"):
        first, second = st.columns(2)
        first.metric("Xác suất có lỗi nghiêm trọng", percent_text(answer.get("p_bad")))
        second.metric(
            "Xác suất sót người đi bộ / người lái xe", percent_text(answer.get("p_critical_miss"))
        )
        first.metric(
            "Chất lượng pre-label dự đoán (Q, 0–1)", number_text(answer.get("quality_score"), 3)
        )
        second.metric("Số thao tác sửa dự kiến", number_text(answer.get("expected_operations")))
        expected = answer.get("expected_errors") or {}
        st.markdown("**Số thao tác dự kiến theo loại**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Thao tác": list(OPERATION_LABELS.values()),
                    "Số lần dự kiến": [
                        number_text(expected.get(name)) for name in OPERATION_LABELS
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        low, high = (answer.get("proxy_delta_interval_90") or [None, None])[:2]
        if low is None or high is None:
            interval = NO_DATA
        else:
            interval = f"từ {number_text(low)} đến {number_text(high)} giây"
        st.markdown(
            "- **Khoảng bất định 90 % của mức tiết kiệm khi sửa** (gán từ đầu trừ sửa): "
            f"{interval}\n"
            f"- **Số vật thể thật ước lượng:** {number_text(answer.get('estimated_gt_count'))}\n"
            f"- **Mức khác lạ so với dữ liệu huấn luyện (OOD):** "
            f"{number_text(answer.get('ood_score'), 3)}\n"
            f"- **Phiên bản mô hình:** `{answer.get('model_version', NO_DATA)}`"
        )
        timings = answer.get("timings_ms")
        if timings:
            st.caption(
                "Thời gian xử lý (ms): "
                + ", ".join(f"{name} {number_text(value, 0)}" for name, value in timings.items())
            )


def show_box_table(prelabels: list[dict]) -> None:
    if not prelabels:
        st.info("YOLO không đưa ra khung nào trên ảnh này.")
        return
    table = pd.DataFrame(
        {
            "Số": range(1, len(prelabels) + 1),
            "Lớp": [CLASS_LABELS.get(box["class_name"], box["class_name"]) for box in prelabels],
            "Độ tin cậy": [box["confidence"] for box in prelabels],
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=min(36 * (len(table) + 1) + 3, 290),
        column_config={
            "Độ tin cậy": st.column_config.ProgressColumn(
                "Độ tin cậy", min_value=0.0, max_value=1.0, format="%.2f"
            )
        },
    )


def show_offline_check(data_directory: Path, image_id: str, answer: dict) -> None:
    targets_path = data_directory / "targets" / "targets.parquet"
    if not targets_path.exists():
        return
    targets = read_parquet(str(targets_path)).set_index("image_id")
    if image_id not in targets.index:
        return
    truth = targets.loc[image_id]
    with st.expander("Đối chiếu với nhãn gốc (chỉ để kiểm tra, không dùng khi ra quyết định)"):
        show_target_comparison(answer, truth)


def show_target_comparison(answer: dict, truth: pd.Series) -> None:
    expected = answer.get("expected_errors") or {}
    st.dataframe(
        pd.DataFrame(
            {
                "Thao tác": list(OPERATION_LABELS.values()),
                "Dự đoán": [number_text(expected.get(name)) for name in OPERATION_LABELS],
                "Theo nhãn chuẩn": [int(truth[f"n_{name}"]) for name in OPERATION_LABELS],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.markdown(f"Đề xuất theo nhãn chuẩn: **{route_label(truth['oracle_route'])}**")


def show_analysis_page(data_directory: Path) -> None:
    st.title("Kiểm tra nhãn ảnh")
    st.markdown(
        '<p class="alce-lead">Chọn ảnh để xem các khung có sẵn và nên xử lý chúng thế nào.</p>',
        unsafe_allow_html=True,
    )
    health = api_health(API_URL)
    if health is None:
        st.warning(
            "Chưa kết nối được API phân tích. Bạn vẫn có thể xem các ảnh mẫu có kết quả lưu sẵn."
        )
    work_area = st.container()
    cost_configuration = load_configuration("cost_profiles")
    profiles = list(cost_configuration["profiles"])
    with st.expander("Cài đặt phân tích"):
        profile = st.selectbox(
            "Bảng đơn giá", profiles, index=profiles.index(cost_configuration["default_profile"]),
            format_func=lambda value: PROFILE_LABELS.get(value, value), disabled=health is None
        )  # fmt: skip
        if health is None:
            st.caption("Kết quả lưu sẵn dùng bảng đơn giá tại thời điểm phân tích.")
            st.caption("Để phân tích ảnh mới, khởi động `alce serve`.")
        else:
            st.markdown(
                '<div class="alce-status"><strong>Đã kết nối API</strong> · '
                f"{html.escape(str(health.get('model_version', '?')))}</div>",
                unsafe_allow_html=True,
            )
        if st.button("Kiểm tra lại kết nối"):
            api_health.clear()
            st.rerun()

    content, file_name, image_id, upload_error = None, "image.jpg", None, None
    with work_area.container(border=True, key="image_controls"):
        source = st.radio("Nguồn ảnh", ["Ảnh mẫu BDD", "Tải ảnh lên"], horizontal=True)
        input_column, action_column = st.columns([3, 1], vertical_alignment="bottom")
        if source == "Ảnh mẫu BDD":
            samples = sample_images(data_directory)
            if samples.empty:
                input_column.info("Không tìm thấy ảnh mẫu trên máy này.")
            else:
                image_id = input_column.selectbox("Chọn ảnh mẫu", samples["image_id"].tolist())
                path = Path(samples.set_index("image_id").at[image_id, "path"])
                content, file_name = path.read_bytes(), path.name
        else:
            upload = input_column.file_uploader(
                "Chọn ảnh JPEG hoặc PNG, tối đa 25 MB", type=["jpg", "jpeg", "png"]
            )
            if upload is not None:
                content, upload_error = read_upload(upload)
                file_name = upload.name
        offline_sample = health is None and source == "Ảnh mẫu BDD"
        can_analyse = content is not None and (health is not None or offline_sample)
        analyse = action_column.button(
            "Phân tích ảnh", type="primary", disabled=not can_analyse, width="stretch"
        )
        if upload_error:
            st.error(upload_error)
    if content is None:
        return

    selection_key = (hashlib.sha256(content).hexdigest(), profile, offline_sample)
    stored = st.session_state.get("analysis")
    if analyse:
        if offline_sample:
            answer = stored_answer(data_directory, image_id)
            if answer is None:
                st.session_state["analysis"] = None
                st.warning(
                    f"Không có kết quả tính sẵn cho ảnh này ({NO_DATA.lower()}). "
                    "Chạy `alce decide` hoặc khởi động API."
                )
                return
            stored = {"key": selection_key, "answer": answer, "sample": True}
        else:
            with st.spinner("Đang kiểm tra các khung trên ảnh…"):
                try:
                    answer = api_predict(content, file_name, image_id, profile)
                except AnalysisError as error:
                    st.session_state["analysis"] = None
                    st.error(str(error))
                    return
            stored = {"key": selection_key, "answer": answer, "sample": False}
        st.session_state["analysis"] = stored
    image = Image.open(io.BytesIO(content))
    if not stored or stored["key"] != selection_key:
        with work_area.container(key="image_workspace"):
            left, right = st.columns([3, 2], gap="large")
            left.image(image, caption="Ảnh đã chọn", width="stretch")
            with right.container(border=True):
                st.info(
                    "Bấm **Phân tích ảnh** để xem "
                    + ("kết quả đã lưu." if offline_sample else "các khung và đề xuất.")
                )
        return

    answer = stored["answer"]
    prelabels = answer.get("prelabels", [])
    with work_area.container(key="image_workspace"):
        left, right = st.columns([3, 2], gap="large")
        with left:
            show_numbers = st.toggle("Hiện số thứ tự trên khung")
            boxes = [tuple(box["box_xyxy"]) for box in prelabels]
            st.image(
                draw_numbered_boxes(image, boxes, show_numbers),
                caption=f"{len(boxes)} khung được phát hiện"
                if boxes
                else "Chưa phát hiện khung nào",
                width="stretch",
            )
        with right:
            if stored["sample"]:
                st.markdown('<span class="alce-tag">KẾT QUẢ MẪU</span>', unsafe_allow_html=True)
            st.markdown(route_card_html(answer), unsafe_allow_html=True)
            with st.expander("So sánh công sửa và gán mới"):
                st.markdown(cost_comparison_html(answer), unsafe_allow_html=True)
    with work_area:
        with st.expander("Danh sách khung"):
            show_box_table(prelabels)
        show_details(answer)
        if source == "Ảnh mẫu BDD" and image_id:
            show_offline_check(data_directory, image_id, answer)
        with st.expander("Phản hồi API (JSON)"):
            st.json(answer)


# ---------------------------------------------------------------- report pages
def show_overview(decisions_path: Path | None, results_path: Path | None, split: str) -> None:
    st.title("Tổng quan")
    if decisions_path is None:
        st.info(f"{NO_DATA}: chạy `alce decide --split {split}` trước.")
    else:
        decisions = read_parquet(str(decisions_path))
        columns = st.columns(4)
        columns[0].metric("Số ảnh", f"{len(decisions):,}".replace(",", " "))
        columns[1].metric("Chất lượng Q trung bình", number_text(decisions["quality"].mean(), 3))
        columns[2].metric("Số lần gọi Jev", int(decisions["called_jev"].sum()))
        columns[3].metric(
            "Tỉ lệ duyệt nhanh", percent_text((decisions["route"] == "ACCEPT").mean())
        )
        counts = decisions["route"].value_counts().reindex(ROUTES, fill_value=0)
        counts.index = [route_label(route) for route in counts.index]
        st.subheader("Số ảnh theo luồng")
        st.bar_chart(counts.rename("Số ảnh"), horizontal=True)
        quality_bins = pd.cut(decisions["quality"], bins=[index / 10 for index in range(11)])
        histogram = quality_bins.value_counts().sort_index().astype(int)
        histogram.index = [
            f"{interval.left:.1f}-{interval.right:.1f}" for interval in histogram.index
        ]
        st.subheader("Phân bố chất lượng Q dự đoán (số ảnh mỗi khoảng)")
        st.bar_chart(histogram.rename("Số ảnh"))
    if results_path is not None:
        st.subheader("So sánh các policy (chấm bằng nhãn gốc)")
        st.dataframe(pd.read_csv(results_path), hide_index=True)


def show_image_inspection(data_directory: Path, decisions_path: Path | None, split: str) -> None:
    st.title(PAGES["history"])
    if decisions_path is None:
        st.info(f"{NO_DATA}: chạy `alce decide --split {split}` trước.")
        return
    decisions = read_parquet(str(decisions_path))
    manifest = read_manifest(str(data_directory / "manifests" / "manifest.parquet"))
    route = st.selectbox(
        "Luồng", ["all", *ROUTES], format_func=lambda code: "Tất cả" if code == "all" else
        f"{route_label(code)} ({code})"
    )  # fmt: skip
    shown = decisions if route == "all" else decisions[decisions["route"] == route]
    if shown.empty:
        st.info("Không có ảnh nào thuộc luồng này.")
        return
    image_id = st.selectbox("Ảnh", shown["image_id"].tolist())
    row = shown.set_index("image_id").loc[image_id]
    predictions = read_split_predictions(str(data_directory / "predictions" / split))
    boxes = predictions[(predictions["image_id"] == image_id) & predictions["is_prelabel"]]
    left, right = st.columns([3, 2], gap="large")
    left.image(draw_boxes(manifest.at[image_id, "path"], boxes, BOX_COLOR), width="stretch")
    answer = stored_answer(data_directory, image_id) if split == "final_test" else None
    with right:
        if answer is not None:
            st.markdown(route_card_html(answer), unsafe_allow_html=True)
            st.markdown(cost_comparison_html(answer), unsafe_allow_html=True)
        st.json(
            {
                "route": row["route"],
                "reason": row["reason"],
                "quality": float(row["quality"]),
                "p_bad": float(row["p_bad"]),
                "p_critical_miss": float(row.get("p_critical_miss", float("nan"))),
                "expected": {name: float(row[f"expected_{name}"]) for name in OPERATION_LABELS},
                "cost_correction": float(row["cost_correction"]),
                "cost_manual": float(row["cost_manual"]),
                "delta_interval": [float(row["delta_low"]), float(row["delta_high"])],
                "jev": {"called": bool(row["called_jev"]), "status": row["jev_status"]},
            },
            expanded=False,
        )
    st.dataframe(
        boxes[["pred_id", "class_id", "confidence", "x1", "y1", "x2", "y2"]], hide_index=True
    )


def show_offline_evaluation(data_directory: Path, decisions_path: Path | None) -> None:
    st.title(PAGES["evaluation"])
    targets_path = existing(data_directory / "targets" / "targets.parquet")
    if targets_path is None or decisions_path is None:
        st.info(f"{NO_DATA}: cần targets.parquet và kết quả `alce decide`.")
        return
    targets = read_parquet(str(targets_path)).set_index("image_id")
    decisions = read_parquet(str(decisions_path)).set_index("image_id")
    joined = decisions.merge(
        targets, left_index=True, right_index=True, how="inner", suffixes=("", "_target")
    )
    st.subheader("Luồng đề xuất so với luồng tốt nhất theo nhãn gốc")
    crosstab = pd.crosstab(joined["oracle_route"], joined["route"])
    crosstab.index.name, crosstab.columns.name = "Theo nhãn gốc", "Đề xuất"
    st.dataframe(crosstab)
    st.subheader("Chi phí sửa dự đoán so với thực tế (giây mô phỏng)")
    st.scatter_chart(joined, x="proxy_corr", y="cost_correction")
    image_id = st.selectbox("Ảnh để xem nhãn gốc", joined.index.tolist())
    ground_truth = read_parquet(str(data_directory / "targets" / "ground_truth.parquet"))
    manifest = read_manifest(str(data_directory / "manifests" / "manifest.parquet"))
    st.image(
        draw_boxes(
            manifest.at[image_id, "path"],
            ground_truth[ground_truth["image_id"] == image_id],
            "lime",
        ),
        caption="Nhãn gốc (chỉ dùng để chấm offline, không bao giờ là đầu vào của quyết định)",
    )
    st.json(targets.loc[image_id].to_dict(), expanded=False)


def experiment_cost_comparison(cost, baseline, label: str) -> str:
    if pd.isna(cost) or pd.isna(baseline) or baseline <= 0:
        return ""
    saving = (baseline - cost) / baseline
    if saving == 0:
        return f"ALCE tốn công mô phỏng ngang với phương án {label}."
    if abs(saving) < 0.0001:
        return f"ALCE tốn công mô phỏng gần ngang với phương án {label}."
    direction = "ít tốn" if saving > 0 else "tốn nhiều"
    return f"ALCE {direction} công mô phỏng hơn {percent_text(abs(saving))} so với {label}."


def show_experiment_summary(results: pd.DataFrame, report: dict) -> None:
    rows = results.set_index("method")
    model = report.get("locked_policy", {}).get("variant")
    if model is None:
        model = load_configuration("estimator")["proposed_variant"]
    adaptive = "B10_adaptive_fusion"
    method = adaptive if adaptive in rows.index else model
    manual = "B0_always_manual"
    correction = "B1_always_correction"
    labels = {manual: "Luôn gán từ đầu", correction: "Luôn sửa nhãn", method: "ALCE"}
    costs = rows["cost_per_image"]
    if method not in rows.index:
        st.info("Báo cáo này chưa có kết quả cho phương án ALCE.")
    else:
        result = rows.loc[method]
        image_count = number_text(result["image_count"], 0)
        coverage = result["acceptance_coverage"]
        error_rate = result["false_acceptance_rate"]
        comparison = experiment_cost_comparison(
            costs[method], costs.get(correction), "luôn sửa nhãn"
        )
        manual_comparison = experiment_cost_comparison(
            costs[method], costs.get(manual), "luôn gán từ đầu"
        )
        with st.container(border=True):
            st.subheader(f"Kết quả trên {image_count} ảnh")
            if comparison or manual_comparison:
                st.write(" ".join(filter(None, (comparison, manual_comparison))))
            if coverage == 0:
                st.write(
                    "ALCE chưa đưa ảnh nào vào nhánh duyệt nhanh trong lần đánh giá này, "
                    "nên chưa có tỷ lệ giữ nhầm nhãn lỗi."
                )
            elif pd.notna(coverage):
                st.write(
                    f"ALCE đưa vào nhánh duyệt nhanh **{percent_text(coverage)}** số ảnh. "
                    f"Tỷ lệ có lỗi nghiêm trọng trong nhóm này: **{percent_text(error_rate)}**."
                )

    chart = costs.reindex(labels).dropna().rename(index=labels)
    if not chart.empty:
        st.subheader("Mỗi cách tốn bao nhiêu công?")
        st.bar_chart(
            chart.rename("Giây mô phỏng mỗi ảnh").rename_axis("Cách xử lý").reset_index(),
            x="Cách xử lý",
            y="Giây mô phỏng mỗi ảnh",
            horizontal=True,
            color="#527D6D",
        )
        st.caption("Chi phí trung bình trên mỗi ảnh, đã tính công sửa lại khi giữ nhầm nhãn lỗi.")


def show_experiment_details(directory: Path, results_path: Path | None, report: dict) -> None:
    files = {
        "Kết quả đầy đủ theo phương án": results_path,
        "Duyệt nhanh thêm ảnh thì rủi ro thay đổi thế nào?": directory / "risk_coverage_curves.csv",
        "Giữ được bao nhiêu ảnh ở từng mức rủi ro?": directory / "risk_coverage_levels.csv",
        "Khi chi phí sửa và gán mới gần bằng nhau": directory / "correction_manual_near_tie.csv",
    }
    for pattern, label in (
        ("subgroups_*.csv", "Kết quả theo nhóm ảnh"),
        ("sensitivity/noisy_prelabel_*.csv", "Khi nhãn tạo sẵn có nhiều lỗi"),
        ("sensitivity/profiles_*.csv", "Khi thay đổi đơn giá thao tác"),
    ):
        matches = sorted(directory.glob(pattern))
        for path in matches:
            name = f"{label} · {path.stem}" if len(matches) > 1 else label
            files[name] = path

    files = {name: path for name, path in files.items() if path is not None and path.is_file()}
    if not files and not report:
        return
    with st.expander("Xem số liệu và tải báo cáo"):
        if files:
            choice = st.selectbox("Nội dung muốn xem", list(files), key="experiment_detail")
            path = files[choice]
            details = pd.read_csv(path)
            if path.name == "risk_coverage_curves.csv":
                st.caption(
                    "Độ phủ là tỷ lệ ảnh được duyệt nhanh. Rủi ro là tỷ lệ ảnh có lỗi nghiêm trọng "
                    "trong nhóm đó."
                )
                st.line_chart(
                    details.rename(columns={"coverage": "Độ phủ", "risk": "Rủi ro"}),
                    x="Độ phủ",
                    y="Rủi ro",
                    color="method",
                )
            else:
                if path.name.startswith("noisy_prelabel_"):
                    st.caption(
                        "Xem tỷ lệ ảnh phải gán lại thay đổi thế nào khi việc kiểm tra "
                        "và xóa khung trở nên tốn công hơn."
                    )
                    st.line_chart(
                        details.rename(
                            columns={
                                "verify": "Công kiểm tra mỗi khung",
                                "oracle_manual_share": "Theo nhãn chuẩn",
                                "manual_share": "ALCE",
                            }
                        ),
                        x="Công kiểm tra mỗi khung",
                        y=["Theo nhãn chuẩn", "ALCE"],
                    )
                elif path.name.startswith("profiles_"):
                    st.bar_chart(
                        details["saving_vs_manual_percent"].round().value_counts().sort_index()
                    )
                st.dataframe(details, hide_index=True)
            st.download_button(
                "Tải số liệu này (CSV)", path.read_bytes(), file_name=path.name, mime="text/csv"
            )
        if report:
            st.download_button(
                "Tải báo cáo đầy đủ (JSON)",
                (directory / "report.json").read_bytes(),
                file_name="report.json",
                mime="application/json",
            )


def show_experiments(experiments_directory: Path, results_path: Path | None, split: str) -> None:
    st.title(PAGES["experiments"])
    st.caption("So sánh ALCE với hai cách gán nhãn cố định trên cùng một tập ảnh.")
    directory = experiments_directory / split
    report_path = existing(directory / "report.json")
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path else {}
    if results_path is None:
        st.info(f"Chưa có kết quả cho tập này. {SPLIT_LABELS['final_test']} là tập đánh giá chính.")
    else:
        show_experiment_summary(pd.read_csv(results_path), report)
    show_experiment_details(directory, results_path, report)


def start_uploaded_batch(root: Path, name: str, uploads, workflow: str) -> Path:
    batch_id = uuid4().hex[:16]
    directory = root / batch_id
    directory.mkdir(parents=True)
    images = []
    for index, upload in enumerate(uploads, start=1):
        image_id = f"image_{index:06}"
        content, error = read_upload(upload)
        image = {"image_id": image_id, "name": upload.name, "error": error}
        if content is not None:
            with Image.open(io.BytesIO(content)) as opened:
                width, height = opened.size
                extension = ".png" if opened.format == "PNG" else ".jpg"
            stored_name = image_id + extension
            (directory / stored_name).write_bytes(content)
            image.update(stored_name=stored_name, width=width, height=height)
        images.append(image)
    save_batch(
        directory,
        {
            "id": batch_id,
            "name": name.strip() or f"Lô {batch_id[:6]}",
            "created_at": utc_now(),
            "workflow": workflow,
            "cost_profile": load_configuration("cost_profiles")["default_profile"],
            "images": images,
            "finished": False,
        },
    )
    return directory


def run_uploaded_batch(directory: Path) -> None:
    bar = st.progress(0, text="Đang chuẩn bị phân tích…")

    def update(position: int, total: int) -> None:
        bar.progress(position / total, text=f"Đã xử lý {position}/{total} ảnh")

    try:
        analyse_batch(directory, api_predict, AnalysisError, update)
    except (OSError, ValueError) as error:
        st.error(str(error))


def uploaded_results(batch: dict) -> pd.DataFrame:
    rows = []
    cvat_images = {image["image_id"]: image for image in batch.get("cvat", {}).get("images", [])}
    for image in batch["images"]:
        answer = image.get("answer")
        cvat_image = cvat_images.get(image["image_id"], {})
        rows.append(
            {
                "image_id": image["image_id"],
                "file_name": image["name"],
                "route": assignment_route(batch, answer) if answer else None,
                "suggested_route": answer["route"] if answer else None,
                "quality_score": answer.get("quality_score") if answer else None,
                "expected_operations": answer.get("expected_operations") if answer else None,
                "simulated_correction_seconds": answer.get("proxy_correction_seconds")
                if answer
                else None,
                "simulated_manual_seconds": answer.get("proxy_manual_seconds") if answer else None,
                "cvat_task_id": cvat_image.get("task_id"),
                "cvat_job_id": cvat_image.get("job_id"),
                "error": image.get("error"),
            }
        )
    return pd.DataFrame(rows)


def spreadsheet_text(value):
    """Keep uploaded filenames and error text from being evaluated by spreadsheet apps."""
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def show_uploaded_results(directory: Path, batch: dict) -> None:
    results = uploaded_results(batch)
    counts = results["route"].value_counts()
    successful = int(counts.sum())
    st.caption(BATCH_WORKFLOWS[batch["workflow"]])
    st.write(f"**{successful}/{len(results)} ảnh** đã phân tích thành công.")
    if successful:
        st.write(
            " · ".join(f"{BATCH_ROUTE_LABELS[route]}: {counts.get(route, 0)}" for route in ROUTES)
        )
    if counts.get("ACCEPT", 0):
        st.caption("Ảnh kiểm tra nhanh vẫn cần người duyệt trong CVAT.")
    errors = results.loc[results["error"].notna(), ["file_name", "error"]]
    if not errors.empty:
        with st.expander(f"{len(errors)} ảnh gặp lỗi"):
            st.dataframe(
                errors.rename(columns={"file_name": "Ảnh", "error": "Lỗi"}), hide_index=True
            )

    images = {image["image_id"]: image for image in batch["images"] if image.get("answer")}
    if images:
        overview = results.loc[
            results["route"].notna(), ["file_name", "quality_score", "expected_operations", "route"]
        ].rename(
            columns={
                "file_name": "Ảnh",
                "quality_score": "Chất lượng nhãn (0–1)",
                "expected_operations": "Thao tác dự kiến",
                "route": "Giao việc",
            }
        )
        overview["Giao việc"] = overview["Giao việc"].map(BATCH_ROUTE_LABELS)
        st.dataframe(overview, hide_index=True, height="auto")
        with st.expander("Xem kết quả từng ảnh"):
            image_id = st.selectbox(
                "Ảnh",
                list(images),
                format_func=lambda key: f"{int(key.rsplit('_', 1)[1])}. {images[key]['name']}",
                key=f"preview_{batch['id']}",
            )
            image = images[image_id]
            answer = image["answer"]
            left, right = st.columns([3, 2])
            with Image.open(directory / image["stored_name"]) as opened:
                boxes = [tuple(box["box_xyxy"]) for box in answer.get("prelabels", [])]
                left.image(draw_numbered_boxes(opened, boxes, False), width="stretch")
            right.markdown(route_card_html(answer), unsafe_allow_html=True)
            right.caption(f"Giao việc: {BATCH_ROUTE_LABELS[assignment_route(batch, answer)]}")
            right.markdown(cost_comparison_html(answer), unsafe_allow_html=True)

    for column in ("file_name", "error"):
        results[column] = results[column].map(spreadsheet_text)
    st.download_button(
        "Tải kết quả lô (CSV)",
        results.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"alce-{batch['id']}.csv",
        mime="text/csv",
        key=f"download_{batch['id']}",
    )


def show_batch_review(directory: Path, batch: dict) -> None:
    review = batch.get("review", {})
    sent = len(batch["cvat"]["images"])
    with st.expander("Ghi nhận thời gian và chất lượng"):
        st.caption("Nhập số phút thao tác thực tế của nhóm, cùng kết quả duyệt của số ảnh đó.")
        with st.form(f"review_{batch['id']}"):
            minutes = st.number_input(
                "Số phút thao tác", min_value=0.0, value=review.get("minutes", 0.0), step=0.5
            )
            reviewed = st.number_input("Ảnh đã duyệt", 0, sent, value=review.get("reviewed", 0))
            first_pass = st.number_input(
                "Ảnh đạt ngay lần đầu", 0, sent, value=review.get("first_pass", 0)
            )
            reworked = st.number_input(
                "Ảnh phải mở lại để sửa", 0, sent, value=review.get("reworked", 0)
            )
            if st.form_submit_button("Lưu kết quả"):
                try:
                    record_batch_review(directory, minutes, reviewed, first_pass, reworked)
                except (ValueError, OSError) as error:
                    st.error(str(error))
                else:
                    st.rerun()
        if review:
            minutes_per_thousand = 1000 * review["minutes"] / review["reviewed"]
            first_pass_share = review["first_pass"] / review["reviewed"]
            st.write(
                f"**{number_text(minutes_per_thousand)} phút / 1.000 ảnh** (quy đổi) · "
                f"**{percent_text(first_pass_share)}** đạt ngay lần đầu · "
                f"**{review['reworked']} ảnh** phải mở lại."
            )


def show_uploaded_cvat(directory: Path, batch: dict, *, sandbox_only: bool = False) -> None:
    st.subheader("Công việc trên CVAT")
    cvat = batch.get("cvat")
    if not cvat:
        successful = sum(bool(image.get("answer")) for image in batch["images"])
        if not batch["finished"] or not successful:
            st.caption("Cần có ảnh đã phân tích thành công để gửi.")
            return
        settings = CvatSettings.from_configuration()
        frozen_project = batch.get("cvat_project")
        sandbox = st.checkbox(
            "Dùng dự án thử nghiệm",
            value=sandbox_only or frozen_project != settings.project_name,
            disabled=sandbox_only or bool(frozen_project),
            key=f"cvat_sandbox_{batch['id']}",
        )
        project = settings.sandbox_project_name if sandbox else settings.project_name
        st.caption(f"Gửi {successful} ảnh tới dự án {project} tại {cvat_destination()}.")
        if st.button("Gửi sang CVAT", key=f"send_cvat_{batch['id']}"):
            try:
                with st.spinner("Đang tải ảnh và tạo tác vụ CVAT…"):
                    send_batch_to_cvat(directory, sandbox)
            except (ValueError, RuntimeError, ModuleNotFoundError) as error:
                st.error(str(error))
            except Exception as error:
                st.error(f"Chưa gửi xong. Có thể bấm gửi lại. ({type(error).__name__})")
            else:
                st.rerun()
        return

    for task in cvat["tasks"]:
        st.link_button(
            f"Mở CVAT · {BATCH_ROUTE_LABELS[task['route']]}",
            f"{cvat['url']}/tasks/{task['id']}",
        )
    if st.button("Cập nhật trạng thái CVAT", key=f"refresh_cvat_{batch['id']}"):
        try:
            refresh_cvat_status(directory)
        except Exception as error:
            st.error(f"Không đọc được trạng thái CVAT. ({type(error).__name__})")
        else:
            st.rerun()
    if cvat.get("jobs"):
        st.dataframe(pd.DataFrame(cvat["jobs"]), hide_index=True)
    show_batch_review(directory, batch)


def show_uploaded_batches(root: Path) -> None:
    available = api_health(API_URL) is not None
    if not available:
        st.info("Cần khởi động API ALCE để phân tích ảnh mới. Các lô đã lưu vẫn xem được.")
    with st.form("new_uploaded_batch"):
        name = st.text_input("Tên lô", placeholder="Ví dụ: Ảnh đường phố ngày 1", max_chars=80)
        uploads = st.file_uploader(
            "Chọn nhiều ảnh JPEG hoặc PNG",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="batch_uploads",
        )
        workflow = st.selectbox(
            "Quy trình giao việc", list(BATCH_WORKFLOWS), format_func=BATCH_WORKFLOWS.get
        )
        submitted = st.form_submit_button("Phân tích lô", type="primary", disabled=not available)
    if submitted:
        if not uploads:
            st.warning("Chọn ít nhất một ảnh để bắt đầu.")
        else:
            try:
                directory = start_uploaded_batch(root, name, uploads, workflow)
            except OSError as error:
                st.error(f"Không lưu được lô ảnh: {error}")
            else:
                st.session_state["uploaded_batch"] = directory.name
                run_uploaded_batch(directory)

    batches = {
        path.parent.name: read_batch(path.parent)
        for path in sorted(
            root.glob("*/batch.json"), key=lambda path: path.stat().st_mtime, reverse=True
        )
    }
    if not batches:
        return
    batch_id = st.selectbox(
        "Lô đã tải lên",
        list(batches),
        format_func=lambda key: f"{batches[key]['name']} · {key[:6]}",
        key="uploaded_batch",
    )
    directory = root / batch_id
    batch = batches[batch_id]
    needs_analysis = not batch["finished"] or any(
        image.get("stored_name") and not image.get("answer") for image in batch["images"]
    )
    if (
        available
        and needs_analysis
        and not batch.get("cvat_started_at")
        and st.button("Phân tích ảnh còn lại", key=f"retry_{batch_id}")
    ):
        run_uploaded_batch(directory)
        batch = read_batch(directory)
    show_uploaded_results(directory, batch)
    show_uploaded_cvat(directory, batch)
    recorded = [
        {"Quy trình": BATCH_WORKFLOWS[item["workflow"]], **item["review"]}
        for item in batches.values()
        if item.get("review")
    ]
    if recorded:
        totals = (
            pd.DataFrame(recorded)
            .groupby("Quy trình")[["minutes", "reviewed", "first_pass", "reworked"]]
            .sum()
        )
        comparison = pd.DataFrame(
            {
                "Ảnh đã duyệt": totals["reviewed"],
                "Phút / 1.000 ảnh": (1000 * totals["minutes"] / totals["reviewed"]).round(1),
                "Đạt lần đầu (%)": (100 * totals["first_pass"] / totals["reviewed"]).round(1),
                "Ảnh phải mở lại": totals["reworked"],
            }
        )
        with st.expander("So sánh quy trình đã ghi nhận"):
            st.caption("So sánh hiệu quả trên các lô có độ khó tương đương.")
            st.dataframe(comparison)


def show_saved_batch(data_directory: Path) -> None:
    split = st.selectbox("Tập dữ liệu", list(SPLIT_LABELS), format_func=SPLIT_LABELS.__getitem__)
    decisions_path = existing(data_directory / "decisions" / f"decisions_{split}.parquet")
    st.markdown(
        "Chạy policy đã khóa từ dòng lệnh, rồi đẩy lô đã phân luồng lên CVAT:\n\n"
        f"```\nalce decide --split {split}\n"
        f"alce export-cvat --split {split} --batch-id <tên-lô> --limit 50\n```"
    )
    if decisions_path is None:
        st.info(f"{NO_DATA}: chưa có kết quả `alce decide` cho {split}.")
    else:
        decisions = read_parquet(str(decisions_path))
        st.download_button(
            "Tải kết quả phân luồng (CSV)",
            decisions.to_csv(index=False).encode(),
            file_name=f"decisions_{split}.csv",
        )
    mappings = sorted((data_directory / "cvat").glob("*_mapping.json"))
    if not mappings:
        st.caption("Chưa có lô nào gửi lên CVAT.")
    for path in mappings:
        mapping = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
        st.subheader(path.stem)
        st.dataframe(mapping.groupby(["route", "task_id"]).size().rename("Số ảnh"))


@st.cache_data(show_spinner=False)
def demo_thumbnail(path: str) -> str:
    with Image.open(path) as source:
        thumbnail = source.convert("RGB")
        thumbnail.thumbnail((160, 96))
        buffer = io.BytesIO()
        thumbnail.save(buffer, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def demo_samples(data_directory: Path) -> list[dict]:
    decisions_path = data_directory / "decisions" / "decisions_final_test.parquet"
    predictions_directory = data_directory / "predictions" / "final_test"
    if not decisions_path.is_file() or not any(predictions_directory.glob("*.parquet")):
        return []
    candidates = sample_images(data_directory).merge(
        read_parquet(str(decisions_path)), on="image_id"
    )
    if candidates.empty:
        return []
    columns = [f"expected_{name}" for name in OPERATION_LABELS]
    effort = candidates[columns].sum(axis=1, min_count=len(columns))
    candidates = (
        candidates.assign(effort=effort)
        .dropna(subset=["effort", "quality"])
        .sort_values(["effort", "image_id"])
    )
    count = min(len(candidates), DEMO_IMAGE_COUNT)
    positions = [round(index * (len(candidates) - 1) / max(count - 1, 1)) for index in range(count)]
    if not positions:
        return []
    selected = candidates.iloc[positions].set_index("image_id")
    predictions = read_split_predictions(str(predictions_directory))
    matching = predictions[
        predictions["is_prelabel"] & predictions["image_id"].isin(selected.index)
    ]
    return [
        {
            "path": row["path"],
            "answer": stored_prediction(row, matching[matching["image_id"] == image_id], image_id),
        }
        for image_id, row in selected.iterrows()
    ]


def show_demo_image(data_directory: Path, sample: dict) -> None:
    answer = sample["answer"]
    path = sample["path"]
    left, right = st.columns([3, 2], gap="large")
    boxes = [tuple(box["box_xyxy"]) for box in answer["prelabels"]]
    with Image.open(path) as image:
        left.image(
            draw_numbered_boxes(image, boxes, False),
            caption=f"{len(boxes)} khung YOLO",
            width="stretch",
        )
    with right:
        st.markdown(route_card_html(answer), unsafe_allow_html=True)
        st.markdown(
            f"**Chất lượng nhãn:** {number_text(answer['quality_score'], 2)} / 1  \n"
            f"**Công sửa dự kiến:** {number_text(answer['expected_operations'])} thao tác"
        )
        st.markdown(cost_comparison_html(answer), unsafe_allow_html=True)

    targets_path = data_directory / "targets" / "targets.parquet"
    if not targets_path.is_file():
        return
    image_id = answer["image_id"]
    if not st.toggle("Đối chiếu nhãn chuẩn", key="demo_reference"):
        return
    target = parquet.read_table(targets_path, filters=[("image_id", "=", image_id)]).to_pandas()
    if target.empty:
        st.info("Ảnh này chưa có kết quả đối chiếu.")
        return
    truth = target.iloc[0]
    total = sum(int(truth[f"n_{name}"]) for name in OPERATION_LABELS)
    st.caption(
        f"Theo nhãn chuẩn: {total} thao tác · "
        f"điểm chất lượng {number_text(truth['quality'], 2)} / 1."
    )
    ground_truth = data_directory / "targets" / "ground_truth.parquet"
    if ground_truth.is_file():
        original = parquet.read_table(
            ground_truth, filters=[("image_id", "=", image_id)]
        ).to_pandas()
        st.image(draw_boxes(path, original, "#4ADE80"), caption="Khung theo nhãn chuẩn BDD100K")
    show_target_comparison(answer, truth)


def stage_demo_batch(directory: Path, samples: list[dict]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    images = []
    for sample in samples:
        source = Path(sample["path"])
        answer = sample["answer"]
        stored_name = answer["image_id"] + source.suffix.lower()
        with Image.open(source) as image:
            width, height = image.size
        (directory / stored_name).write_bytes(source.read_bytes())
        images.append(
            {
                "image_id": answer["image_id"],
                "stored_name": stored_name,
                "name": source.name,
                "width": width,
                "height": height,
                "answer": answer,
            }
        )
    save_batch(
        directory,
        {
            "id": directory.name,
            "name": "Lô mẫu BDD100K",
            "created_at": utc_now(),
            "workflow": "alce",
            "cost_profile": samples[0]["answer"]["cost_profile"],
            "images": images,
            "finished": True,
        },
    )


def show_demo_cvat(data_directory: Path, samples: list[dict]) -> None:
    identity = [(item["answer"]["image_id"], item["answer"]["model_version"]) for item in samples]
    batch_id = "bdd-demo-" + hashlib.sha256(repr(identity).encode()).hexdigest()[:12]
    directory = data_directory / "demo_batches" / batch_id
    with st.expander("Chuyển lô mẫu sang CVAT"):
        if (directory / "batch.json").is_file():
            show_uploaded_cvat(directory, read_batch(directory), sandbox_only=True)
            return
        st.caption("Lô mẫu được gửi vào dự án CVAT thử nghiệm cùng các khung YOLO.")
        if st.button("Gửi lô mẫu sang CVAT", key="send_demo_batch"):
            try:
                with st.spinner("Đang gửi lô mẫu…"):
                    stage_demo_batch(directory, samples)
                    send_batch_to_cvat(directory, sandbox=True)
            except (OSError, ValueError, RuntimeError, ModuleNotFoundError) as error:
                st.error(str(error))
            except Exception as error:
                st.error(f"Chưa gửi xong lô mẫu. ({type(error).__name__})")
            else:
                st.rerun()


def show_demo_evidence(experiments_directory: Path) -> None:
    report_path = experiments_directory / "final_test" / "report.json"
    results_path = report_path.with_name("policy_results.csv")
    if not (report_path.is_file() and results_path.is_file()):
        return
    report = json.loads(report_path.read_text(encoding="utf-8"))
    model = report.get("locked_policy", {}).get("variant")
    rows = pd.read_csv(results_path).set_index("method")
    method = "B10_adaptive_fusion" if "B10_adaptive_fusion" in rows.index else model
    if method not in rows.index:
        return
    result = rows.loc[method]
    costs = rows["cost_per_image"]
    comparisons = [
        experiment_cost_comparison(costs[method], costs.get(baseline), label)
        for baseline, label in (
            ("B1_always_correction", "luôn sửa nhãn"),
            ("B0_always_manual", "luôn gán từ đầu"),
        )
    ]
    with st.container(border=True):
        st.subheader(f"Kết quả trên {number_text(result['image_count'], 0)} ảnh kiểm tra")
        st.write(" ".join(filter(None, comparisons)))
        estimate = report.get("estimator_metrics", {}).get(model, {}).get("proxy_corr", {})
        if estimate.get("mae") is not None:
            source = " của mô hình gốc" if method != model else ""
            st.caption(
                f"Sai số tuyệt đối trung bình khi dự đoán chi phí sửa{source}: "
                f"{number_text(estimate['mae'])} giây mô phỏng/ảnh."
            )


def show_bdd_demo(data_directory: Path, experiments_directory: Path) -> None:
    samples = demo_samples(data_directory)
    if not samples:
        st.info("Chưa tìm thấy ảnh BDD100K có kết quả. Bạn có thể chuyển sang tải ảnh của mình.")
        return
    st.caption("Lô tính sẵn minh họa các mức công sửa khác nhau. Chọn một dòng để xem ảnh.")
    rows = pd.DataFrame(
        [
            {
                "Ảnh": demo_thumbnail(sample["path"]),
                "Chất lượng": number_text(sample["answer"]["quality_score"], 2),
                "Thao tác dự kiến": number_text(sample["answer"]["expected_operations"]),
                "Đề xuất": route_label(sample["answer"]["route"]),
            }
            for sample in samples
        ]
    )
    selected = st.dataframe(
        rows,
        column_config={"Ảnh": st.column_config.ImageColumn("Ảnh")},
        hide_index=True,
        row_height=47,
        height="auto",
        on_select="rerun",
        selection_mode="single-row",
        key="demo_rows",
    ).selection.rows
    position = selected[0] if selected and selected[0] < len(samples) else 0
    st.subheader(f"Ảnh {position + 1} / {len(samples)}")
    show_demo_image(data_directory, samples[position])
    show_demo_evidence(experiments_directory)
    show_demo_cvat(data_directory, samples)


def show_batch(data_directory: Path, experiments_directory: Path) -> None:
    st.title(PAGES["batch"])
    st.caption("Xem chất lượng khung YOLO và công dự kiến để sửa từng ảnh.")
    labels = {"demo": "Lô mẫu BDD100K", "upload": "Tải nhiều ảnh"}
    source = st.segmented_control(
        "Nguồn ảnh",
        list(labels),
        default="demo",
        format_func=labels.__getitem__,
        label_visibility="collapsed",
        key="batch_view",
    )
    if source == "upload":
        show_uploaded_batches(data_directory / "uploaded_batches")
        with st.expander("Kết quả BDD đã lưu"):
            show_saved_batch(data_directory)
    else:
        show_bdd_demo(data_directory, experiments_directory)


def load_demo_module():
    dashboard_directory = str(Path(__file__).resolve().parent)
    if dashboard_directory not in sys.path:
        sys.path.insert(0, dashboard_directory)
    import demo_page

    return demo_page


# ---------------------------------------------------------------- review queue and slices
SLICE_SOURCES = {
    "slices_predictions_p_bad.csv": "Dự đoán (không cần nhãn gốc): khả năng có lỗi nặng",
    "slices_predictions_p_critical_miss.csv": "Dự đoán: khả năng sót người",
    "slices_targets_bad.csv": "Đối chiếu nhãn gốc: tỉ lệ ảnh có lỗi nặng",
    "slices_targets_critical_miss.csv": "Đối chiếu nhãn gốc: tỉ lệ ảnh sót người",
}


def show_review_queue(data_directory: Path, split: str) -> None:
    queue_path = existing(data_directory / "decisions" / f"review_queue_{split}.csv")
    st.subheader("Kiểm tra ảnh nào trước?")
    if queue_path is None:
        st.info(f"Chưa có hàng đợi. Chạy `alce decide --split {split}`.")
        return
    queue = pd.read_csv(queue_path)
    budget = st.slider("Ngân sách kiểm tra (% số ảnh của lô)", 1, 100, 20, key="review_budget")
    inspected = queue.head(max(1, round(len(queue) * budget / 100)))
    columns = st.columns(3)
    columns[0].metric("Số ảnh trong lô", f"{len(queue):,}")
    columns[1].metric("Cảnh báo nghi sót người", f"{int(queue['missed_person_warning'].sum()):,}")
    columns[2].metric("Ảnh kiểm tra với ngân sách này", f"{len(inspected):,}")
    shown = inspected.rename(
        columns={
            "review_rank": "Thứ tự",
            "image_id": "Ảnh",
            "route": "Hướng xử lý",
            "missed_person_warning": "Nghi sót người",
            "p_critical_miss": "Khả năng sót người",
            "p_bad": "Khả năng có lỗi nặng",
        }
    )
    shown["Hướng xử lý"] = shown["Hướng xử lý"].map(route_label)
    st.dataframe(
        shown[["Thứ tự", "Ảnh", "Hướng xử lý", "Nghi sót người", "Khả năng sót người",
               "Khả năng có lỗi nặng"]],
        hide_index=True,
        width="stretch",
    )  # fmt: skip
    st.caption(
        "Ảnh nghi sót người luôn đứng đầu; các ảnh còn lại xếp theo khả năng có lỗi nặng. "
        "Hệ thống không đọc nhãn gốc khi xếp hàng."
    )


def show_review_priority_evidence(directory: Path) -> None:
    path = existing(directory / "review_priority.csv")
    if path is None:
        return
    table = pd.read_csv(path)
    st.subheader("Xếp hàng như vậy tìm được bao nhiêu ảnh lỗi?")
    problem_labels = {
        "bad": "Ảnh có lỗi nặng",
        "critical_miss": "Ảnh sót người",
        "effort_high": "Ảnh tốn nhiều công sửa",
    }
    problem = st.selectbox(
        "Loại ảnh cần tìm",
        [name for name in problem_labels if name in set(table["problem"])],
        format_func=problem_labels.__getitem__,
        key="review_problem",
    )
    chosen = table[table["problem"] == problem]
    chart = chosen.pivot_table(index="budget", columns="queue", values="recall")
    chart["Ngẫu nhiên"] = chart.index
    st.line_chart(chart.rename_axis("Ngân sách kiểm tra").reset_index(), x="Ngân sách kiểm tra")
    st.caption(
        "Trục dọc: tỉ lệ ảnh lỗi tìm được khi kiểm tra trước phần ảnh rủi ro nhất. "
        "Đường 'Ngẫu nhiên' là khi kiểm tra theo thứ tự bất kỳ. Khoảng tin cậy của chênh lệch "
        "so với B2b nằm trong file review_priority.csv."
    )


def show_slices(directory: Path) -> None:
    st.subheader("Detector hay sai ở nhóm ảnh nào?")
    files = {
        label: directory / name
        for name, label in SLICE_SOURCES.items()
        if (directory / name).is_file()
    }
    if not files:
        st.info("Chưa có bảng nhóm ảnh. Chạy `alce slice-report --split <tập>`.")
        return
    choice = st.selectbox("Nguồn số liệu", list(files), key="slice_source")
    table = pd.read_csv(files[choice])
    rate_column = next(name for name in table.columns if name.endswith("_rate"))
    shown = table.head(15).rename(
        columns={
            "slice": "Nhóm ảnh",
            "image_count": "Số ảnh",
            rate_column: "Tỉ lệ",
            "rate_ratio": "Gấp mấy lần trung bình",
            "above_average": "Chắc chắn cao hơn trung bình",
        }
    )
    st.dataframe(
        shown[["Nhóm ảnh", "Số ảnh", "Tỉ lệ", "Gấp mấy lần trung bình",
               "Chắc chắn cao hơn trung bình"]],
        hide_index=True,
        width="stretch",
    )  # fmt: skip
    st.caption(
        "Nhóm theo thời điểm, thời tiết, loại đường và số khung pre-label (một thuộc tính hoặc "
        "cặp hai thuộc tính). 'Chắc chắn cao hơn' khi cận dưới khoảng tin cậy 95% vẫn trên "
        "mức trung bình."
    )


def show_batch_workload(directory: Path, split: str) -> None:
    path = existing(directory / "workload.json")
    st.subheader("Cả lô tốn bao nhiêu công?")
    if path is None:
        st.info(f"Chưa có ước lượng. Chạy `alce workload --split {split}`.")
        return
    workload = json.loads(path.read_text(encoding="utf-8"))
    total = workload["total"]
    columns = st.columns(3)
    columns[0].metric("Số ảnh", f"{total['images']:,}")
    columns[1].metric("Dự đoán", f"{total['predicted_seconds'] / 3600:.1f} giờ")
    if total.get("lower") is not None and total.get("upper") is not None:
        columns[2].metric(
            f"Khoảng {total.get('confidence', 0.9):.0%}",
            f"{total['lower'] / 3600:.1f}–{total['upper'] / 3600:.1f} giờ",
        )
    by_route = pd.DataFrame(workload["by_route"])
    if not by_route.empty:
        by_route["route"] = by_route["route"].map(route_label)
        by_route["predicted_seconds"] = by_route["predicted_seconds"] / 3600
        st.dataframe(
            by_route.rename(
                columns={"route": "Hướng xử lý", "images": "Số ảnh",
                         "predicted_seconds": "Giờ dự đoán"}
            ),
            hide_index=True,
        )  # fmt: skip
    check = workload.get("held_out_batch_check")
    if check:
        st.caption(
            f"Kiểm tra trên các lô {check['batch_size']} ảnh của tập hiệu chỉnh: khoảng chứa "
            f"tổng thật {check['coverage']:.0%} số lần (mục tiêu {check['confidence']:.0%}), "
            f"sai số trung vị {check['median_relative_error']:.1%}. Giây mô phỏng, chưa phải "
            "thời gian đo trên người."
        )


def show_review_page(data_directory: Path, experiments_directory: Path, split: str) -> None:
    st.title(PAGES["review"])
    show_batch_workload(experiments_directory / split, split)
    show_review_queue(data_directory, split)
    show_review_priority_evidence(experiments_directory / split)
    show_slices(experiments_directory / split)


# ---------------------------------------------------------------- layout
st.set_page_config(page_title="ALCE · Lô gán nhãn", layout="wide")
st.markdown(STYLES, unsafe_allow_html=True)
data, experiments = resolve_path("data"), resolve_path("experiments")
st.sidebar.markdown("### ALCE")
st.sidebar.caption("Kiểm tra nhãn ảnh giao thông")
page = st.session_state.setdefault("active_page", "demo")


def select_page(page_id: str) -> None:
    st.session_state["active_page"] = page_id


with st.sidebar.container(key="page_navigation"):
    for page_id, label in PAGES.items():
        st.button(
            label,
            key=f"navigate_{page_id}",
            type="primary" if page == page_id else "secondary",
            width="stretch",
            on_click=select_page,
            args=(page_id,),
        )
split = "final_test"
if page not in ("demo", "retake", "results", "evidence", "analysis", "batch"):
    split = st.sidebar.selectbox(
        "Tập dữ liệu", list(SPLIT_LABELS), format_func=SPLIT_LABELS.__getitem__
    )
decisions_path = existing(data / "decisions" / f"decisions_{split}.parquet")
results_path = existing(experiments / split / "policy_results.csv")

if page == "demo":
    load_demo_module().show_demo_page(API_URL, REPOSITORY_ROOT)
elif page == "retake":
    load_demo_module().show_retake_page(REPOSITORY_ROOT)
elif page == "results":
    load_demo_module().show_results_page(REPOSITORY_ROOT)
elif page == "evidence":
    load_demo_module().show_evidence_page(REPOSITORY_ROOT)
elif page == "analysis":
    show_analysis_page(data)
elif page == "overview":
    show_overview(decisions_path, results_path, split)
elif page == "history":
    show_image_inspection(data, decisions_path, split)
elif page == "evaluation":
    show_offline_evaluation(data, decisions_path)
elif page == "experiments":
    show_experiments(experiments, results_path, split)
elif page == "review":
    show_review_page(data, experiments, split)
else:
    show_batch(data, experiments)
