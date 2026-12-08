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

import hashlib
import html
import io
import json
import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet as parquet
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from alce.configuration import load_configuration, resolve_path
from alce.data.schema import BDD_CLASSES, ROUTES

API_URL = os.environ.get("ALCE_API_URL", "http://127.0.0.1:8000").rstrip("/")
MAXIMUM_UPLOAD_BYTES = 25 * 1024 * 1024  # same limit as the API
SAMPLE_IMAGE_LIMIT = 300
DISCLAIMER = (
    "Thời gian là giây mô phỏng, tính từ số thao tác sửa theo bảng đơn giá giả định; "
    "không phải thời gian người gán nhãn đo được."
)
NO_DATA = "Chưa có dữ liệu"

ROUTE_LABELS = {"ACCEPT": "Giữ nguyên", "CORRECTION": "Sửa nhãn", "MANUAL": "Gán nhãn từ đầu"}
ROUTE_SUMMARIES = {
    "ACCEPT": "Dùng pre-label như hiện tại, không cần người sửa.",
    "CORRECTION": "Giữ các khung YOLO và cho người gán nhãn sửa lại.",
    "MANUAL": "Bỏ các khung YOLO, người gán nhãn vẽ lại từ đầu.",
}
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
PAGES = (
    "Phân tích ảnh",
    "Tổng quan",
    "Xem từng ảnh",
    "Đánh giá offline",
    "Thí nghiệm",
    "Xử lý theo lô",
)
SPLIT_LABELS = {
    "final_test": "final_test (tập kiểm tra cuối)",
    "calibration": "calibration (tập hiệu chỉnh)",
    "estimator_val": "estimator_val (tập chọn tham số)",
}

STYLES = """
<style>
:root {
  --alce-border: #E2E8F0;
  --alce-muted: #475569;
  --alce-primary: #2563EB;
}
.block-container { max-width: 1440px; padding-top: 2rem; }
h1 { font-size: 1.6rem !important; font-weight: 600 !important; }
h2 { font-size: 1.25rem !important; font-weight: 600 !important; }
h3 { font-size: 1.05rem !important; font-weight: 600 !important; }
*:focus-visible { outline: 2px solid var(--alce-primary) !important; outline-offset: 2px; }
.alce-lead { color: var(--alce-muted); margin: -0.5rem 0 1rem 0; line-height: 1.5; }
.alce-status { font-size: 0.875rem; color: var(--alce-muted); margin-bottom: 0.75rem; }
.alce-status strong { color: #166534; }
.alce-tag {
  display: inline-block; border: 1px solid #CBD5E1; border-radius: 4px; padding: 0 0.4rem;
  font-size: 0.8rem; font-weight: 600; color: #334155; background: #F1F5F9;
  margin-bottom: 0.5rem;
}
.alce-route {
  border: 1px solid var(--alce-border); border-left: 6px solid var(--route-color);
  background: #FFFFFF; border-radius: 6px; padding: 0.9rem 1rem; margin-bottom: 1rem;
}
.alce-route .eyebrow { font-size: 0.8rem; color: var(--alce-muted); letter-spacing: 0.02em; }
.alce-route .name { font-size: 1.6rem; font-weight: 700; color: var(--route-color);
  line-height: 1.25; margin: 0.15rem 0; }
.alce-route .code { font-size: 0.8rem; color: var(--alce-muted); font-weight: 500; }
.alce-route .summary { margin: 0.25rem 0 0.5rem 0; font-weight: 500; }
.alce-route .reason { margin: 0; color: #334155; line-height: 1.5; }
.alce-costs { border: 1px solid var(--alce-border); background: #FFFFFF; border-radius: 6px;
  padding: 0.75rem 1rem; margin-bottom: 0.75rem; }
.alce-costs .title { font-weight: 600; margin-bottom: 0.5rem; }
.alce-cost-row { margin: 0.5rem 0; }
.alce-cost-row .label { display: flex; justify-content: space-between; gap: 0.5rem;
  font-size: 0.95rem; }
.alce-cost-row .value { font-variant-numeric: tabular-nums; font-weight: 600; }
.alce-cost-row .track { height: 10px; background: #F1F5F9; border-radius: 3px;
  margin-top: 0.25rem; }
.alce-cost-row .bar { height: 10px; background: #94A3B8; border-radius: 3px; }
.alce-cost-row.chosen .bar { background: var(--alce-primary); }
.alce-cost-row.chosen .label { font-weight: 600; }
.alce-costs .note { font-size: 0.85rem; color: var(--alce-muted); margin-top: 0.5rem;
  line-height: 1.45; }
</style>
"""
ROUTE_COLORS = {"ACCEPT": "#15803D", "CORRECTION": "#1D4ED8", "MANUAL": "#B91C1C"}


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
    if response.status_code in (400, 413, 415):
        detail = response.json().get("detail", "") if response.content else ""
        raise AnalysisError(f"API từ chối tệp này ({response.status_code}): {detail}")
    if not response.ok:
        raise AnalysisError(f"API báo lỗi {response.status_code}: {response.text[:300]}")
    return response.json()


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
    """One Vietnamese sentence on why this route, from the numbers the policy used."""
    route = answer.get("route")
    correction = answer.get("proxy_correction_seconds")
    manual = answer.get("proxy_manual_seconds")
    p_bad = answer.get("p_bad")
    if route == "ACCEPT":
        return (
            f"Xác suất pre-label có lỗi nghiêm trọng chỉ khoảng {percent_text(p_bad)}, "
            "đạt các ngưỡng an toàn đã kiểm định trên tập hiệu chỉnh."
        )
    if correction is None or manual is None:
        return "Thiếu ước lượng chi phí cho ảnh này."
    gap = abs(float(manual) - float(correction))
    blocked = (
        f"Chưa đủ an toàn để giữ nguyên (xác suất có lỗi nghiêm trọng {percent_text(p_bad)}). "
    )
    if route == "CORRECTION":
        return (
            blocked + f"Sửa pre-label dự kiến nhanh hơn gán từ đầu khoảng "
            f"{number_text(gap)} giây mô phỏng."
        )
    return (
        blocked + "Gán từ đầu dự kiến không tốn hơn sửa "
        f"(chênh {number_text(gap)} giây mô phỏng), vì nhiều khung YOLO phải xóa hoặc chỉnh."
    )


def route_card_html(answer: dict) -> str:
    route = answer.get("route", "")
    return (
        f'<div class="alce-route" style="--route-color: {ROUTE_COLORS.get(route, "#334155")}" '
        'role="status" aria-live="polite">'
        '<div class="eyebrow">ĐỀ XUẤT CỦA HỆ THỐNG</div>'
        f'<div class="name">{html.escape(route_label(route))} '
        f'<span class="code">({html.escape(route)})</span></div>'
        f'<p class="summary">{html.escape(ROUTE_SUMMARIES.get(route, ""))}</p>'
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
        rows.insert(0, ("ACCEPT", "Giữ nguyên", answer.get("proxy_accept_seconds", 0.0)))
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
    expected = {name: float(row[f"expected_{name}"]) for name in OPERATION_LABELS}
    return {
        "image_id": image_id,
        "route": row["route"],
        "reason": row["reason"],
        "quality_score": float(row["quality"]),
        "p_bad": float(row["p_bad"]),
        "p_critical_miss": None
        if pd.isna(row["p_critical_miss"])
        else float(row["p_critical_miss"]),
        "n_predictions": int(row["n_pred"]),
        "expected_errors": expected,
        "expected_operations": sum(expected.values()),
        "estimated_gt_count": None,
        "proxy_correction_seconds": float(row["cost_correction"]),
        "proxy_manual_seconds": float(row["cost_manual"]),
        "proxy_delta_seconds": float(row["cost_manual"] - row["cost_correction"]),
        "proxy_delta_interval_90": [float(row["delta_low"]), float(row["delta_high"])],
        "proxy_accept_seconds": 0.0,
        "ood_score": float(row["ood_score"]),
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


def read_upload(upload) -> tuple[bytes | None, str | None]:
    """(content, error message) for an uploaded file."""
    content = upload.getvalue()
    if len(content) > MAXIMUM_UPLOAD_BYTES:
        return None, "Tệp lớn hơn 25 MB. Chọn ảnh nhỏ hơn."
    try:
        with Image.open(io.BytesIO(content)) as opened:
            image_format = opened.format
            opened.verify()
    except (UnidentifiedImageError, OSError):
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
        expected = answer.get("expected_errors") or {}
        st.dataframe(
            pd.DataFrame(
                {
                    "Thao tác": list(OPERATION_LABELS.values()),
                    "Dự đoán": [number_text(expected.get(name)) for name in OPERATION_LABELS],
                    "Thực tế từ nhãn gốc": [int(truth[f"n_{name}"]) for name in OPERATION_LABELS],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.markdown(
            f"Luồng tốt nhất theo nhãn gốc: **{route_label(truth['oracle_route'])}** "
            f"({truth['oracle_route']})"
        )


def show_analysis_page(data_directory: Path) -> None:
    st.title("Phân tích pre-label")
    st.markdown(
        '<p class="alce-lead">Chọn một ảnh, bấm <strong>Phân tích ảnh</strong>. Hệ thống chạy '
        "YOLO để tạo khung, ước lượng lỗi và chi phí sửa, rồi đề xuất giữ nguyên, sửa nhãn hay "
        "gán nhãn từ đầu.</p>",
        unsafe_allow_html=True,
    )
    health = api_health(API_URL)
    status_column, retry_column = st.columns([5, 1], vertical_alignment="center")
    if health is None:
        status_column.warning(
            f"Chưa kết nối được API phân tích ({API_URL}). Mở terminal và chạy `alce serve`. "
            "Trong lúc đó, ảnh mẫu BDD vẫn xem được kết quả đã tính sẵn (nếu có)."
        )
    else:
        status_column.markdown(
            '<div class="alce-status"><strong>Đã kết nối API</strong> · mô hình '
            f"{html.escape(str(health.get('model_version', '?')))} · detector "
            f"{html.escape(str(health.get('detector_version', '?')))}</div>",
            unsafe_allow_html=True,
        )
    if retry_column.button("Kiểm tra lại kết nối", width="stretch"):
        api_health.clear()
        st.rerun()

    controls = st.columns([2, 3, 2], vertical_alignment="bottom")
    source = controls[0].radio("Nguồn ảnh", ["Ảnh mẫu BDD", "Tải ảnh lên"], horizontal=True)
    content, file_name, image_id, upload_error = None, "image.jpg", None, None
    if source == "Ảnh mẫu BDD":
        samples = sample_images(data_directory)
        if samples.empty:
            controls[1].info("Không tìm thấy ảnh mẫu trên máy này.")
        else:
            image_id = controls[1].selectbox(
                "Ảnh mẫu",
                samples["image_id"].tolist(),
                help="Ảnh trong tập kiểm tra BDD có trên máy này.",
            )
            path = Path(samples.set_index("image_id").at[image_id, "path"])
            content, file_name = path.read_bytes(), path.name
    else:
        upload = controls[1].file_uploader(
            "Ảnh JPEG hoặc PNG, tối đa 25 MB", type=["jpg", "jpeg", "png"]
        )
        if upload is not None:
            content, upload_error = read_upload(upload)
            file_name = upload.name
    profiles = list(load_configuration("cost_profiles")["profiles"])
    profile = controls[2].selectbox(
        "Bảng đơn giá", profiles, help="Đơn giá (giây) cho mỗi thao tác khi tính chi phí mô phỏng."
    )
    if upload_error:
        st.error(upload_error)

    offline_sample = health is None and source == "Ảnh mẫu BDD"
    can_analyse = content is not None and (health is not None or offline_sample)
    analyse = st.button(
        "Phân tích ảnh",
        type="primary",
        disabled=not can_analyse,
        help=None if can_analyse else "Cần chọn ảnh hợp lệ và có kết nối API.",
    )
    if content is None:
        if not upload_error:
            st.info("Chưa có ảnh. Chọn một ảnh mẫu hoặc tải ảnh lên để bắt đầu.")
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
            with st.spinner("Đang phân tích ảnh: YOLO, trích đặc trưng, ước lượng, đề xuất..."):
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
        left, right = st.columns([3, 2], gap="large")
        left.image(image, caption=f"{file_name} · chưa phân tích", width="stretch")
        right.info(
            "Ảnh đã sẵn sàng. Bấm **Phân tích ảnh** để xem "
            + ("kết quả tính sẵn (API chưa chạy)." if offline_sample else "khung YOLO và đề xuất.")
        )
        return

    answer = stored["answer"]
    if stored["sample"] and answer.get("cost_profile") != profile:
        st.caption(f"Kết quả tính sẵn dùng bảng đơn giá {answer.get('cost_profile')}.")
    left, right = st.columns([3, 2], gap="large")
    with left:
        show_numbers = st.toggle("Hiện số thứ tự trên khung", value=True)
        boxes = [tuple(box["box_xyxy"]) for box in answer.get("prelabels", [])]
        st.image(
            draw_numbered_boxes(image, boxes, show_numbers),
            caption=f"{len(boxes)} khung YOLO (pre-label) trên {file_name}",
            width="stretch",
        )
    with right:
        if stored["sample"]:
            st.markdown(
                '<span class="alce-tag">KẾT QUẢ MẪU · tính sẵn bằng alce decide, không qua API'
                "</span>",
                unsafe_allow_html=True,
            )
        st.markdown(route_card_html(answer), unsafe_allow_html=True)
        st.markdown(cost_comparison_html(answer), unsafe_allow_html=True)
        st.markdown("**Các khung YOLO**")
        show_box_table(answer.get("prelabels", []))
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
        columns[3].metric("Tỉ lệ giữ nguyên", percent_text((decisions["route"] == "ACCEPT").mean()))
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
    st.title("Xem từng ảnh")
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
    st.title("Đánh giá offline (dùng nhãn gốc)")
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


def show_experiments(experiments_directory: Path, results_path: Path | None, split: str) -> None:
    st.title("Thí nghiệm")
    directory = experiments_directory / split
    if results_path is None:
        st.info(f"{NO_DATA}: chạy `alce evaluate --split {split}` trước.")
    else:
        st.subheader("Kết quả các policy")
        st.dataframe(pd.read_csv(results_path), hide_index=True)
    report = existing(directory / "report.json")
    if report is not None:
        st.subheader("So sánh từng cặp (bootstrap)")
        st.json(
            json.loads(report.read_text(encoding="utf-8"))["paired_comparisons"], expanded=False
        )
    curves_path = existing(directory / "risk_coverage_curves.csv")
    if curves_path is not None:
        st.subheader("Rủi ro – độ phủ: giữ nguyên các ảnh an toàn nhất trước")
        st.caption(
            "Độ phủ = tỉ lệ ảnh được giữ nguyên không cần xem; rủi ro = tỉ lệ ảnh đã giữ nguyên "
            "mà vẫn cần sửa. Đường càng thấp càng tốt (AURC nhỏ hơn)."
        )
        curves = pd.read_csv(curves_path)
        st.line_chart(curves, x="coverage", y="risk", color="method")
        if report is not None:
            summary = json.loads(report.read_text(encoding="utf-8")).get("risk_coverage", {})
            st.dataframe(
                pd.DataFrame(
                    {"method": list(summary), "aurc": [item["aurc"] for item in summary.values()]}
                ).sort_values("aurc"),
                hide_index=True,
            )
    near_tie_path = existing(directory / "correction_manual_near_tie.csv")
    if near_tie_path is not None:
        st.subheader("Sửa nhãn hay gán từ đầu khi chi phí gần bằng nhau")
        st.caption(
            "Ảnh mà cả policy lẫn oracle đều không giữ nguyên, chia theo chênh lệch dự đoán "
            "|C_m − C_c|: tỉ lệ chọn sai và chi phí phát sinh."
        )
        st.dataframe(pd.read_csv(near_tie_path), hide_index=True)
    levels_path = existing(directory / "risk_coverage_levels.csv")
    if levels_path is not None:
        st.subheader("Độ phủ ở từng mức rủi ro chấp nhận (ngưỡng chọn trên tập hiệu chỉnh)")
        st.dataframe(pd.read_csv(levels_path), hide_index=True)
    for path in sorted(directory.glob("subgroups_*.csv")):
        st.subheader(f"Theo nhóm: {path.stem}")
        st.dataframe(pd.read_csv(path), hide_index=True)
    for path in sorted((directory / "sensitivity").glob("noisy_prelabel_*.csv")):
        noisy = pd.read_csv(path)
        st.subheader(f"Pre-label nhiễu: khi nào gán từ đầu có lợi? ({path.stem})")
        st.caption(
            "Đơn giá kiểm một khung (verify) và xóa khung thừa (delete) tăng dần, các đơn giá khác "
            "giữ như bảng gốc. Tỉ lệ ảnh oracle và policy chọn gán từ đầu."
        )
        st.line_chart(noisy, x="verify", y=["oracle_manual_share", "manual_share"])
        st.dataframe(noisy, hide_index=True)
    for path in sorted((directory / "sensitivity").glob("profiles_*.csv")):
        profiles = pd.read_csv(path)
        st.subheader(f"Độ nhạy theo bảng đơn giá: {path.stem}")
        st.bar_chart(profiles["saving_vs_manual_percent"].round().value_counts().sort_index())
    st.caption(DISCLAIMER)


def show_batch(data_directory: Path, decisions_path: Path | None, split: str) -> None:
    st.title("Xử lý theo lô")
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


# ---------------------------------------------------------------- layout
st.set_page_config(page_title="ALCE · Phân tích pre-label", layout="wide")
st.markdown(STYLES, unsafe_allow_html=True)
data, experiments = resolve_path("data"), resolve_path("experiments")
st.sidebar.markdown("### ALCE")
st.sidebar.caption("Ước lượng chi phí sửa pre-label")
page = st.sidebar.radio("Trang", PAGES)
split = "final_test"
if page != PAGES[0]:
    split = st.sidebar.selectbox(
        "Tập dữ liệu", list(SPLIT_LABELS), format_func=SPLIT_LABELS.__getitem__
    )
st.sidebar.caption(DISCLAIMER)
decisions_path = existing(data / "decisions" / f"decisions_{split}.parquet")
results_path = existing(experiments / split / "policy_results.csv")

if page == "Phân tích ảnh":
    show_analysis_page(data)
elif page == "Tổng quan":
    show_overview(decisions_path, results_path, split)
elif page == "Xem từng ảnh":
    show_image_inspection(data, decisions_path, split)
elif page == "Đánh giá offline":
    show_offline_evaluation(data, decisions_path)
elif page == "Thí nghiệm":
    show_experiments(experiments, results_path, split)
else:
    show_batch(data, decisions_path, split)
