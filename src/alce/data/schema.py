"""Table schemas (PROJECT_PLAN §7.2) and the class list.

Target store (targets.parquet, ground_truth.parquet) is kept apart from the inference store
(manifest without GT counts, predictions, features, decisions). Bump SCHEMA_VERSION whenever
a column changes meaning.
"""

from __future__ import annotations

import pyarrow as pa

SCHEMA_VERSION = "3.2"

# class_id = position in this list (detector, predictions, CVAT labels).
BDD_CLASSES = (
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign",
)
CLASS_ID_BY_NAME = {name: index for index, name in enumerate(BDD_CLASSES)}


def bdd_class_name(class_id: int) -> str:
    index = int(class_id)
    if index != class_id or not 0 <= index < len(BDD_CLASSES):
        raise ValueError(f"invalid BDD class id: {class_id!r}")
    return BDD_CLASSES[index]


SPLIT_NAMES = (
    "detector_train",
    "detector_val",
    "estimator_train",
    "estimator_val",
    "calibration",
    "final_test",
)
ESTIMATOR_SPLITS = ("estimator_train", "estimator_val", "calibration", "final_test")

ROUTE_ACCEPT = "ACCEPT"
ROUTE_CORRECTION = "CORRECTION"
ROUTE_MANUAL = "MANUAL"
ROUTES = (ROUTE_ACCEPT, ROUTE_CORRECTION, ROUTE_MANUAL)

OPERATION_NAMES = ("add", "delete", "resize", "relabel")
EFFORT_LOW = "Low"
EFFORT_MEDIUM = "Medium"
EFFORT_HIGH = "High"
EFFORT_LEVELS = (EFFORT_LOW, EFFORT_MEDIUM, EFFORT_HIGH)  # ordered, retake effort index
CRITICAL_CLASSES = ("pedestrian", "rider")  # critical FN recall (PROJECT_PLAN §8.2)


def _schema(table_name: str, fields: list[pa.Field]) -> pa.Schema:
    return pa.schema(fields, metadata={"table": table_name, "schema_version": SCHEMA_VERSION})


MANIFEST_SCHEMA = _schema(
    "manifest",
    [
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("path", pa.string(), nullable=False),
        pa.field("official_split", pa.string(), nullable=False),  # BDD train | val
        pa.field("split", pa.string(), nullable=False),
        pa.field("group_id", pa.string(), nullable=False),
        pa.field("width", pa.int32(), nullable=False),
        pa.field("height", pa.int32(), nullable=False),
        pa.field("weather", pa.string(), nullable=False),
        pa.field("scene", pa.string(), nullable=False),
        pa.field("time_of_day", pa.string(), nullable=False),
        pa.field("sha256", pa.string(), nullable=False),
    ],
)

GROUND_TRUTH_SCHEMA = _schema(
    "ground_truth",
    [
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("box_index", pa.int32(), nullable=False),
        pa.field("x1", pa.float32(), nullable=False),  # original-image pixels
        pa.field("y1", pa.float32(), nullable=False),
        pa.field("x2", pa.float32(), nullable=False),
        pa.field("y2", pa.float32(), nullable=False),
        pa.field("class_id", pa.int8(), nullable=False),
        pa.field("occluded", pa.bool_(), nullable=False),
        pa.field("truncated", pa.bool_(), nullable=False),
    ],
)

PREDICTIONS_SCHEMA = _schema(
    "predictions",
    [
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("pred_id", pa.int32(), nullable=False),  # 0.. by descending confidence
        pa.field("x1", pa.float32(), nullable=False),  # original-image pixels
        pa.field("y1", pa.float32(), nullable=False),
        pa.field("x2", pa.float32(), nullable=False),
        pa.field("y2", pa.float32(), nullable=False),
        pa.field("class_id", pa.int8(), nullable=False),
        pa.field("confidence", pa.float32(), nullable=False),
        pa.field("is_prelabel", pa.bool_(), nullable=False),  # confidence >= locked threshold
        pa.field("detector_version", pa.string(), nullable=False),
    ],
)

TARGETS_SCHEMA = _schema(
    "targets",
    [
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("n_pred", pa.int32(), nullable=False),
        pa.field("n_gt", pa.int32(), nullable=False),
        pa.field("n_add", pa.int32(), nullable=False),
        pa.field("n_delete", pa.int32(), nullable=False),
        pa.field("n_resize", pa.int32(), nullable=False),
        pa.field("n_relabel", pa.int32(), nullable=False),
        pa.field("n_keep", pa.int32(), nullable=False),
        pa.field("n_gt_critical", pa.int32(), nullable=False),  # pedestrian + rider GT
        pa.field("n_add_critical", pa.int32(), nullable=False),  # of which missed (ADD)
        pa.field("quality", pa.float32(), nullable=False),
        pa.field("precision_50", pa.float32(), nullable=False),
        pa.field("recall_50", pa.float32(), nullable=False),
        pa.field("f1_50", pa.float32(), nullable=False),
        pa.field("matched_iou_mean", pa.float32(), nullable=True),
        pa.field("small_box_pixel_deviation_mean", pa.float32(), nullable=True),
        pa.field("proxy_corr", pa.float32(), nullable=False),
        pa.field("proxy_manual", pa.float32(), nullable=False),
        pa.field("proxy_delta", pa.float32(), nullable=False),
        pa.field("proxy_accept", pa.float32(), nullable=False),
        pa.field("bad", pa.int8(), nullable=False),  # decision definition (bad_definition)
        pa.field("bad_any", pa.int8(), nullable=False),  # any operation > 0 (strict, reports)
        pa.field("bad_severe", pa.int8(), nullable=False),  # a severe error (reports)
        pa.field("n_severe", pa.int32(), nullable=False),  # errors on objects that matter
        # pedestrian / rider that matters not boxed as a person (missed, other class, IoU < 0.5)
        pa.field("critical_miss", pa.int8(), nullable=False),
        # retake effort index (simulator/effort.py)
        pa.field("n_relabel_similar", pa.int32(), nullable=False),  # car -> truck and alike
        # severity-weighted RELABEL count: lets sensitivity re-price relabel without rebuilding
        pa.field("weighted_relabel", pa.float32(), nullable=False),
        pa.field("weighted_error_seconds", pa.float32(), nullable=False),  # W_err
        pa.field("recheck_seconds", pa.float32(), nullable=False),  # R
        pa.field("scratch_seconds", pa.float32(), nullable=False),  # weighted from-scratch cost
        pa.field("effort", pa.float32(), nullable=False),  # E in [0, 1]
        pa.field("effort_level", pa.string(), nullable=False),  # Low | Medium | High
        pa.field("oracle_route", pa.string(), nullable=False),
        pa.field("cost_profile", pa.string(), nullable=False),
    ],
)

DECISIONS_SCHEMA = _schema(
    "decisions",
    [
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("n_pred", pa.int32(), nullable=False),
        pa.field("expected_add", pa.float32(), nullable=False),
        pa.field("expected_delete", pa.float32(), nullable=False),
        pa.field("expected_resize", pa.float32(), nullable=False),
        pa.field("expected_relabel", pa.float32(), nullable=False),
        pa.field("quality", pa.float32(), nullable=False),
        pa.field("p_bad", pa.float32(), nullable=False),
        pa.field("p_critical_miss", pa.float32(), nullable=True),
        pa.field("cost_correction", pa.float32(), nullable=False),
        pa.field("cost_manual", pa.float32(), nullable=False),
        pa.field("delta_low", pa.float32(), nullable=False),
        pa.field("delta_high", pa.float32(), nullable=False),
        pa.field("ood_score", pa.float32(), nullable=False),
        pa.field("route", pa.string(), nullable=False),
        pa.field("called_jev", pa.bool_(), nullable=False),
        pa.field("jev_status", pa.string(), nullable=False),
        pa.field("reason", pa.string(), nullable=False),
        pa.field("model_version", pa.string(), nullable=False),
        pa.field("cost_profile", pa.string(), nullable=False),
    ],
)


def check_table_schema(table: pa.Table, expected: pa.Schema) -> None:
    """Raise if the column names or types differ from the expected schema."""
    actual = [(field.name, field.type) for field in table.schema]
    wanted = [(field.name, field.type) for field in expected]
    if actual != wanted:
        raise ValueError(
            f"table '{expected.metadata[b'table'].decode()}' columns differ from schema "
            f"{SCHEMA_VERSION}: got {actual}, expected {wanted}"
        )
