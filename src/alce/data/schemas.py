"""Data contracts (PROJECT_PLAN §7). Change only via reviewed commit + SCHEMA_VERSION bump (I8).

Column names are the frozen §7 names (tp, fp, bdd_cls, ...). Tables are added here by the
task that first writes them.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as compute
import pyarrow.parquet as parquet

SCHEMA_VERSION = "1"

YOLO_PREDICTIONS_SCHEMA = pa.schema(
    [
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("box_id", pa.int32(), nullable=False),
        pa.field("head", pa.string(), nullable=False),  # o2o | o2m
        pa.field("cx", pa.float32(), nullable=False),  # normalised 0-1 on the original image
        pa.field("cy", pa.float32(), nullable=False),
        pa.field("w", pa.float32(), nullable=False),
        pa.field("h", pa.float32(), nullable=False),
        pa.field("conf", pa.float32(), nullable=False),
        pa.field("coco_cls", pa.int16(), nullable=False),
        pa.field("bdd_cls", pa.string(), nullable=True),  # None = unmappable
        pa.field("top2_margin", pa.float32(), nullable=False),
        pa.field("cls_entropy", pa.float32(), nullable=False),
        pa.field("is_prelabel", pa.bool_(), nullable=False),  # o2o & conf >= tau_pre & mappable
    ],
    metadata={"table": "yolo_preds"},
)

TARGETS_SCHEMA = pa.schema(
    [
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("tp", pa.int32(), nullable=False),  # matched pairs incl. loc + cls
        pa.field("fp", pa.int32(), nullable=False),  # unmatched boxes incl. dup
        pa.field("fn", pa.int32(), nullable=False),
        pa.field("n_loc", pa.int32(), nullable=False),
        pa.field("n_cls", pa.int32(), nullable=False),
        pa.field("n_dup", pa.int32(), nullable=False),
        pa.field("n_ignored", pa.int32(), nullable=False),  # boxes on small-GT ignore regions
        pa.field("n_gt", pa.int32(), nullable=False),  # GT excluding ignore regions
        pa.field("q_proxy", pa.float64(), nullable=False),
        pa.field("t_proxy", pa.float64(), nullable=True),
        pa.field("t_proxy_version", pa.string(), nullable=False),
        pa.field("fn_boxes", pa.string(), nullable=False),  # JSON [[cx,cy,w,h,bdd_cls], ...]
        pa.field("box_labels", pa.string(), nullable=False),  # JSON {box_id: [label, iou]}
    ],
    metadata={"table": "targets"},
)

CVAT_TIMES_SCHEMA = pa.schema(
    [
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("annotator", pa.string(), nullable=False),
        pa.field("branch", pa.string(), nullable=False),  # correct | manual
        pa.field("job_id", pa.int32(), nullable=False),  # job id in the member's own CVAT
        pa.field("active_seconds", pa.float64(), nullable=False),
        pa.field("n_events", pa.int32(), nullable=False),  # client events while on screen
        pa.field("n_actions", pa.int32(), nullable=False),  # annotation-changing events
        pa.field("n_visits", pa.int32(), nullable=False),  # times the image was opened
        pa.field("start_ts", pa.timestamp("ms", tz="UTC"), nullable=False),
        pa.field("end_ts", pa.timestamp("ms", tz="UTC"), nullable=False),
        pa.field("excluded", pa.bool_(), nullable=False),
        pa.field("exclude_reason", pa.string(), nullable=True),  # warmup|in_progress|skimmed
        pa.field("s_hat", pa.float64(), nullable=True),  # annotator speed, P3-T6
        pa.field("t_norm", pa.float64(), nullable=True),  # active_seconds / s_hat, P3-T6
    ],
    metadata={"table": "cvat_times"},
)

_PRIMARY_KEYS = {
    "yolo_preds": ("image_id", "box_id"),
    "targets": ("image_id",),
    "cvat_times": ("image_id", "annotator", "branch"),
}
_ALLOWED_VALUES = {
    "yolo_preds": {"head": {"o2o", "o2m"}},
    "cvat_times": {
        "branch": {"correct", "manual"},
        "exclude_reason": {None, "warmup", "in_progress", "skimmed"},
    },
}
_UNIT_INTERVAL_COLUMNS = {
    "yolo_preds": ("cx", "cy", "w", "h", "conf"),
    "targets": ("q_proxy",),
}


def _table_name(schema: pa.Schema) -> str:
    return (schema.metadata or {}).get(b"table", b"").decode()


def validate_table(table: pa.Table, schema: pa.Schema) -> None:
    """Raise ValueError unless `table` matches `schema` and its value rules."""
    if table.schema.names != schema.names:
        raise ValueError(f"columns {table.schema.names} != expected {schema.names}")
    for field in schema:
        column = table.column(field.name)
        if column.type != field.type:
            raise ValueError(f"column '{field.name}' has type {column.type}, expected {field.type}")
        if not field.nullable and column.null_count:
            raise ValueError(f"column '{field.name}' has {column.null_count} nulls")

    table_name = _table_name(schema)
    for column_name, allowed in _ALLOWED_VALUES.get(table_name, {}).items():
        unexpected = set(table.column(column_name).to_pylist()) - allowed
        if unexpected:
            raise ValueError(
                f"column '{column_name}' has values {sorted(unexpected)} outside {sorted(allowed)}"
            )
    for column_name in _UNIT_INTERVAL_COLUMNS.get(table_name, ()):
        inside = compute.and_(
            compute.greater_equal(table[column_name], 0), compute.less_equal(table[column_name], 1)
        )
        if table.num_rows and not compute.all(inside).as_py():
            raise ValueError(f"column '{column_name}' has values outside [0, 1]")
    primary_key = _PRIMARY_KEYS.get(table_name)
    if primary_key and table.num_rows:
        unique_count = table.group_by(list(primary_key)).aggregate([]).num_rows
        if unique_count != table.num_rows:
            raise ValueError(f"duplicate keys {primary_key}")
    if table_name == "yolo_preds" and table.num_rows:
        unmappable_prelabel = compute.and_(table["is_prelabel"], compute.is_null(table["bdd_cls"]))
        wrong_head_prelabel = compute.and_(
            table["is_prelabel"], compute.not_equal(table["head"], "o2o")
        )
        if compute.any(compute.or_(unmappable_prelabel, wrong_head_prelabel)).as_py():
            raise ValueError("is_prelabel rows must be o2o and mappable (bdd_cls not null)")
    if table_name == "cvat_times" and table.num_rows:
        has_reason = compute.is_valid(table["exclude_reason"])
        if not compute.all(compute.equal(has_reason, table["excluded"])).as_py():
            raise ValueError("excluded rows need an exclude_reason, kept rows must have none")
        if compute.any(compute.less(table["active_seconds"], 0)).as_py():
            raise ValueError("negative active_seconds")


def pandas_to_table(frame, schema: pa.Schema) -> pa.Table:
    """DataFrame -> Arrow table with exactly `schema`'s columns and types."""
    return pa.Table.from_pandas(frame[schema.names], schema=schema, preserve_index=False)


def write_parquet(
    table: pa.Table,
    path: Path,
    schema: pa.Schema,
    extra_metadata: Mapping[str, str] | None = None,
) -> None:
    table = table.cast(schema)
    validate_table(table, schema)
    metadata = dict(schema.metadata or {})
    metadata[b"schema_version"] = SCHEMA_VERSION.encode()
    for key, value in (extra_metadata or {}).items():
        metadata[key.encode()] = str(value).encode()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    parquet.write_table(table.replace_schema_metadata(metadata), path)


def read_parquet(path: Path, schema: pa.Schema) -> pa.Table:
    table = parquet.read_table(path)
    version = (table.schema.metadata or {}).get(b"schema_version", b"?").decode()
    if version != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version {version} != {SCHEMA_VERSION}")
    validate_table(table, schema)
    return table
