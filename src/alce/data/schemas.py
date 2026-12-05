"""Data contracts (PROJECT_PLAN §7). Change only via reviewed commit + SCHEMA_VERSION bump (I8).

Tables are added here by the task that first writes them.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SCHEMA_VERSION = "1"

YOLO_PREDS = pa.schema(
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

TARGETS = pa.schema(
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

_KEYS = {"yolo_preds": ("image_id", "box_id"), "targets": ("image_id",)}
_ALLOWED = {"yolo_preds": {"head": {"o2o", "o2m"}}}
_UNIT_RANGE = {"yolo_preds": ("cx", "cy", "w", "h", "conf"), "targets": ("q_proxy",)}


def _name(schema: pa.Schema) -> str:
    return (schema.metadata or {}).get(b"table", b"").decode()


def validate(table: pa.Table, schema: pa.Schema) -> None:
    """Raise ValueError unless `table` matches `schema` and its value rules."""
    if table.schema.names != schema.names:
        raise ValueError(f"columns {table.schema.names} != expected {schema.names}")
    for field in schema:
        col = table.column(field.name)
        if col.type != field.type:
            raise ValueError(f"column '{field.name}' has type {col.type}, expected {field.type}")
        if not field.nullable and col.null_count:
            raise ValueError(f"column '{field.name}' has {col.null_count} nulls")

    name = _name(schema)
    for col, allowed in _ALLOWED.get(name, {}).items():
        bad = set(table.column(col).to_pylist()) - allowed
        if bad:
            raise ValueError(f"column '{col}' has values {sorted(bad)} outside {sorted(allowed)}")
    for col in _UNIT_RANGE.get(name, ()):
        if (
            table.num_rows
            and not pc.all(
                pc.and_(pc.greater_equal(table[col], 0), pc.less_equal(table[col], 1))
            ).as_py()
        ):
            raise ValueError(f"column '{col}' has values outside [0, 1]")
    keys = _KEYS.get(name)
    if keys and table.num_rows:
        n_unique = table.group_by(list(keys)).aggregate([]).num_rows
        if n_unique != table.num_rows:
            raise ValueError(f"duplicate keys {keys}")
    if name == "yolo_preds" and table.num_rows:
        bad = pc.and_(table["is_prelabel"], pc.is_null(table["bdd_cls"]))
        bad = pc.or_(bad, pc.and_(table["is_prelabel"], pc.not_equal(table["head"], "o2o")))
        if pc.any(bad).as_py():
            raise ValueError("is_prelabel rows must be o2o and mappable (bdd_cls not null)")


def write_parquet(
    table: pa.Table, path: Path, schema: pa.Schema, extra_metadata: Mapping[str, str] | None = None
) -> None:
    table = table.cast(schema)
    validate(table, schema)
    meta = dict(schema.metadata or {})
    meta[b"schema_version"] = SCHEMA_VERSION.encode()
    for k, v in (extra_metadata or {}).items():
        meta[k.encode()] = str(v).encode()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.replace_schema_metadata(meta), path)


def read_parquet(path: Path, schema: pa.Schema) -> pa.Table:
    table = pq.read_table(path)
    version = (table.schema.metadata or {}).get(b"schema_version", b"?").decode()
    if version != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version {version} != {SCHEMA_VERSION}")
    validate(table, schema)
    return table
