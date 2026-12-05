import pyarrow as pa
import pytest

from alce.data.schemas import SCHEMA_VERSION, YOLO_PREDS, read_parquet, validate, write_parquet


def yolo_row(**over):
    row = {
        "image_id": "a",
        "box_id": 0,
        "head": "o2o",
        "cx": 0.5,
        "cy": 0.5,
        "w": 0.1,
        "h": 0.2,
        "conf": 0.9,
        "coco_cls": 2,
        "bdd_cls": "car",
        "top2_margin": 0.8,
        "cls_entropy": 0.3,
        "is_prelabel": True,
    } | over
    return pa.Table.from_pylist([row], schema=YOLO_PREDS)


def test_roundtrip_keeps_schema_version(tmp_path):
    p = tmp_path / "y.parquet"
    write_parquet(yolo_row(), p, YOLO_PREDS, extra_metadata={"model_sha256": "abc"})
    table = read_parquet(p, YOLO_PREDS)
    assert table.num_rows == 1
    meta = table.schema.metadata
    assert meta[b"schema_version"] == SCHEMA_VERSION.encode()
    assert meta[b"model_sha256"] == b"abc"


def test_null_bdd_cls_allowed():
    validate(yolo_row(bdd_cls=None, is_prelabel=False), YOLO_PREDS)


def test_missing_column_rejected():
    with pytest.raises(ValueError, match="columns"):
        validate(yolo_row().drop_columns(["conf"]), YOLO_PREDS)


def test_wrong_type_rejected():
    t = yolo_row().set_column(1, "box_id", pa.array(["0"]))
    with pytest.raises(ValueError, match="box_id"):
        validate(t, YOLO_PREDS)


def test_bad_head_rejected():
    with pytest.raises(ValueError, match="head"):
        validate(yolo_row(head="both"), YOLO_PREDS)


@pytest.mark.parametrize("col", ["cx", "cy", "w", "h", "conf"])
def test_out_of_range_rejected(col):
    with pytest.raises(ValueError, match=col):
        validate(yolo_row(**{col: 1.5}), YOLO_PREDS)


def test_duplicate_key_rejected():
    t = pa.concat_tables([yolo_row(), yolo_row()])
    with pytest.raises(ValueError, match="duplicate"):
        validate(t, YOLO_PREDS)


def test_prelabel_must_be_mappable():
    with pytest.raises(ValueError, match="is_prelabel"):
        validate(yolo_row(bdd_cls=None, is_prelabel=True), YOLO_PREDS)
