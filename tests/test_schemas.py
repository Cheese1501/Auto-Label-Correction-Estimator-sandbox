import pyarrow as pa
import pytest

from alce.data.schemas import (
    SCHEMA_VERSION,
    YOLO_PREDICTIONS_SCHEMA,
    read_parquet,
    validate_table,
    write_parquet,
)


def make_prediction_table(**column_overrides):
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
    } | column_overrides
    return pa.Table.from_pylist([row], schema=YOLO_PREDICTIONS_SCHEMA)


def test_roundtrip_keeps_schema_version(tmp_path):
    path = tmp_path / "predictions.parquet"
    write_parquet(
        make_prediction_table(),
        path,
        YOLO_PREDICTIONS_SCHEMA,
        extra_metadata={"model_sha256": "abc"},
    )
    table = read_parquet(path, YOLO_PREDICTIONS_SCHEMA)
    assert table.num_rows == 1
    metadata = table.schema.metadata
    assert metadata[b"schema_version"] == SCHEMA_VERSION.encode()
    assert metadata[b"model_sha256"] == b"abc"


def test_null_bdd_class_allowed():
    validate_table(make_prediction_table(bdd_cls=None, is_prelabel=False), YOLO_PREDICTIONS_SCHEMA)


def test_missing_column_rejected():
    with pytest.raises(ValueError, match="columns"):
        validate_table(make_prediction_table().drop_columns(["conf"]), YOLO_PREDICTIONS_SCHEMA)


def test_wrong_type_rejected():
    table = make_prediction_table().set_column(1, "box_id", pa.array(["0"]))
    with pytest.raises(ValueError, match="box_id"):
        validate_table(table, YOLO_PREDICTIONS_SCHEMA)


def test_unknown_head_rejected():
    with pytest.raises(ValueError, match="head"):
        validate_table(make_prediction_table(head="both"), YOLO_PREDICTIONS_SCHEMA)


@pytest.mark.parametrize("column_name", ["cx", "cy", "w", "h", "conf"])
def test_out_of_range_rejected(column_name):
    with pytest.raises(ValueError, match=column_name):
        validate_table(make_prediction_table(**{column_name: 1.5}), YOLO_PREDICTIONS_SCHEMA)


def test_duplicate_key_rejected():
    table = pa.concat_tables([make_prediction_table(), make_prediction_table()])
    with pytest.raises(ValueError, match="duplicate"):
        validate_table(table, YOLO_PREDICTIONS_SCHEMA)


def test_prelabel_must_be_mappable():
    with pytest.raises(ValueError, match="is_prelabel"):
        validate_table(
            make_prediction_table(bdd_cls=None, is_prelabel=True), YOLO_PREDICTIONS_SCHEMA
        )
