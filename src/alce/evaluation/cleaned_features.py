"""Repair only prediction-derived columns affected by invalid cached detector geometry."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path
from alce.features.handcrafted import (
    BOX_GEOMETRY_NAMES,
    YOLO_CONFIDENCE_NAMES,
    column_names,
    compute_box_features,
)


def repair_detector_features(features, manifest, split):
    detector = pd.read_parquet(resolve_path("data") / "predictions" / split)
    frames = detector.join(manifest[["width", "height"]], on="image_id", validate="many_to_one")
    coords = frames[["x1", "y1", "x2", "y2"]].to_numpy()
    invalid = (
        ~np.isfinite(coords).all(axis=1)
        | frames.x1.ge(frames.x2)
        | frames.y1.ge(frames.y2)
        | frames.x1.lt(0)
        | frames.y1.lt(0)
        | frames.x2.gt(frames.width + 0.001)
        | frames.y2.gt(frames.height + 0.001)
    )
    if frames.loc[invalid, "is_prelabel"].any() or frames.width.isna().any():
        raise ValueError("cannot repair features only: rerun matching for invalid prelabels")
    affected = frames.loc[invalid, "image_id"].unique().tolist()
    columns = column_names("yolo_confidence", YOLO_CONFIDENCE_NAMES) + column_names(
        "box_geometry", BOX_GEOMETRY_NAMES
    )
    threshold = float(load_configuration("detector")["predict"]["prelabel_confidence_threshold"])
    for image_id in affected:
        width, height = manifest.loc[image_id, ["width", "height"]]
        corrected = frames[frames.image_id.eq(image_id) & ~invalid]
        vector = np.concatenate(compute_box_features(corrected, width, height, threshold))
        features.loc[features.image_id.eq(image_id), columns] = vector.astype(np.float32)
    return affected
