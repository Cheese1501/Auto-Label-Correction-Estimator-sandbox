"""NLI pair dataset and probability reshaping for the openjev text decision scorer.

Pairs each image's deterministic state card (premise) with fixed decision statements (hypotheses)
labeled as entailment (1) or contradiction (0) from targets.parquet, matching openjev's 3-class
NLI label ordering (0 = contradiction, 1 = entailment, 2 = neutral).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from alce.data.schema import EFFORT_HIGH, EFFORT_LEVELS, EFFORT_LOW, EFFORT_MEDIUM
from alce.judges.state_card import (
    STATE_CARD_COLUMNS,
    STATE_CARD_VERSION,
    StateCardReference,
    state_card,
)

CONTRADICTION = 0
ENTAILMENT = 1
NEUTRAL = 2

DECISION_PROBABILITY_PREFIX = "openjev_decision__p_"
MAXIMUM_JOIN_LOSS_FRACTION = 0.01
REQUIRED_TARGET_COLUMNS = ("bad", "effort_level", "critical_miss")
PAIR_COLUMNS = ("image_id", "premise", "hypothesis_name", "hypothesis", "label")

DECISION_HYPOTHESES: dict[str, str] = {
    "acceptable": "The pre-label can be accepted without any correction.",
    "effort_low": "Correcting this pre-label needs low effort.",
    "effort_medium": "Correcting this pre-label needs medium effort.",
    "effort_high": "Correcting this pre-label needs high effort.",
    "missed_person": "The pre-label misses an important person.",
}


def _boolean_target(target_row: Mapping[str, Any], column: str) -> bool:
    if column not in target_row:
        raise KeyError(column)
    value = target_row[column]
    if value is None or pd.isna(value):
        raise ValueError(f"target column {column!r} must not be missing")
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer | float | np.floating) and value in (0, 1):
        return bool(int(value))
    raise ValueError(f"target column {column!r} must be boolean or 0/1, got {value!r}")


def _resolve_hypotheses(
    hypotheses: Sequence[str] | Mapping[str, str] | None,
) -> dict[str, str]:
    if hypotheses is None:
        return dict(DECISION_HYPOTHESES)
    if isinstance(hypotheses, str):
        raise ValueError("hypotheses must be a sequence of names or a mapping, not a string")
    if isinstance(hypotheses, Mapping):
        if not hypotheses:
            raise ValueError("hypotheses must not be empty")
        resolved: dict[str, str] = {}
        for name, text in hypotheses.items():
            if name not in DECISION_HYPOTHESES:
                raise ValueError(
                    f"unknown decision hypothesis {name!r}; "
                    f"expected one of {list(DECISION_HYPOTHESES)}"
                )
            text_value = str(text).strip()
            if not text_value:
                raise ValueError(f"hypothesis text for {name!r} must not be empty")
            resolved[str(name)] = text_value
        return resolved

    names = list(hypotheses)
    if not names:
        raise ValueError("hypotheses must not be empty")
    resolved = {}
    for name in names:
        if name not in DECISION_HYPOTHESES:
            raise ValueError(
                f"unknown decision hypothesis {name!r}; expected one of {list(DECISION_HYPOTHESES)}"
            )
        if name in resolved:
            raise ValueError(f"duplicate decision hypothesis {name!r}")
        resolved[name] = DECISION_HYPOTHESES[name]
    return resolved


def hypothesis_labels(target_row: Mapping[str, Any]) -> dict[str, int]:
    """Return NLI label ids (CONTRADICTION=0, ENTAILMENT=1) for all decision hypotheses."""
    is_bad = _boolean_target(target_row, "bad")
    has_critical_miss = _boolean_target(target_row, "critical_miss")

    if "effort_level" not in target_row:
        raise KeyError("effort_level")
    raw_effort_level = target_row["effort_level"]
    if raw_effort_level is None or pd.isna(raw_effort_level):
        raise ValueError("target column 'effort_level' must not be missing")
    effort_level = str(raw_effort_level)
    if effort_level not in EFFORT_LEVELS:
        raise ValueError(f"unknown effort_level {effort_level!r}; expected one of {EFFORT_LEVELS}")

    return {
        "acceptable": ENTAILMENT if not is_bad else CONTRADICTION,
        "effort_low": ENTAILMENT if effort_level == EFFORT_LOW else CONTRADICTION,
        "effort_medium": ENTAILMENT if effort_level == EFFORT_MEDIUM else CONTRADICTION,
        "effort_high": ENTAILMENT if effort_level == EFFORT_HIGH else CONTRADICTION,
        "missed_person": ENTAILMENT if has_critical_miss else CONTRADICTION,
    }


def decision_pairs(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    hypotheses: Sequence[str] | Mapping[str, str] | None = None,
    state_card_version: str = STATE_CARD_VERSION,
    state_card_reference: StateCardReference | None = None,
) -> pd.DataFrame:
    """Build (premise, hypothesis, label) NLI rows by inner-joining features and targets.

    State cards are built strictly from handcrafted feature columns in `features`
    (STATE_CARD_COLUMNS for v1, or `state_card_reference.columns` present in `features` for v2).
    Raises ValueError if the inner join on `image_id` drops more than 1% of feature rows.
    """
    selected_hypotheses = _resolve_hypotheses(hypotheses)

    if state_card_version == "v1":
        card_columns = list(STATE_CARD_COLUMNS)
    elif state_card_version == "v2":
        if state_card_reference is None:
            raise ValueError(
                "decision_pairs with state_card_version='v2' requires state_card_reference"
            )
        card_columns = [
            column for column in state_card_reference.columns if column in features.columns
        ]
    else:
        raise ValueError(
            f"unknown state card version {state_card_version!r}; expected 'v1' or 'v2'"
        )

    if "image_id" not in features.columns:
        raise KeyError("image_id")
    if state_card_version == "v1":
        for column in STATE_CARD_COLUMNS:
            if column not in features.columns:
                raise KeyError(column)
    if "image_id" not in targets.columns:
        raise KeyError("image_id")
    for column in REQUIRED_TARGET_COLUMNS:
        if column not in targets.columns:
            raise KeyError(column)

    if features["image_id"].duplicated().any():
        raise ValueError("features must have unique image_id values")
    if targets["image_id"].duplicated().any():
        raise ValueError("targets must have unique image_id values")

    feature_subset = features.loc[:, ["image_id", *card_columns]]
    target_subset = targets.loc[:, ["image_id", *REQUIRED_TARGET_COLUMNS]]
    joined = feature_subset.merge(target_subset, on="image_id", how="inner", sort=False)

    feature_row_count = len(feature_subset)
    lost_row_count = feature_row_count - len(joined)
    if feature_row_count > 0 and lost_row_count / feature_row_count > MAXIMUM_JOIN_LOSS_FRACTION:
        loss_fraction = lost_row_count / feature_row_count
        raise ValueError(
            f"inner join on image_id lost {lost_row_count} of {feature_row_count} feature rows "
            f"({loss_fraction:.2%}, limit {MAXIMUM_JOIN_LOSS_FRACTION:.0%})"
        )

    if joined.empty:
        return pd.DataFrame(
            {
                "image_id": pd.Series(dtype="object"),
                "premise": pd.Series(dtype="object"),
                "hypothesis_name": pd.Series(dtype="object"),
                "hypothesis": pd.Series(dtype="object"),
                "label": pd.Series(dtype="int64"),
            }
        )

    feature_records = joined.loc[:, card_columns].to_dict(orient="records")
    target_records = joined.loc[:, list(REQUIRED_TARGET_COLUMNS)].to_dict(orient="records")
    image_ids = joined["image_id"].tolist()

    pair_rows: list[tuple[Any, str, str, str, int]] = []
    for image_id, feature_row, target_row in zip(
        image_ids, feature_records, target_records, strict=True
    ):
        premise = state_card(
            feature_row,
            version=state_card_version,
            reference=state_card_reference,
        )
        labels = hypothesis_labels(target_row)
        for hypothesis_name, hypothesis_text in selected_hypotheses.items():
            pair_rows.append(
                (image_id, premise, hypothesis_name, hypothesis_text, labels[hypothesis_name])
            )

    frame = pd.DataFrame(pair_rows, columns=list(PAIR_COLUMNS))
    frame["label"] = frame["label"].astype(np.int64)
    return frame


def decision_probabilities_frame(
    image_ids: Sequence[str],
    hypothesis_names: Sequence[str],
    entailment_probabilities: Sequence[float] | np.ndarray,
) -> pd.DataFrame:
    """Reshape pair-level entailment probabilities into one row per image.

    Returns a DataFrame with `image_id` followed by `openjev_decision__p_<name>` columns,
    preserving first-seen image and hypothesis order.
    """
    raw_image_ids = list(image_ids)
    raw_hypothesis_names = list(hypothesis_names)
    probabilities = np.asarray(entailment_probabilities, dtype=np.float64)

    if probabilities.ndim != 1:
        raise ValueError(
            f"entailment_probabilities must be 1-dimensional, got shape {probabilities.shape}"
        )
    row_count = len(probabilities)
    if len(raw_image_ids) != row_count or len(raw_hypothesis_names) != row_count:
        raise ValueError(
            "image_ids, hypothesis_names, and entailment_probabilities must have the same "
            f"length: got {len(raw_image_ids)}, {len(raw_hypothesis_names)}, {row_count}"
        )
    if row_count == 0:
        return pd.DataFrame({"image_id": pd.Series(dtype="object")})

    if not np.isfinite(probabilities).all():
        raise ValueError("entailment_probabilities must be finite (no NaN or infinite values)")
    if (probabilities < 0.0).any() or (probabilities > 1.0).any():
        raise ValueError("entailment_probabilities must lie in [0, 1]")

    ordered_image_ids: list[str] = []
    seen_image_ids: set[str] = set()
    ordered_hypotheses: list[str] = []
    seen_hypotheses: set[str] = set()
    values_by_image: dict[str, dict[str, float]] = {}

    for raw_image_id, raw_hypothesis_name, probability in zip(
        raw_image_ids, raw_hypothesis_names, probabilities.tolist(), strict=True
    ):
        if raw_image_id is None or pd.isna(raw_image_id):
            raise ValueError("image_ids must not contain missing values")
        if raw_hypothesis_name is None or pd.isna(raw_hypothesis_name):
            raise ValueError("hypothesis_names must not contain missing values")
        image_id = str(raw_image_id)
        hypothesis_name = str(raw_hypothesis_name)
        if not hypothesis_name.strip():
            raise ValueError(f"hypothesis name must not be empty: {raw_hypothesis_name!r}")

        if image_id not in seen_image_ids:
            seen_image_ids.add(image_id)
            ordered_image_ids.append(image_id)
            values_by_image[image_id] = {}
        if hypothesis_name not in seen_hypotheses:
            seen_hypotheses.add(hypothesis_name)
            ordered_hypotheses.append(hypothesis_name)
        image_values = values_by_image[image_id]
        if hypothesis_name in image_values:
            raise ValueError(
                f"duplicate probability for image_id={image_id!r}, "
                f"hypothesis_name={hypothesis_name!r}"
            )
        image_values[hypothesis_name] = probability

    expected_pair_count = len(ordered_image_ids) * len(ordered_hypotheses)
    if row_count != expected_pair_count:
        raise ValueError(
            f"expected a complete image x hypothesis grid of {expected_pair_count} rows "
            f"({len(ordered_image_ids)} images x {len(ordered_hypotheses)} hypotheses), "
            f"got {row_count}"
        )

    columns: dict[str, list[Any]] = {"image_id": ordered_image_ids}
    for hypothesis_name in ordered_hypotheses:
        column_name = f"{DECISION_PROBABILITY_PREFIX}{hypothesis_name}"
        columns[column_name] = [
            values_by_image[image_id][hypothesis_name] for image_id in ordered_image_ids
        ]
    return pd.DataFrame(columns)
