"""Offline repeated stratified K-fold stacking evaluation for the openjev decision scorer.

Tests whether openjev decision entailment probabilities add signal on top of the frozen base
model predictions within a single split (such as estimator_val).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from alce.data.schema import EFFORT_LEVELS
from alce.evaluation.metrics import (
    classification_metrics,
    effort_level_metrics,
    regression_metrics,
)
from alce.judges.decision_dataset import DECISION_PROBABILITY_PREFIX

PROBABILITY_CLIP_EPSILON = 1e-4
BASE_PREDICTION_COLUMNS = ("p_bad", "p_critical_miss", "effort")
TARGET_COLUMNS = ("bad", "critical_miss", "effort", "effort_level")
FEATURE_SET_NAMES = ("base", "openjev", "base_plus_openjev")
METRIC_NAMES = (
    "auroc_bad",
    "auroc_critical_miss",
    "effort_mae",
    "effort_spearman",
    "effort_quadratic_kappa",
)
LOWER_IS_BETTER_METRICS = frozenset({"effort_mae"})
CUT_POINT_GRID = np.round(np.arange(0.05, 0.95 + 1e-9, 0.01), 2)

_LEVEL_TO_CODE = {level: code for code, level in enumerate(EFFORT_LEVELS)}
_CODE_TO_LEVEL = np.asarray(EFFORT_LEVELS, dtype=object)
_LOW_GRID_INDICES, _HIGH_GRID_INDICES = np.triu_indices(len(CUT_POINT_GRID), k=1)


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(
        np.asarray(probabilities, dtype=np.float64),
        PROBABILITY_CLIP_EPSILON,
        1.0 - PROBABILITY_CLIP_EPSILON,
    )
    return np.log(clipped / (1.0 - clipped))


def apply_effort_cut_points(
    predicted_effort: np.ndarray | Sequence[float],
    low_cut: float,
    high_cut: float,
) -> np.ndarray:
    """Map continuous predicted effort to Low / Medium / High.

    Uses the target cut convention: Low <= low_cut < Medium <= high_cut < High.
    """
    if not low_cut < high_cut:
        raise ValueError(f"low_cut must be strictly less than high_cut: got {low_cut}, {high_cut}")
    effort_values = np.asarray(predicted_effort, dtype=np.float64)
    codes = (effort_values > low_cut).astype(np.int64) + (effort_values > high_cut).astype(np.int64)
    return _CODE_TO_LEVEL[codes]


def fit_effort_cut_points(
    predicted_effort: np.ndarray | Sequence[float],
    observed_levels: np.ndarray | Sequence[str],
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """Grid-search (low_cut, high_cut) with low_cut < high_cut maximizing quadratic kappa."""
    effort_values = np.asarray(predicted_effort, dtype=np.float64)
    level_strings = np.asarray(observed_levels, dtype=object).astype(str)
    if effort_values.ndim != 1 or level_strings.ndim != 1:
        raise ValueError("predicted_effort and observed_levels must be 1-dimensional")
    if len(effort_values) != len(level_strings):
        raise ValueError(
            "predicted_effort and observed_levels must have the same length: "
            f"got {len(effort_values)} and {len(level_strings)}"
        )
    sample_count = len(effort_values)
    if sample_count == 0:
        raise ValueError("predicted_effort and observed_levels must not be empty")

    unknown_levels = set(level_strings) - set(_LEVEL_TO_CODE)
    if unknown_levels:
        raise ValueError(f"unknown effort levels {sorted(unknown_levels)}")
    observed_codes = np.array(
        [_LEVEL_TO_CODE[level] for level in level_strings],
        dtype=np.float64,
    )

    if grid is None:
        candidate_grid = CUT_POINT_GRID
        low_grid_indices = _LOW_GRID_INDICES
        high_grid_indices = _HIGH_GRID_INDICES
    else:
        candidate_grid = np.asarray(grid, dtype=np.float64)
        if candidate_grid.ndim != 1 or len(candidate_grid) < 2:
            raise ValueError("grid must be a 1-dimensional array with at least two values")
        if np.any(np.diff(candidate_grid) <= 0.0):
            raise ValueError("grid must be strictly increasing")
        low_grid_indices, high_grid_indices = np.triu_indices(len(candidate_grid), k=1)

    sort_order = np.argsort(effort_values, kind="mergesort")
    sorted_effort = effort_values[sort_order]
    sorted_observed = observed_codes[sort_order]

    prefix_observed = np.empty(sample_count + 1, dtype=np.float64)
    prefix_observed[0] = 0.0
    np.cumsum(sorted_observed, out=prefix_observed[1:])
    total_observed = float(prefix_observed[sample_count])
    total_observed_squared = float(np.dot(sorted_observed, sorted_observed))

    split_positions = np.searchsorted(sorted_effort, candidate_grid, side="right")
    low_splits = split_positions[low_grid_indices]
    high_splits = split_positions[high_grid_indices]

    predicted_sum = 2.0 * sample_count - low_splits - high_splits
    predicted_squared_sum = 4.0 * sample_count - low_splits - 3.0 * high_splits
    cross_product_sum = (
        2.0 * total_observed - prefix_observed[low_splits] - prefix_observed[high_splits]
    )

    numerator = total_observed_squared + predicted_squared_sum - 2.0 * cross_product_sum
    denominator = (
        total_observed_squared
        + predicted_squared_sum
        - (2.0 / sample_count) * total_observed * predicted_sum
    )

    kappa = np.zeros_like(numerator, dtype=np.float64)
    positive_denominator = denominator > 0.0
    kappa[positive_denominator] = (
        1.0 - numerator[positive_denominator] / denominator[positive_denominator]
    )

    best_kappa = float(np.max(kappa))
    tied_best = kappa >= best_kappa - 1e-12
    low_cut = float(np.mean(candidate_grid[low_grid_indices[tied_best]]))
    high_cut = float(np.mean(candidate_grid[high_grid_indices[tied_best]]))
    return low_cut, high_cut


def _fit_predict_binary_fold(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    validation_features: np.ndarray,
) -> np.ndarray:
    if len(np.unique(train_targets)) < 2:
        return np.full(len(validation_features), float(train_targets[0]), dtype=np.float64)
    classifier = LogisticRegression(max_iter=1000)
    classifier.fit(train_features, train_targets)
    return classifier.predict_proba(validation_features)[:, 1]


def _evaluate_feature_set_repeat(
    feature_matrix: np.ndarray,
    target_bad: np.ndarray,
    target_critical_miss: np.ndarray,
    target_effort: np.ndarray,
    target_effort_level: np.ndarray,
    fold_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float | None]:
    image_count = len(target_bad)
    out_of_fold_bad = np.empty(image_count, dtype=np.float64)
    out_of_fold_critical_miss = np.empty(image_count, dtype=np.float64)
    out_of_fold_effort = np.empty(image_count, dtype=np.float64)
    out_of_fold_effort_level = np.empty(image_count, dtype=object)

    for train_indices, validation_indices in fold_splits:
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(feature_matrix[train_indices])
        validation_scaled = scaler.transform(feature_matrix[validation_indices])

        out_of_fold_bad[validation_indices] = _fit_predict_binary_fold(
            train_scaled,
            target_bad[train_indices],
            validation_scaled,
        )
        out_of_fold_critical_miss[validation_indices] = _fit_predict_binary_fold(
            train_scaled,
            target_critical_miss[train_indices],
            validation_scaled,
        )

        effort_regressor = Ridge(alpha=1.0)
        effort_regressor.fit(train_scaled, target_effort[train_indices])
        train_predicted_effort = np.clip(effort_regressor.predict(train_scaled), 0.0, 1.0)
        validation_predicted_effort = np.clip(
            effort_regressor.predict(validation_scaled),
            0.0,
            1.0,
        )
        out_of_fold_effort[validation_indices] = validation_predicted_effort

        low_cut, high_cut = fit_effort_cut_points(
            train_predicted_effort,
            target_effort_level[train_indices],
        )
        out_of_fold_effort_level[validation_indices] = apply_effort_cut_points(
            validation_predicted_effort,
            low_cut,
            high_cut,
        )

    effort_regression = regression_metrics(target_effort, out_of_fold_effort)
    effort_levels = effort_level_metrics(target_effort_level, out_of_fold_effort_level)
    return {
        "auroc_bad": classification_metrics(target_bad, out_of_fold_bad)["auroc"],
        "auroc_critical_miss": classification_metrics(
            target_critical_miss,
            out_of_fold_critical_miss,
        )["auroc"],
        "effort_mae": effort_regression["mae"],
        "effort_spearman": effort_regression["spearman"],
        "effort_quadratic_kappa": effort_levels["quadratic_kappa"],
    }


def _summarize_values(values: list[float | None]) -> dict[str, float | None]:
    finite_values = np.array(
        [value for value in values if value is not None and np.isfinite(value)],
        dtype=np.float64,
    )
    if len(finite_values) == 0:
        return {"mean": None, "low": None, "high": None}
    return {
        "mean": float(np.mean(finite_values)),
        "low": float(np.percentile(finite_values, 2.5)),
        "high": float(np.percentile(finite_values, 97.5)),
    }


def _summarize_gain(
    base_values: list[float | None],
    combined_values: list[float | None],
    lower_is_better: bool,
) -> dict[str, float | None]:
    differences: list[float] = []
    for base_value, combined_value in zip(base_values, combined_values, strict=True):
        if (
            base_value is None
            or combined_value is None
            or not np.isfinite(base_value)
            or not np.isfinite(combined_value)
        ):
            continue
        difference = base_value - combined_value if lower_is_better else combined_value - base_value
        differences.append(float(difference))
    if not differences:
        return {"mean": None, "low": None, "high": None, "share_positive": None}
    difference_array = np.asarray(differences, dtype=np.float64)
    return {
        "mean": float(np.mean(difference_array)),
        "low": float(np.percentile(difference_array, 2.5)),
        "high": float(np.percentile(difference_array, 97.5)),
        "share_positive": float(np.mean(difference_array > 0.0)),
    }


def _validate_inputs(
    openjev_predictions: pd.DataFrame,
    base_predictions: pd.DataFrame,
    targets: pd.DataFrame,
    folds: int,
    repeats: int,
) -> list[str]:
    if folds < 2:
        raise ValueError(f"folds must be at least 2, got {folds}")
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}")

    for frame_name, frame in (
        ("openjev_predictions", openjev_predictions),
        ("base_predictions", base_predictions),
        ("targets", targets),
    ):
        if "image_id" not in frame.columns:
            raise KeyError(f"{frame_name} is missing required column 'image_id'")
        if frame["image_id"].duplicated().any():
            raise ValueError(f"{frame_name} must have unique image_id values")

    for column in BASE_PREDICTION_COLUMNS:
        if column not in base_predictions.columns:
            raise KeyError(f"base_predictions is missing required column {column!r}")
    for column in TARGET_COLUMNS:
        if column not in targets.columns:
            raise KeyError(f"targets is missing required column {column!r}")

    openjev_columns = [
        column
        for column in openjev_predictions.columns
        if column.startswith(DECISION_PROBABILITY_PREFIX)
    ]
    if not openjev_columns:
        raise ValueError(
            "openjev_predictions must contain at least one column starting with "
            f"{DECISION_PROBABILITY_PREFIX!r}"
        )
    return openjev_columns


def decision_stacking(
    openjev_predictions: pd.DataFrame,
    base_predictions: pd.DataFrame,
    targets: pd.DataFrame,
    folds: int = 5,
    repeats: int = 20,
    seed: int = 13,
) -> dict:
    """Evaluate base, openjev, and combined stacking features via repeated stratified K-fold CV."""
    openjev_columns = _validate_inputs(
        openjev_predictions,
        base_predictions,
        targets,
        folds,
        repeats,
    )

    openjev_subset = openjev_predictions.loc[:, ["image_id", *openjev_columns]]
    base_subset = base_predictions.loc[:, ["image_id", *BASE_PREDICTION_COLUMNS]].rename(
        columns={"effort": "base_effort"}
    )
    target_subset = targets.loc[:, ["image_id", *TARGET_COLUMNS]].rename(
        columns={"effort": "target_effort"}
    )

    merged = openjev_subset.merge(base_subset, on="image_id", how="inner", sort=False).merge(
        target_subset, on="image_id", how="inner", sort=False
    )
    image_count = len(merged)
    if image_count < folds:
        raise ValueError(f"merged table has {image_count} rows, which is fewer than folds={folds}")

    base_features = np.column_stack(
        [
            _logit(merged["p_bad"].to_numpy(dtype=np.float64)),
            _logit(merged["p_critical_miss"].to_numpy(dtype=np.float64)),
            merged["base_effort"].to_numpy(dtype=np.float64),
        ]
    )
    openjev_features = _logit(merged.loc[:, openjev_columns].to_numpy(dtype=np.float64))
    feature_matrices = {
        "base": base_features,
        "openjev": openjev_features,
        "base_plus_openjev": np.hstack([base_features, openjev_features]),
    }

    target_bad = merged["bad"].to_numpy(dtype=np.int64)
    target_critical_miss = merged["critical_miss"].to_numpy(dtype=np.int64)
    target_effort = merged["target_effort"].to_numpy(dtype=np.float64)
    target_effort_level = merged["effort_level"].to_numpy(dtype=object).astype(str)

    repeat_scores: dict[str, dict[str, list[float | None]]] = {
        feature_set_name: {metric_name: [] for metric_name in METRIC_NAMES}
        for feature_set_name in FEATURE_SET_NAMES
    }

    dummy_rows = np.zeros(image_count, dtype=np.int8)
    for repeat_index in range(repeats):
        splitter = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=seed + repeat_index,
        )
        fold_splits = list(splitter.split(dummy_rows, target_bad))
        for feature_set_name in FEATURE_SET_NAMES:
            metrics = _evaluate_feature_set_repeat(
                feature_matrices[feature_set_name],
                target_bad,
                target_critical_miss,
                target_effort,
                target_effort_level,
                fold_splits,
            )
            for metric_name in METRIC_NAMES:
                repeat_scores[feature_set_name][metric_name].append(metrics[metric_name])

    feature_set_summary = {
        feature_set_name: {
            metric_name: _summarize_values(repeat_scores[feature_set_name][metric_name])
            for metric_name in METRIC_NAMES
        }
        for feature_set_name in FEATURE_SET_NAMES
    }
    gain_summary = {
        "base_plus_openjev": {
            metric_name: _summarize_gain(
                repeat_scores["base"][metric_name],
                repeat_scores["base_plus_openjev"][metric_name],
                lower_is_better=metric_name in LOWER_IS_BETTER_METRICS,
            )
            for metric_name in METRIC_NAMES
        }
    }

    return {
        "images": image_count,
        "folds": folds,
        "repeats": repeats,
        "feature_sets": feature_set_summary,
        "gain_over_base": gain_summary,
    }


DECISION_VARIANT_REPLACED_COLUMNS = (
    "p_bad_raw",
    "p_bad",
    "p_critical_miss_raw",
    "p_critical_miss",
    "effort",
    "p_effort_low",
    "p_effort_medium",
    "p_effort_high",
    "effort_level",
    "effort_level_from_effort",
)


def _decision_feature_matrix(frame: pd.DataFrame, feature_set: str) -> np.ndarray:
    openjev_columns = sorted(
        column for column in frame.columns if column.startswith(DECISION_PROBABILITY_PREFIX)
    )
    openjev_features = _logit(frame.loc[:, openjev_columns].to_numpy(dtype=np.float64))
    if feature_set == "openjev":
        return openjev_features
    base_features = np.column_stack(
        [
            _logit(frame["p_bad"].to_numpy(dtype=np.float64)),
            _logit(frame["p_critical_miss"].to_numpy(dtype=np.float64)),
            frame["effort"].to_numpy(dtype=np.float64),
        ]
    )
    if feature_set == "base":
        # Control: the same heads on the base outputs alone, without openjev.
        return base_features
    if feature_set == "base_plus_openjev":
        return np.hstack([base_features, openjev_features])
    raise ValueError(f"unknown feature set {feature_set!r}")


def _fit_decision_heads(features: np.ndarray, targets: pd.DataFrame):
    scaler = StandardScaler().fit(features)
    scaled = scaler.transform(features)
    bad = LogisticRegression(max_iter=1000).fit(scaled, targets["bad"].to_numpy(np.int64))
    critical = LogisticRegression(max_iter=1000).fit(
        scaled, targets["critical_miss"].to_numpy(np.int64)
    )
    effort = Ridge(alpha=1.0).fit(scaled, targets["effort"].to_numpy(np.float64))
    level_codes = np.array([_LEVEL_TO_CODE[level] for level in targets["effort_level"]])
    level = LogisticRegression(max_iter=1000).fit(scaled, level_codes)
    return scaler, bad, critical, effort, level


def _apply_decision_heads(heads, features: np.ndarray, low_maximum, medium_maximum) -> dict:
    scaler, bad, critical, effort, level = heads
    scaled = scaler.transform(features)
    level_probabilities = np.zeros((len(features), len(EFFORT_LEVELS)))
    level_probabilities[:, level.classes_] = level.predict_proba(scaled)
    predicted_effort = np.clip(effort.predict(scaled), 0.0, 1.0)
    p_bad = bad.predict_proba(scaled)[:, 1]
    p_critical_miss = critical.predict_proba(scaled)[:, 1]
    return {
        "p_bad_raw": p_bad,
        "p_bad": p_bad,
        "p_critical_miss_raw": p_critical_miss,
        "p_critical_miss": p_critical_miss,
        "effort": predicted_effort,
        "p_effort_low": level_probabilities[:, 0],
        "p_effort_medium": level_probabilities[:, 1],
        "p_effort_high": level_probabilities[:, 2],
        "effort_level": _CODE_TO_LEVEL[level_probabilities.argmax(axis=1)],
        "effort_level_from_effort": _CODE_TO_LEVEL[
            (predicted_effort > low_maximum).astype(int)
            + (predicted_effort > medium_maximum).astype(int)
        ],
    }


def decision_variant_predictions(
    base_by_split: dict[str, pd.DataFrame],
    openjev_by_split: dict[str, pd.DataFrame],
    targets: pd.DataFrame,
    fit_split: str = "estimator_val",
    feature_set: str = "openjev",
    low_maximum: float = 0.2,
    medium_maximum: float = 0.5,
    folds: int = 5,
    seed: int = 13,
) -> dict[str, pd.DataFrame]:
    """Base predictions with the decision columns (p_bad, p_critical_miss, effort, effort level)
    replaced by heads on the openjev scores ("D-LLM" through the same policy).

    The heads are fitted on `fit_split` labels: out-of-fold there (so tuning on it is not
    optimistic), and fitted on all of it for the other splits. Cost and Delta columns stay those
    of the base model (openjev does not predict operation counts). Images without openjev
    scores are dropped."""
    if fit_split not in base_by_split:
        raise ValueError(f"fit split {fit_split!r} missing from the base predictions")
    output: dict[str, pd.DataFrame] = {}
    for split, base in base_by_split.items():
        merged = base.merge(
            openjev_by_split[split].loc[
                :,
                ["image_id"]
                + [
                    column
                    for column in openjev_by_split[split].columns
                    if column.startswith(DECISION_PROBABILITY_PREFIX)
                ],
            ],
            on="image_id",
            how="inner",
        ).reset_index(drop=True)
        output[split] = merged
    target_columns = ["bad", "critical_miss", "effort", "effort_level"]
    fit_frame = output[fit_split].merge(
        targets.loc[:, ["image_id", *target_columns]].rename(
            columns={column: f"target_{column}" for column in target_columns}
        ),
        on="image_id",
        how="inner",
    )
    if len(fit_frame) != len(output[fit_split]):
        raise ValueError("every fit-split image needs targets")
    fit_targets = fit_frame.loc[:, [f"target_{column}" for column in target_columns]]
    fit_targets.columns = target_columns
    fit_features = _decision_feature_matrix(fit_frame, feature_set)
    replaced: dict[str, dict] = {}
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    out_of_fold_parts: list[tuple[np.ndarray, dict]] = []
    for train_indices, held_out_indices in splitter.split(fit_features, fit_targets["bad"]):
        heads = _fit_decision_heads(
            fit_features[train_indices], fit_targets.iloc[train_indices].reset_index(drop=True)
        )
        out_of_fold_parts.append(
            (
                held_out_indices,
                _apply_decision_heads(
                    heads, fit_features[held_out_indices], low_maximum, medium_maximum
                ),
            )
        )
    out_of_fold = {}
    for column in DECISION_VARIANT_REPLACED_COLUMNS:
        values = np.empty(len(fit_frame), dtype=object)
        for indices, part in out_of_fold_parts:
            values[indices] = part[column]
        out_of_fold[column] = values
    replaced[fit_split] = out_of_fold
    full_heads = _fit_decision_heads(fit_features, fit_targets)
    for split, frame in output.items():
        if split == fit_split:
            continue
        replaced[split] = _apply_decision_heads(
            full_heads,
            _decision_feature_matrix(frame, feature_set),
            low_maximum,
            medium_maximum,
        )
    result: dict[str, pd.DataFrame] = {}
    for split, frame in output.items():
        frame = frame.drop(
            columns=[c for c in frame.columns if c.startswith(DECISION_PROBABILITY_PREFIX)]
        )
        for column in DECISION_VARIANT_REPLACED_COLUMNS:
            values = replaced[split][column]
            frame[column] = (
                np.asarray(values, dtype=object)
                if column in ("effort_level", "effort_level_from_effort")
                else np.asarray(values, dtype=np.float64)
            )
        result[split] = frame
    return result
