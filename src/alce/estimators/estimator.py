"""Image-level estimators (PROJECT_PLAN §6.4, §7.1 steps 6-7).

kind = "operation" (B5-B7, proposed): separate LightGBM models for
    quality Q        cross-entropy objective, Q in [0, 1]
    bad              binary classifier -> p_bad (calibrated on out-of-fold rows: isotonic or
                     logistic, estimator.yaml `probability_calibration`)
    critical_miss    binary classifier -> p_critical_miss: a pedestrian / rider that matters is
                     missed (safety rule of the policy; calibrated the same way)
    add / delete / resize / relabel   Poisson objective, real-valued expectations
    delta quantiles  quantile objective on proxy_delta (CQR-calibrated later)
  Costs are computed from the counts for any cost profile (no retraining).
  Retake heads (both kinds, when the targets hold `effort` / `effort_level`):
    effort           cross-entropy objective, E in [0, 1] (simulator/effort.py)
    effort quantiles quantile objective on effort (group-conditional CQR-calibrated later)
    effort_level     multiclass Low / Medium / High, class-balanced weights by default;
                     `effort_level` = most likely class, `effort_level_from_effort` = the
                     predicted E cut at the configured Low / Medium maxima (both reported)
kind = "direct" (B4): same quality / bad / quantile models, but C_c and C_m are regressed
  directly (L2 = conditional mean) for the training cost profile only.

Fits use training rows only (preprocessing included); early stopping uses a separate set.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from alce.data.schema import EFFORT_LEVELS, OPERATION_NAMES
from alce.estimators.base import (
    FeaturePreprocessor,
    LightGBMSettings,
    balanced_class_weights,
    split_early_stopping_groups,
    train_booster,
)
from alce.estimators.counts import enforce_count_consistency, expected_operations
from alce.estimators.probability_calibration import (
    IsotonicCalibration,
    LogisticCalibration,
    fit_probability_calibration,
)
from alce.estimators.uncertainty import (
    ConformalInterval,
    GroupConformalInterval,
    effort_interval_configuration,
    groups_from_features,
)
from alce.simulator.cost import (
    CostProfile,
    correction_cost,
    ground_truth_count_from_operations,
    manual_cost,
)

PREDICTION_COUNT_COLUMN = "box_geometry__prelabel_count"
KINDS = ("operation", "direct")
COUNT_TARGETS = {name: f"n_{name}" for name in OPERATION_NAMES}
EFFORT_COLUMNS = ("effort", "effort_level")
EFFORT_PROBABILITY_COLUMNS = tuple(f"p_effort_{level.lower()}" for level in EFFORT_LEVELS)


def has_effort_targets(targets: pd.DataFrame) -> bool:
    return all(column in targets for column in EFFORT_COLUMNS)


def effort_level_codes(levels) -> np.ndarray:
    """Low / Medium / High -> 0 / 1 / 2."""
    levels = pd.Series(np.asarray(levels, dtype=object))
    codes = levels.map({level: index for index, level in enumerate(EFFORT_LEVELS)})
    if codes.isna().any():
        raise ValueError(f"effort_level must be one of {EFFORT_LEVELS}")
    return codes.to_numpy(int)


def effort_level_from_effort(effort, low_maximum: float, medium_maximum: float) -> np.ndarray:
    """Level of a predicted E with the target thresholds (no critical-miss lift)."""
    effort = np.asarray(effort, dtype=np.float64)
    rank = np.where(effort <= low_maximum, 0, np.where(effort <= medium_maximum, 1, 2))
    return np.asarray(EFFORT_LEVELS, dtype=object)[rank]


@dataclass
class ImageEstimator:
    kind: str
    feature_groups: tuple[str, ...]
    settings: LightGBMSettings
    training_profile: CostProfile
    preprocessor: FeaturePreprocessor | None = None
    models: dict = field(default_factory=dict)
    bad_calibration: IsotonicCalibration | LogisticCalibration | None = None
    critical_miss_calibration: IsotonicCalibration | LogisticCalibration | None = None
    delta_interval: ConformalInterval | None = None
    effort_interval: GroupConformalInterval | None = None
    feature_version: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")

    # --- fitting --------------------------------------------------------------------------------

    def _targets(self, targets: pd.DataFrame) -> dict[str, tuple[str, np.ndarray, dict]]:
        low, high = self.settings.delta_quantiles
        delta = targets["proxy_delta"].to_numpy(np.float64)
        specification = {
            "quality": ("cross_entropy", targets["quality"].to_numpy(np.float64), {}),
            "bad": ("binary", targets["bad"].to_numpy(np.float64), {}),
            "critical_miss": ("binary", targets["critical_miss"].to_numpy(np.float64), {}),
            "delta_low": ("quantile", delta, {"alpha": low}),
            "delta_high": ("quantile", delta, {"alpha": high}),
        }
        if self.kind == "operation":
            for name, column in COUNT_TARGETS.items():
                specification[name] = ("poisson", targets[column].to_numpy(np.float64), {})
        else:
            for column in ("proxy_corr", "proxy_manual"):
                specification[column] = ("regression", targets[column].to_numpy(np.float64), {})
        if has_effort_targets(targets):
            effort = targets["effort"].to_numpy(np.float64)
            effort_low, effort_high = getattr(self.settings, "effort_quantiles", (0.05, 0.95))
            specification["effort"] = ("cross_entropy", effort, {})
            specification["effort_low"] = ("quantile", effort, {"alpha": effort_low})
            specification["effort_high"] = ("quantile", effort, {"alpha": effort_high})
            specification["effort_level"] = (
                "multiclass",
                effort_level_codes(targets["effort_level"]).astype(np.float64),
                {"num_class": len(EFFORT_LEVELS)},
            )
        return specification

    def _weights(self, name: str, training_values, values):
        if name != "effort_level" or self.settings.effort_level_class_weight == "none":
            return None
        return balanced_class_weights(training_values, values, len(EFFORT_LEVELS))

    def fit(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        group_ids,
        early_stopping_features: pd.DataFrame | None = None,
        early_stopping_targets: pd.DataFrame | None = None,
    ) -> ImageEstimator:
        """features / targets aligned row by row. Without an explicit early-stopping set, a
        group-wise slice of the training rows is held out for it."""
        if (targets["proxy_delta"].isna()).any():
            raise ValueError("targets contain missing values")
        if has_effort_targets(targets) and targets["effort"].isna().any():
            raise ValueError("effort targets contain missing values")
        if early_stopping_features is None:
            held = split_early_stopping_groups(
                group_ids, self.settings.early_stopping_fraction, self.settings.seed
            )
            early_stopping_features, early_stopping_targets = features[held], targets[held]
            features, targets = features[~held], targets[~held]
        self.preprocessor = FeaturePreprocessor(
            self.feature_groups, self.settings.dinov3_pca_components, self.settings.seed
        ).fit(features)
        training_matrix = self.preprocessor.transform(features)
        early_matrix = self.preprocessor.transform(early_stopping_features)
        early_specification = self._targets(early_stopping_targets)
        self.models = {}
        for name, (objective, values, extra) in self._targets(targets).items():
            early_values = early_specification[name][1]
            self.models[name] = train_booster(
                self.settings,
                objective,
                training_matrix,
                values,
                early_matrix,
                early_values,
                self.preprocessor.feature_names,
                training_weight=self._weights(name, values, values),
                early_stopping_weight=self._weights(name, values, early_values),
                **extra,
            )
        return self

    def _probability_calibration_method(self) -> str:
        return getattr(self.settings, "probability_calibration", "isotonic")

    def calibrate_bad_probability(self, raw_p_bad, observed_bad) -> None:
        self.bad_calibration = fit_probability_calibration(
            self._probability_calibration_method(), raw_p_bad, observed_bad
        )

    def calibrate_critical_miss_probability(self, raw_probability, observed_miss) -> None:
        self.critical_miss_calibration = fit_probability_calibration(
            self._probability_calibration_method(), raw_probability, observed_miss
        )

    # --- prediction -----------------------------------------------------------------------------

    def predict_raw(self, features: pd.DataFrame) -> pd.DataFrame:
        if self.preprocessor is None:
            raise RuntimeError("estimator is not fitted")
        if (
            self.feature_version
            and "feature_version" in features
            and not features["feature_version"].eq(self.feature_version).fillna(False).all()
        ):
            raise ValueError(f"expected feature cache version {self.feature_version}")
        matrix = self.preprocessor.transform(features)
        output = pd.DataFrame({"image_id": features["image_id"].to_numpy()})
        output["n_pred"] = features[PREDICTION_COUNT_COLUMN].to_numpy(np.float64)
        for name, model in self.models.items():
            values = model.predict(matrix, num_iteration=model.best_iteration)
            if name == "effort_level":  # one probability column per level
                for index, column in enumerate(EFFORT_PROBABILITY_COLUMNS):
                    output[f"raw_{column}"] = values[:, index]
            else:
                output[f"raw_{name}"] = values
        output["ood_score"] = self.preprocessor.ood_score(features)
        return output

    def predict(self, features: pd.DataFrame, profile: CostProfile | None = None) -> pd.DataFrame:
        """Q, p_bad, effort and its interval, consistent expected counts, costs and delta."""
        profile = profile or self.training_profile
        raw = self.predict_raw(features)
        output = raw[["image_id", "n_pred", "ood_score"]].copy()
        output["quality"] = np.clip(raw["raw_quality"], 0.0, 1.0)
        raw_bad = raw["raw_bad"].to_numpy()
        output["p_bad_raw"] = raw_bad
        output["p_bad"] = self.bad_calibration(raw_bad) if self.bad_calibration else raw_bad
        if "raw_critical_miss" in raw:
            raw_miss = raw["raw_critical_miss"].to_numpy()
            calibration = getattr(self, "critical_miss_calibration", None)
            output["p_critical_miss_raw"] = raw_miss
            output["p_critical_miss"] = calibration(raw_miss) if calibration else raw_miss
        else:  # estimator saved before the safety head existed
            output["p_critical_miss_raw"] = output["p_critical_miss"] = np.nan
        self._predict_effort(raw, output)
        self._predict_effort_interval(features, raw, output)
        n_pred = output["n_pred"].to_numpy()
        if self.kind == "operation":
            counts = enforce_count_consistency(
                {name: raw[f"raw_{name}"].to_numpy() for name in OPERATION_NAMES}, n_pred
            )
            for name in OPERATION_NAMES:
                output[f"expected_{name}"] = counts[name]
            output["expected_operations"] = expected_operations(counts)
            output["estimated_gt_count"] = ground_truth_count_from_operations(
                n_pred, counts["add"], counts["delete"]
            )
            output["cost_correction"] = correction_cost(
                profile, n_pred, counts["add"], counts["delete"], counts["resize"],
                counts["relabel"],
            )  # fmt: skip
            output["cost_manual"] = manual_cost(profile, output["estimated_gt_count"])
        else:
            if profile != self.training_profile:
                raise ValueError("a direct estimator only predicts its training cost profile")
            for name in OPERATION_NAMES:
                output[f"expected_{name}"] = np.nan
            output["expected_operations"] = np.nan
            output["estimated_gt_count"] = np.nan
            output["cost_correction"] = np.clip(raw["raw_proxy_corr"], profile.scan, None)
            output["cost_manual"] = np.clip(raw["raw_proxy_manual"], profile.scan, None)
        output["delta"] = output["cost_manual"] - output["cost_correction"]
        # raw quantiles feed the gate (locked on validation); the CQR interval is reported
        low = np.minimum(raw["raw_delta_low"], raw["raw_delta_high"]).to_numpy()
        high = np.maximum(raw["raw_delta_low"], raw["raw_delta_high"]).to_numpy()
        if profile != self.training_profile:
            low = high = np.full(len(output), np.nan)  # quantiles belong to one profile
        output["delta_low_raw"] = low
        output["delta_high_raw"] = high
        if self.delta_interval is not None:
            low, high = self.delta_interval(low, high)
        output["delta_low"] = low
        output["delta_high"] = high
        return output

    def _predict_effort(self, raw: pd.DataFrame, output: pd.DataFrame) -> None:
        if "raw_effort" not in raw:  # trained on targets without effort (before the retake)
            output["effort"] = np.nan
            for column in EFFORT_PROBABILITY_COLUMNS:
                output[column] = np.nan
            output["effort_level"] = output["effort_level_from_effort"] = None
            return
        from alce.simulator.effort import EffortParameters

        output["effort"] = np.clip(raw["raw_effort"].to_numpy(), 0.0, 1.0)
        probabilities = raw[[f"raw_{column}" for column in EFFORT_PROBABILITY_COLUMNS]]
        for column in EFFORT_PROBABILITY_COLUMNS:
            output[column] = raw[f"raw_{column}"].to_numpy()
        output["effort_level"] = np.asarray(EFFORT_LEVELS, dtype=object)[
            probabilities.to_numpy().argmax(axis=1)
        ]
        parameters = EffortParameters.from_configuration()
        output["effort_level_from_effort"] = effort_level_from_effort(
            output["effort"], parameters.low_maximum, parameters.medium_maximum
        )

    def _predict_effort_interval(
        self, features: pd.DataFrame, raw: pd.DataFrame, output: pd.DataFrame
    ) -> None:
        if "raw_effort_low" not in raw or "raw_effort_high" not in raw:
            output["effort_low_raw"] = np.nan
            output["effort_high_raw"] = np.nan
            output["effort_low"] = np.nan
            output["effort_high"] = np.nan
            output["uncertainty_group"] = None
            return
        raw_low = raw["raw_effort_low"].to_numpy(np.float64)
        raw_high = raw["raw_effort_high"].to_numpy(np.float64)
        low = np.clip(np.minimum(raw_low, raw_high), 0.0, 1.0)
        high = np.clip(np.maximum(raw_low, raw_high), 0.0, 1.0)
        output["effort_low_raw"] = low
        output["effort_high_raw"] = high
        interval = getattr(self, "effort_interval", None)
        if interval is not None:
            groups = interval.groups(features)
            calibrated_low, calibrated_high = interval(low, high, groups, clip=(0.0, 1.0))
        else:
            thresholds = effort_interval_configuration()
            groups = groups_from_features(
                features,
                thresholds["dark_brightness_maximum"],
                thresholds["sparse_prelabel_maximum"],
            )
            calibrated_low, calibrated_high = low, high
        output["effort_low"] = calibrated_low
        output["effort_high"] = calibrated_high
        output["uncertainty_group"] = groups

    # --- persistence ----------------------------------------------------------------------------

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(self, file)

    @staticmethod
    def load(path: Path) -> ImageEstimator:
        with Path(path).open("rb") as file:
            estimator = pickle.load(file)
        if not isinstance(estimator, ImageEstimator):
            raise TypeError(f"{path} does not hold an ImageEstimator")
        return estimator


def out_of_fold_predictions(
    kind: str,
    feature_groups: tuple[str, ...],
    settings: LightGBMSettings,
    profile: CostProfile,
    features: pd.DataFrame,
    targets: pd.DataFrame,
    group_ids,
) -> pd.DataFrame:
    """Group k-fold: each row predicted by a model that never saw its group. Preprocessing and
    early stopping happen inside each fold."""
    from sklearn.model_selection import GroupKFold

    group_ids = np.asarray(group_ids)
    parts = []
    folds = GroupKFold(n_splits=settings.fold_count)
    for fold_index, (training_rows, held_rows) in enumerate(
        folds.split(features, groups=group_ids)
    ):
        estimator = ImageEstimator(kind, feature_groups, settings, profile).fit(
            features.iloc[training_rows].reset_index(drop=True),
            targets.iloc[training_rows].reset_index(drop=True),
            group_ids[training_rows],
        )
        prediction = estimator.predict(features.iloc[held_rows].reset_index(drop=True))
        prediction["fold"] = fold_index
        parts.append(prediction)
    return pd.concat(parts, ignore_index=True).sort_values("image_id").reset_index(drop=True)
