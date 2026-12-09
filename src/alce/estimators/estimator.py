"""Image-level estimators (PROJECT_PLAN §6.4, §7.1 steps 6-7).

kind = "operation" (B5-B7, proposed): separate LightGBM models for
    quality Q        cross-entropy objective, Q in [0, 1]
    bad              binary classifier -> p_bad (isotonic-calibrated on out-of-fold rows)
    critical_miss    binary classifier -> p_critical_miss: a pedestrian / rider that matters is
                     missed (safety rule of the policy; isotonic-calibrated the same way)
    add / delete / resize / relabel   Poisson objective, real-valued expectations
    delta quantiles  quantile objective on proxy_delta (CQR-calibrated later)
  Costs are computed from the counts for any cost profile (no retraining).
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

from alce.data.schema import OPERATION_NAMES
from alce.estimators.base import (
    FeaturePreprocessor,
    LightGBMSettings,
    split_early_stopping_groups,
    train_booster,
)
from alce.estimators.counts import enforce_count_consistency, expected_operations
from alce.estimators.probability_calibration import (
    IsotonicCalibration,
    fit_isotonic_calibration,
)
from alce.estimators.uncertainty import ConformalInterval
from alce.simulator.cost import (
    CostProfile,
    correction_cost,
    ground_truth_count_from_operations,
    manual_cost,
)

PREDICTION_COUNT_COLUMN = "box_geometry__prelabel_count"
KINDS = ("operation", "direct")
COUNT_TARGETS = {name: f"n_{name}" for name in OPERATION_NAMES}


@dataclass
class ImageEstimator:
    kind: str
    feature_groups: tuple[str, ...]
    settings: LightGBMSettings
    training_profile: CostProfile
    preprocessor: FeaturePreprocessor | None = None
    models: dict = field(default_factory=dict)
    bad_calibration: IsotonicCalibration | None = None
    critical_miss_calibration: IsotonicCalibration | None = None
    delta_interval: ConformalInterval | None = None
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
        return specification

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
            self.models[name] = train_booster(
                self.settings,
                objective,
                training_matrix,
                values,
                early_matrix,
                early_specification[name][1],
                self.preprocessor.feature_names,
                **extra,
            )
        return self

    def calibrate_bad_probability(self, raw_p_bad, observed_bad) -> None:
        self.bad_calibration = fit_isotonic_calibration(raw_p_bad, observed_bad)

    def calibrate_critical_miss_probability(self, raw_probability, observed_miss) -> None:
        self.critical_miss_calibration = fit_isotonic_calibration(raw_probability, observed_miss)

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
            output[f"raw_{name}"] = model.predict(matrix, num_iteration=model.best_iteration)
        output["ood_score"] = self.preprocessor.ood_score(features)
        return output

    def predict(self, features: pd.DataFrame, profile: CostProfile | None = None) -> pd.DataFrame:
        """Q, p_bad, consistent expected counts, costs, delta and its interval."""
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
