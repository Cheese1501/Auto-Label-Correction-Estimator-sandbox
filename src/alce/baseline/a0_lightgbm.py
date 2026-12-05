"""A0 baseline: LightGBM on the 64 image statistics predicting q_proxy and t_proxy (P1-T5).

Fit on stage1_ids (early stopping on a seeded 10% slice of stage1_ids), evaluate on
stage1_val_ids. assert_no_leak forbids pilot_test, calib and stage1_val during fitting
(I2, I3).
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from alce.configuration import load_configuration
from alce.data.splits import Splits, assert_no_leak
from alce.features.image_statistics import IMAGE_STATISTICS_FEATURE_NAMES

TARGET_NAMES = ("q_proxy", "t_proxy")
FORBIDDEN_FOR_FITTING = ("pilot_test_ids", "calib_ids", "stage1_val_ids")


@dataclass(frozen=True)
class A0Parameters:
    seed: int
    early_stopping_fraction: float
    early_stopping_rounds: int
    maximum_boosting_rounds: int
    learning_rate: float
    number_of_leaves: int
    minimum_child_samples: int
    feature_fraction: float
    bagging_fraction: float
    bagging_frequency: int
    l2_regularization: float

    @classmethod
    def from_configuration(cls) -> A0Parameters:
        values = load_configuration("baseline_a0")
        return cls(**{field.name: values[field.name] for field in fields(cls)})

    def lightgbm_parameters(self, objective: str) -> dict:
        return {
            "objective": objective,
            "learning_rate": self.learning_rate,
            "num_leaves": self.number_of_leaves,
            "min_child_samples": self.minimum_child_samples,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_frequency,
            "lambda_l2": self.l2_regularization,
            "seed": self.seed,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": 1,  # bit-identical reruns
            "verbosity": -1,
        }


@dataclass
class A0Result:
    models: dict  # target name -> lightgbm.Booster
    metrics: dict[str, dict[str, float]]  # target name -> metric -> value
    validation_predictions: pd.DataFrame  # image_id, <target>, <target>_predicted


def evaluate_predictions(true_values: np.ndarray, predicted_values: np.ndarray) -> dict:
    true_values = np.asarray(true_values, dtype=np.float64)
    predicted_values = np.asarray(predicted_values, dtype=np.float64)
    return {
        "spearman": float(spearmanr(true_values, predicted_values).statistic),
        "mae": float(np.abs(true_values - predicted_values).mean()),
    }


def _target_transform(target_name: str, values: np.ndarray) -> np.ndarray:
    return np.log1p(values) if target_name == "t_proxy" else values


def _inverse_target_transform(target_name: str, values: np.ndarray) -> np.ndarray:
    return np.expm1(values) if target_name == "t_proxy" else values


def _objective(target_name: str) -> str:
    return "cross_entropy" if target_name == "q_proxy" else "regression"


def train_and_evaluate_a0(
    image_statistics: pd.DataFrame,
    targets: pd.DataFrame,
    splits: Splits,
    parameters: A0Parameters,
) -> A0Result:
    """`image_statistics` and `targets` are indexed by image_id."""
    import lightgbm

    fitting_ids = sorted(splits.stage1_ids)
    assert_no_leak(fitting_ids, splits=splits, forbidden_split_names=FORBIDDEN_FOR_FITTING)
    validation_ids = sorted(splits.stage1_val_ids)

    random_generator = np.random.default_rng(parameters.seed)
    early_stopping_count = round(len(fitting_ids) * parameters.early_stopping_fraction)
    early_stopping_ids = set(
        random_generator.choice(fitting_ids, size=early_stopping_count, replace=False)
    )
    training_ids = [image_id for image_id in fitting_ids if image_id not in early_stopping_ids]
    early_stopping_ids = sorted(early_stopping_ids)

    feature_names = list(IMAGE_STATISTICS_FEATURE_NAMES)
    models, metrics = {}, {}
    validation_predictions = pd.DataFrame({"image_id": validation_ids})
    for target_name in TARGET_NAMES:
        training_set = lightgbm.Dataset(
            image_statistics.loc[training_ids, feature_names],
            _target_transform(target_name, targets.loc[training_ids, target_name].to_numpy()),
            free_raw_data=False,
        )
        early_stopping_set = lightgbm.Dataset(
            image_statistics.loc[early_stopping_ids, feature_names],
            _target_transform(target_name, targets.loc[early_stopping_ids, target_name].to_numpy()),
            reference=training_set,
        )
        model = lightgbm.train(
            parameters.lightgbm_parameters(_objective(target_name)),
            training_set,
            num_boost_round=parameters.maximum_boosting_rounds,
            valid_sets=[early_stopping_set],
            callbacks=[lightgbm.early_stopping(parameters.early_stopping_rounds, verbose=False)],
        )
        predicted = _inverse_target_transform(
            target_name,
            model.predict(
                image_statistics.loc[validation_ids, feature_names],
                num_iteration=model.best_iteration,
            ),
        )
        true_values = targets.loc[validation_ids, target_name].to_numpy(np.float64)
        training_mean = targets.loc[fitting_ids, target_name].mean()
        metrics[target_name] = {
            **evaluate_predictions(true_values, predicted),
            "constant_mae": float(np.abs(true_values - training_mean).mean()),
            "best_iteration": int(model.best_iteration),
        }
        models[target_name] = model
        validation_predictions[target_name] = true_values
        validation_predictions[f"{target_name}_predicted"] = predicted
    metrics["sizes"] = {
        "training": len(training_ids),
        "early_stopping": len(early_stopping_ids),
        "validation": len(validation_ids),
    }
    return A0Result(models, metrics, validation_predictions)


def summarize_a0(result: A0Result, top_feature_count: int = 10) -> str:
    sizes = result.metrics["sizes"]
    lines = [
        f"A0 LightGBM: train {sizes['training']}, early stopping {sizes['early_stopping']} "
        f"(both stage1_ids), evaluated on stage1_val_ids ({sizes['validation']})",
        f"  {'target':<10}{'Spearman':>10}{'MAE':>10}{'MAE const':>11}{'rounds':>8}",
    ]
    for target_name in TARGET_NAMES:
        values = result.metrics[target_name]
        lines.append(
            f"  {target_name:<10}{values['spearman']:>10.3f}{values['mae']:>10.3f}"
            f"{values['constant_mae']:>11.3f}{values['best_iteration']:>8}"
        )
    for target_name, model in result.models.items():
        gains = model.feature_importance(importance_type="gain")
        order = np.argsort(gains)[::-1][:top_feature_count]
        total = gains.sum() or 1.0
        top = ", ".join(
            f"{model.feature_name()[index]} {100 * gains[index] / total:.0f}%" for index in order
        )
        lines.append(f"  top features ({target_name}, gain): {top}")
    return "\n".join(lines)
