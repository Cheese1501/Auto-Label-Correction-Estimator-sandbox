"""Shared LightGBM pieces: settings, feature preprocessing, OOD score, training helper.

The preprocessor is fitted on the training rows of each fit only (fold-proper): PCA of the
DINOv3 embedding columns, standardisation used by the OOD score, and the OOD reference
quantiles. It is pickled together with the models.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alce.configuration import load_configuration
from alce.features.extract import columns_of_groups

EMBEDDING_COLUMN_MARKERS = ("__cls_", "__patch_mean_", "__uncovered_mean_")


@dataclass(frozen=True)
class LightGBMSettings:
    seed: int
    fold_count: int
    early_stopping_fraction: float
    early_stopping_rounds: int
    maximum_boosting_rounds: int
    learning_rate: float
    number_of_leaves: int
    minimum_data_in_leaf: int
    feature_fraction: float
    bagging_fraction: float
    bagging_frequency: int
    l2_regularization: float
    thread_count: int
    delta_quantiles: tuple[float, float]
    interval_coverage: float
    dinov3_pca_components: int
    effort_level_class_weight: str = "balanced"
    effort_quantiles: tuple[float, float] = (0.05, 0.95)
    probability_calibration: str = "isotonic"

    def __post_init__(self):
        if self.effort_level_class_weight not in ("balanced", "none"):
            raise ValueError("effort_level_class_weight must be 'balanced' or 'none'")
        if self.probability_calibration not in ("isotonic", "logistic"):
            raise ValueError("probability_calibration must be 'isotonic' or 'logistic'")
        if (
            len(self.effort_quantiles) != 2
            or not 0.0 < self.effort_quantiles[0] < self.effort_quantiles[1] < 1.0
        ):
            raise ValueError("effort_quantiles must be two increasing quantiles in (0, 1)")

    @classmethod
    def from_configuration(cls) -> LightGBMSettings:
        values = load_configuration("estimator")
        lightgbm = values["lightgbm"]
        return cls(
            seed=int(values["seed"]),
            fold_count=int(values["fold_count"]),
            early_stopping_fraction=float(values["early_stopping_fraction"]),
            early_stopping_rounds=int(values["early_stopping_rounds"]),
            maximum_boosting_rounds=int(values["maximum_boosting_rounds"]),
            learning_rate=float(lightgbm["learning_rate"]),
            number_of_leaves=int(lightgbm["number_of_leaves"]),
            minimum_data_in_leaf=int(lightgbm["minimum_data_in_leaf"]),
            feature_fraction=float(lightgbm["feature_fraction"]),
            bagging_fraction=float(lightgbm["bagging_fraction"]),
            bagging_frequency=int(lightgbm["bagging_frequency"]),
            l2_regularization=float(lightgbm["l2_regularization"]),
            thread_count=int(lightgbm["thread_count"]),
            delta_quantiles=tuple(float(value) for value in values["delta_quantiles"]),
            interval_coverage=float(values["interval_coverage"]),
            dinov3_pca_components=int(values["dinov3_pca_components"]),
            effort_level_class_weight=str(values.get("effort_level_class_weight", "balanced")),
            probability_calibration=str(values.get("probability_calibration", "isotonic")),
            effort_quantiles=tuple(
                float(value) for value in values.get("effort_quantiles", (0.05, 0.95))
            ),
        )

    def parameters(self, objective: str, **extra) -> dict:
        return {
            "objective": objective,
            "learning_rate": self.learning_rate,
            "num_leaves": self.number_of_leaves,
            "min_data_in_leaf": self.minimum_data_in_leaf,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_frequency,
            "lambda_l2": self.l2_regularization,
            "num_threads": self.thread_count,
            "seed": self.seed,
            "deterministic": True,
            "force_row_wise": True,
            "verbosity": -1,
            **extra,
        }


def is_embedding_column(name: str) -> bool:
    return any(marker in name for marker in EMBEDDING_COLUMN_MARKERS)


@dataclass
class FeaturePreprocessor:
    feature_groups: tuple[str, ...]
    pca_components: int
    seed: int
    scalar_columns: list[str] = field(default_factory=list)
    embedding_blocks: dict[str, list[str]] = field(default_factory=dict)  # prefix -> columns
    pcas: dict = field(default_factory=dict)
    ood_mean: np.ndarray | None = None
    ood_scale: np.ndarray | None = None
    ood_reference_scores: np.ndarray | None = None

    def fit(self, frame: pd.DataFrame) -> FeaturePreprocessor:
        from sklearn.decomposition import PCA

        if frame.columns.has_duplicates:
            raise ValueError("duplicate feature columns")
        columns = columns_of_groups(frame.columns, self.feature_groups)
        if not columns:
            raise ValueError(f"no feature columns for groups {self.feature_groups}")
        self.scalar_columns = [name for name in columns if not is_embedding_column(name)]
        self.embedding_blocks = {}
        for name in columns:
            if is_embedding_column(name):
                prefix = name.rsplit("_", 1)[0]
                self.embedding_blocks.setdefault(prefix, []).append(name)
        self.pcas = {}
        for prefix, block_columns in self.embedding_blocks.items():
            values = frame[block_columns].to_numpy(np.float64)
            component_count = min(self.pca_components, values.shape[1], max(len(values) - 1, 1))
            self.pcas[prefix] = PCA(n_components=component_count, random_state=self.seed).fit(
                values
            )
        matrix = self._raw_transform(frame)
        self.ood_mean = np.nanmean(matrix, axis=0)
        scale = np.nanstd(matrix, axis=0)
        self.ood_scale = np.where(scale > 1e-9, scale, 1.0)
        self.ood_reference_scores = np.sort(self._ood_score(matrix))
        return self

    @property
    def feature_names(self) -> list[str]:
        names = list(self.scalar_columns)
        for prefix, pca in self.pcas.items():
            names += [f"{prefix}_pca_{index:02d}" for index in range(pca.n_components_)]
        return names

    def _raw_transform(self, frame: pd.DataFrame) -> np.ndarray:
        if frame.columns.has_duplicates:
            raise ValueError("duplicate feature columns")
        expected = set(self.scalar_columns).union(*self.embedding_blocks.values())
        actual = set(columns_of_groups(frame.columns, self.feature_groups))
        if actual != expected:
            raise ValueError(
                f"feature schema mismatch: missing={sorted(expected - actual)}, "
                f"unexpected={sorted(actual - expected)}"
            )
        parts = [frame[self.scalar_columns].to_numpy(np.float64)]
        if np.isinf(parts[0]).any():
            raise ValueError("infinite scalar feature")
        for prefix, pca in self.pcas.items():
            parts.append(pca.transform(frame[self.embedding_blocks[prefix]].to_numpy(np.float64)))
        return np.hstack(parts)

    def _ood_score(self, matrix: np.ndarray) -> np.ndarray:
        standardized = (matrix - self.ood_mean) / self.ood_scale
        return np.sqrt(np.nanmean(np.square(np.nan_to_num(standardized, nan=0.0)), axis=1))

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self._raw_transform(frame)

    def ood_score(self, frame: pd.DataFrame) -> np.ndarray:
        """Root-mean-square z-score against the training rows (higher = more unusual)."""
        return self._ood_score(self._raw_transform(frame))

    def ood_threshold(self, quantile: float) -> float:
        return float(np.quantile(self.ood_reference_scores, quantile))


def train_booster(
    settings: LightGBMSettings,
    objective: str,
    training_matrix: np.ndarray,
    training_target: np.ndarray,
    early_stopping_matrix: np.ndarray,
    early_stopping_target: np.ndarray,
    feature_names: Sequence[str],
    training_weight: np.ndarray | None = None,
    early_stopping_weight: np.ndarray | None = None,
    **extra_parameters,
):
    import lightgbm

    training_set = lightgbm.Dataset(
        training_matrix,
        training_target,
        weight=training_weight,
        feature_name=list(feature_names),
        free_raw_data=False,
    )
    early_stopping_set = lightgbm.Dataset(
        early_stopping_matrix,
        early_stopping_target,
        weight=early_stopping_weight,
        reference=training_set,
    )
    return lightgbm.train(
        settings.parameters(objective, **extra_parameters),
        training_set,
        num_boost_round=settings.maximum_boosting_rounds,
        valid_sets=[early_stopping_set],
        callbacks=[lightgbm.early_stopping(settings.early_stopping_rounds, verbose=False)],
    )


def balanced_class_weights(training_labels, labels, class_count: int) -> np.ndarray:
    """Weight of each row of `labels`: n / (class_count x training rows of its class), with
    the counts taken from `training_labels` (a class absent from training gets weight 1)."""
    training_labels = np.asarray(training_labels, dtype=int)
    counts = np.bincount(training_labels, minlength=class_count).astype(np.float64)
    per_class = np.ones(class_count)
    present = counts > 0
    per_class[present] = len(training_labels) / (class_count * counts[present])
    return per_class[np.asarray(labels, dtype=int)]


def split_early_stopping_groups(group_ids: Sequence[str], fraction: float, seed: int) -> np.ndarray:
    """Boolean mask of rows held out for early stopping, chosen by whole groups."""
    group_ids = np.asarray(group_ids)
    unique_groups = np.unique(group_ids)
    random_generator = np.random.default_rng(seed)
    held_count = max(1, round(len(unique_groups) * fraction))
    held_groups = set(random_generator.choice(unique_groups, size=held_count, replace=False))
    return np.isin(group_ids, list(held_groups))
