"""Synthetic features + targets for estimator / routing tests (no BDD data needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alce.estimators.base import LightGBMSettings
from alce.simulator.cost import correction_cost, load_cost_profile, manual_cost, oracle_route


def small_settings(**changes) -> LightGBMSettings:
    values = dict(
        seed=0, fold_count=3, early_stopping_fraction=0.2, early_stopping_rounds=20,
        maximum_boosting_rounds=200, learning_rate=0.1, number_of_leaves=8,
        minimum_data_in_leaf=10, feature_fraction=1.0, bagging_fraction=1.0,
        bagging_frequency=0, l2_regularization=0.0, thread_count=1,
        delta_quantiles=(0.05, 0.95), interval_coverage=0.9, dinov3_pca_components=3,
    )  # fmt: skip
    return LightGBMSettings(**(values | changes))


def synthetic_dataset(image_count: int = 600, seed: int = 0):
    """(features, targets, group ids) with targets driven by the features."""
    random_generator = np.random.default_rng(seed)
    count = random_generator.integers(0, 20, image_count)
    confidence = np.where(count > 0, random_generator.uniform(0.3, 0.95, image_count), np.nan)
    darkness = random_generator.uniform(0, 1, image_count)
    embedding = random_generator.normal(size=(image_count, 6))
    difficulty = np.clip(
        np.nan_to_num(1 - confidence, nan=1.0) + darkness + 0.3 * embedding[:, 0], 0, None
    )
    add = random_generator.poisson(np.clip(0.2 + 2 * difficulty, 0, None))
    delete = np.minimum(random_generator.poisson(0.3 * difficulty), count)
    resize = np.minimum(random_generator.poisson(0.5 * difficulty * count / 10), count - delete)
    relabel = np.minimum(random_generator.poisson(0.1 * difficulty), count - delete)
    n_gt = count - delete + add
    profile = load_cost_profile("base_v1")
    corr = correction_cost(profile, count, add, delete, resize, relabel)
    manual = manual_cost(profile, n_gt)
    bad = (add + delete + resize + relabel) > 0
    effort = np.clip(difficulty / 3.0, 0.0, 1.0)
    critical_miss = add > 2
    level_rank = np.where(effort <= 0.2, 0, np.where(effort <= 0.5, 1, 2))
    level_rank = np.where(critical_miss, np.maximum(level_rank, 1), level_rank)
    image_ids = [f"g{index // 2:04d}-{index:05d}" for index in range(image_count)]
    features = pd.DataFrame(
        {
            "image_id": image_ids,
            "feature_version": "test",
            "yolo_confidence__confidence_mean": confidence,
            "yolo_confidence__prelabel_empty": (count == 0).astype(float),
            "box_geometry__prelabel_count": count.astype(float),
            "image_statistics__dark_pixel_fraction": darkness,
            **{f"dinov3_global__cls_{index:03d}": embedding[:, index] for index in range(6)},
            "dinov3_global__cls_norm": np.linalg.norm(embedding, axis=1),
        }
    )
    targets = pd.DataFrame(
        {
            "image_id": image_ids,
            "n_pred": count,
            "n_gt": n_gt,
            "n_add": add,
            "n_delete": delete,
            "n_resize": resize,
            "n_relabel": relabel,
            "n_keep": count - delete - resize,
            "n_gt_critical": (n_gt > 3).astype(int),
            "n_add_critical": (add > 2).astype(int),
            "quality": np.clip(1 - 0.3 * difficulty, 0, 1),
            "f1_50": np.clip(1 - 0.3 * difficulty, 0, 1),
            "proxy_corr": corr,
            "proxy_manual": manual,
            "proxy_delta": manual - corr,
            "bad": bad.astype(int),
            "bad_any": bad.astype(int),
            "n_severe": add + delete + resize + relabel,
            "critical_miss": critical_miss.astype(int),
            "effort": effort,
            "effort_level": np.asarray(["Low", "Medium", "High"], dtype=object)[level_rank],
            "oracle_route": oracle_route(bad, corr, manual),
        }
    )
    group_ids = [image_id.split("-")[0] for image_id in image_ids]
    return features, targets, group_ids
