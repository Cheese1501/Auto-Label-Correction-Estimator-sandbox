import numpy as np
import pandas as pd

from alce.evaluation.openjev_pilot import openjev_signal, pilot_image_selection


def test_pilot_selection_is_fixed_and_sorted():
    image_ids = [f"image_{index:03d}" for index in range(50)]
    first = pilot_image_selection(reversed(image_ids), 10, seed=7)
    assert first == pilot_image_selection(image_ids, 10, seed=7)
    assert first == sorted(first) and len(set(first)) == 10
    assert pilot_image_selection(image_ids, 99, seed=7) == image_ids


def test_signal_ranks_bad_images_and_skips_count_features():
    image_ids = [f"image_{index}" for index in range(8)]
    bad = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=bool)
    judgments = pd.DataFrame(
        {
            "image_id": image_ids,
            "openjev__box_contradiction_mean": np.linspace(0.1, 0.9, 8),
            "openjev__box_entailment_mean": [np.nan] * 8,
            "openjev__box_count_scored": [3] * 8,
        }
    )
    targets = pd.DataFrame(
        {
            "image_id": image_ids,
            "bad": bad,
            "effort": np.linspace(0.0, 0.7, 8),
            "n_add": [0, 0, 1, 1, 2, 2, 3, 3],
        }
    )
    base = pd.DataFrame(
        {"image_id": image_ids, "p_bad": [0.5] * 8, "effort": np.linspace(0.0, 0.7, 8)}
    )
    report = openjev_signal(judgments, targets, base)
    contradiction = report["features"]["openjev__box_contradiction_mean"]
    assert report["images"] == 8 and report["bad_share"] == 0.5
    assert contradiction["auroc_bad"] == 1.0
    assert contradiction["spearman_effort"] == 1.0
    assert contradiction["spearman_base_effort_residual"] is None  # residual is constant zero
    assert report["features"]["openjev__box_entailment_mean"]["auroc_bad"] is None
    assert "openjev__box_count_scored" not in report["features"]
    assert report["base"]["auroc_bad"] == 0.5
