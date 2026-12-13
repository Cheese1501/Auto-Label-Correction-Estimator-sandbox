import numpy as np
import pandas as pd
import pytest

from alce.evaluation.review_priority import (
    inspected_mask,
    priority_order,
    recall_at_budget,
    review_priority_table,
    review_queue,
)


def test_missing_scores_rank_first_and_budget_picks_top():
    scores = np.array([0.1, np.nan, 0.9, 0.5])
    assert list(priority_order(scores)[:2]) == [1, 2]
    assert list(inspected_mask(scores, 0.5)) == [False, True, True, False]
    with pytest.raises(ValueError):
        inspected_mask(scores, 1.5)


def test_recall_at_budget_and_random_reference():
    positives = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    perfect = np.linspace(1, 0, 10)
    assert recall_at_budget(perfect, positives, 0.2) == pytest.approx(1.0)
    assert recall_at_budget(-perfect, positives, 0.2) == pytest.approx(0.0)
    assert np.isnan(recall_at_budget(perfect, np.zeros(10, bool), 0.2))


def test_review_priority_table_compares_to_reference():
    random_generator = np.random.default_rng(0)
    count = 400
    positives = random_generator.random(count) < 0.2
    informative = positives + random_generator.normal(0, 0.5, count)
    noise = random_generator.random(count)
    table = review_priority_table(
        {"noise": noise, "model": informative},
        {"bad": positives},
        group_ids=np.arange(count) // 2,
        budgets=[0.2],
        reference="noise",
        resamples=300,
    )
    model = table[table["queue"] == "model"].iloc[0]
    assert model["recall"] > 0.5 and model["lift_over_random"] > 2
    assert model["recall_difference_lower"] > 0
    assert "recall_difference" not in table[table["queue"] == "noise"].dropna(axis=1)


def test_review_queue_puts_missed_person_warnings_first():
    decisions = pd.DataFrame(
        {
            "image_id": ["a", "b", "c"],
            "p_bad": [0.9, 0.2, 0.5],
            "p_critical_miss": [0.05, 0.3, np.nan],
        }
    )
    queue = review_queue(decisions, 0.1)
    assert list(queue["image_id"]) == ["c", "b", "a"]
    assert list(queue["missed_person_warning"]) == [True, True, False]
    assert list(queue["review_rank"]) == [1, 2, 3]
