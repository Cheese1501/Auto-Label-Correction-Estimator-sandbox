import numpy as np
import pandas as pd

from alce.evaluation.slices import density_bins, slice_table, wilson_interval


def test_wilson_interval_contains_share():
    low, high = wilson_interval(10, 100)
    assert low < 0.1 < high and low >= 0 and high <= 1
    assert all(np.isnan(wilson_interval(0, 0)))


def test_density_bins_labels():
    assert list(density_bins([0, 4, 5, 25, 99], [0, 5, 10, 20])) == [
        "0-4", "0-4", "5-9", "20+", "20+"
    ]  # fmt: skip


def test_slice_table_finds_the_failing_slice():
    random_generator = np.random.default_rng(1)
    count = 600
    frame = pd.DataFrame(
        {
            "time_of_day": random_generator.choice(["daytime", "night"], count),
            "weather": random_generator.choice(["clear", "rainy"], count),
        }
    )
    night_rain = (frame["time_of_day"] == "night") & (frame["weather"] == "rainy")
    frame["bad"] = (random_generator.random(count) < np.where(night_rain, 0.8, 0.2)).astype(float)
    table = slice_table(frame, ["time_of_day", "weather"], "bad", minimum_images=30)
    top = table.iloc[0]
    assert top["slice"] == "time_of_day=night & weather=rainy"
    assert top["above_average"] and top["rate_ratio"] > 2
    assert top["bad_rate_lower"] <= top["bad_rate"] <= top["bad_rate_upper"]
    assert (table["image_count"] >= 30).all()
    assert slice_table(frame, ["weather"], "bad", minimum_images=10_000).empty


def test_slice_report_refuses_ground_truth_on_final_test(monkeypatch):
    from typer.testing import CliRunner

    from alce.pipeline import app

    result = CliRunner().invoke(
        app, ["slice-report", "--split", "final_test", "--source", "targets"]
    )
    assert result.exit_code != 0
