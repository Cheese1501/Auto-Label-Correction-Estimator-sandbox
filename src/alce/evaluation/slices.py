"""Slices of images where the detector fails most (data mining over BDD attributes).

Groups images by time of day, weather, scene and pre-label density (single attributes and
pairs) and reports, per slice, the share of problem images with a 95% Wilson interval and its
ratio to the whole split. Two sources:
- `targets` (offline, reads GT): observed bad / critical-miss rates and mean effort.
- `predictions` (no GT, usable on an unlabeled batch): mean p_bad, p_critical_miss and
  predicted effort, and the share of images with a missed-person warning.
Density uses the number of pre-label boxes, so both sources slice the same images the same way.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np
import pandas as pd

SLICE_ATTRIBUTES = ("time_of_day", "weather", "scene", "density")


def wilson_interval(successes: float, total: int, confidence_z: float = 1.959964):
    """95% Wilson score interval of a proportion (also for fractional successes)."""
    if total <= 0:
        return float("nan"), float("nan")
    share = successes / total
    denominator = 1 + confidence_z**2 / total
    centre = (share + confidence_z**2 / (2 * total)) / denominator
    half_width = (
        confidence_z
        * np.sqrt(share * (1 - share) / total + confidence_z**2 / (4 * total**2))
        / denominator
    )
    return float(max(0.0, centre - half_width)), float(min(1.0, centre + half_width))


def density_bins(box_counts, edges: Sequence[float]) -> pd.Series:
    """Labels like '0-4', '5-9', '20+' from pre-label box counts and bin edges."""
    edges = [float(edge) for edge in edges]
    labels = [
        f"{int(low)}-{int(high) - 1}" for low, high in zip(edges[:-1], edges[1:], strict=True)
    ]
    labels.append(f"{int(edges[-1])}+")
    bins = np.digitize(np.asarray(box_counts, dtype=np.float64), edges[1:])
    return pd.Series(np.asarray(labels, dtype=object)[bins])


def slice_table(
    frame: pd.DataFrame,
    attributes: Sequence[str],
    rate_column: str,
    mean_columns: Sequence[str] = (),
    minimum_images: int = 30,
    with_pairs: bool = True,
) -> pd.DataFrame:
    """One row per slice with at least `minimum_images` images, sorted by how much more often
    than average its images are problems (`rate_ratio`). `rate_column` is a 0/1 flag or a
    probability; its mean is the slice rate."""
    overall = float(frame[rate_column].mean())
    groupings = [(attribute,) for attribute in attributes]
    if with_pairs:
        groupings += list(combinations(attributes, 2))
    rows = []
    for grouping in groupings:
        for values, members in frame.groupby(list(grouping), dropna=False):
            values = values if isinstance(values, tuple) else (values,)
            count = len(members)
            if count < minimum_images:
                continue
            rate = float(members[rate_column].mean())
            low, high = wilson_interval(rate * count, count)
            row = {
                "slice": " & ".join(
                    f"{name}={value}" for name, value in zip(grouping, values, strict=True)
                ),
                "attributes": len(grouping),
                "image_count": count,
                "image_share": count / len(frame),
                f"{rate_column}_rate": rate,
                f"{rate_column}_rate_lower": low,
                f"{rate_column}_rate_upper": high,
                "rate_ratio": rate / overall if overall > 0 else float("nan"),
                "above_average": low > overall,
            }
            for column in mean_columns:
                row[f"{column}_mean"] = float(members[column].mean())
            rows.append(row)
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.sort_values(["rate_ratio", "image_count"], ascending=[False, False]).reset_index(
        drop=True
    )


def slice_frame(
    manifest: pd.DataFrame,
    box_counts,
    density_edges: Sequence[float],
) -> pd.DataFrame:
    """Image attributes for slicing, aligned with `manifest` rows."""
    frame = manifest[["image_id", "time_of_day", "weather", "scene"]].reset_index(drop=True)
    frame["density"] = density_bins(box_counts, density_edges)
    return frame
