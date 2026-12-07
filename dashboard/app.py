"""ALCE dashboard (PROJECT_PLAN §9.1).

Run `streamlit run dashboard/app.py` after `pip install -e .[dashboard]`.

Reads only stored outputs (decisions, predictions, policy results, sensitivity); it never runs
a model. GT overlays appear only on the offline-evaluation page.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as parquet
import streamlit as st
from PIL import Image, ImageDraw

from alce.configuration import resolve_path
from alce.data.schema import BDD_CLASSES, ROUTES

DISCLAIMER = "Simulated costs from GT-derived operations: not measured human annotation time."


@st.cache_data
def read_parquet(path: str) -> pd.DataFrame:
    return parquet.read_table(path).to_pandas()


@st.cache_data
def read_manifest(path: str) -> pd.DataFrame:
    """Manifest indexed by image id, image paths moved to this machine's BDD folders."""
    from alce.data.prepare import relocate_image_paths

    manifest = read_parquet(path)
    directories = {
        official_split: resolve_path(f"bdd_images_{official_split}")
        for official_split in manifest["official_split"].unique()
    }
    return relocate_image_paths(manifest, directories).set_index("image_id")


def existing(path: Path) -> Path | None:
    return path if path.exists() else None


def draw_boxes(image_path: str, boxes: pd.DataFrame, color: str) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for row in boxes.itertuples():
        draw.rectangle([row.x1, row.y1, row.x2, row.y2], outline=color, width=3)
        draw.text((row.x1, max(row.y1 - 12, 0)), BDD_CLASSES[int(row.class_id)], fill=color)
    return image


data, experiments = resolve_path("data"), resolve_path("experiments")
split = st.sidebar.selectbox("Split", ["final_test", "calibration", "estimator_val"])
page = st.sidebar.radio(
    "Page", ["Overview", "Image inspection", "Offline evaluation", "Experiments", "Batch inference"]
)
st.sidebar.caption(DISCLAIMER)
decisions_path = existing(data / "decisions" / f"decisions_{split}.parquet")
results_path = existing(experiments / split / "policy_results.csv")

if page == "Overview":
    st.title("Overview")
    if decisions_path is None:
        st.info(f"Run `alce decide --split {split}` first.")
    else:
        decisions = read_parquet(str(decisions_path))
        columns = st.columns(4)
        columns[0].metric("Images", len(decisions))
        columns[1].metric("Mean predicted quality", f"{decisions['quality'].mean():.3f}")
        columns[2].metric("Jev calls", int(decisions["called_jev"].sum()))
        columns[3].metric("ACCEPT share", f"{(decisions['route'] == 'ACCEPT').mean():.1%}")
        st.bar_chart(decisions["route"].value_counts().reindex(ROUTES, fill_value=0))
        st.bar_chart(pd.cut(decisions["quality"], bins=10).value_counts().sort_index().astype(int))
    if results_path is not None:
        st.subheader("Policies on GT targets")
        st.dataframe(pd.read_csv(results_path))

elif page == "Image inspection":
    st.title("Image inspection")
    if decisions_path is None:
        st.info(f"Run `alce decide --split {split}` first.")
    else:
        decisions = read_parquet(str(decisions_path))
        manifest = read_manifest(str(data / "manifests" / "manifest.parquet"))
        route = st.selectbox("Route", ["all", *ROUTES])
        shown = decisions if route == "all" else decisions[decisions["route"] == route]
        image_id = st.selectbox("Image", shown["image_id"].tolist())
        row = shown.set_index("image_id").loc[image_id]
        predictions_directory = data / "predictions" / split
        predictions = pd.concat(
            [read_parquet(str(path)) for path in sorted(predictions_directory.glob("*.parquet"))]
        )
        boxes = predictions[(predictions["image_id"] == image_id) & predictions["is_prelabel"]]
        st.image(draw_boxes(manifest.at[image_id, "path"], boxes, "yellow"))
        st.json(
            {
                "route": row["route"],
                "reason": row["reason"],
                "quality": float(row["quality"]),
                "p_bad": float(row["p_bad"]),
                "expected": {
                    name: float(row[f"expected_{name}"])
                    for name in ("add", "delete", "resize", "relabel")
                },
                "cost_correction": float(row["cost_correction"]),
                "cost_manual": float(row["cost_manual"]),
                "delta_interval": [float(row["delta_low"]), float(row["delta_high"])],
                "jev": {"called": bool(row["called_jev"]), "status": row["jev_status"]},
                "disclaimer": DISCLAIMER,
            }
        )
        st.dataframe(boxes[["pred_id", "class_id", "confidence", "x1", "y1", "x2", "y2"]])

elif page == "Offline evaluation":
    st.title("Offline evaluation (uses GT)")
    targets_path = existing(data / "targets" / "targets.parquet")
    if targets_path is None or decisions_path is None:
        st.info("Needs targets.parquet and decisions.")
    else:
        targets = read_parquet(str(targets_path)).set_index("image_id")
        decisions = read_parquet(str(decisions_path)).set_index("image_id")
        joined = decisions.join(targets, rsuffix="_target", how="inner")
        st.subheader("Route vs GT oracle")
        st.dataframe(pd.crosstab(joined["oracle_route"], joined["route"]))
        st.subheader("Predicted vs actual simulated correction cost")
        st.scatter_chart(joined, x="proxy_corr", y="cost_correction")
        image_id = st.selectbox("Image with GT overlay", joined.index.tolist())
        ground_truth = read_parquet(str(data / "targets" / "ground_truth.parquet"))
        manifest = read_manifest(str(data / "manifests" / "manifest.parquet"))
        st.image(
            draw_boxes(
                manifest.at[image_id, "path"],
                ground_truth[ground_truth["image_id"] == image_id],
                "lime",
            ),
            caption="GT (offline only, never an inference input)",
        )
        st.json(targets.loc[image_id].to_dict())

elif page == "Experiments":
    st.title("Experiments")
    if results_path is not None:
        st.dataframe(pd.read_csv(results_path))
    report = existing(experiments / split / "report.json")
    if report is not None:
        st.json(json.loads(report.read_text(encoding="utf-8"))["paired_comparisons"])
    for path in sorted((experiments / split).glob("subgroups_*.csv")):
        st.subheader(path.stem)
        st.dataframe(pd.read_csv(path))
    for path in sorted((experiments / split / "sensitivity").glob("profiles_*.csv")):
        profiles = pd.read_csv(path)
        st.subheader(f"Cost-weight sensitivity: {path.stem}")
        st.bar_chart(profiles["saving_vs_manual_percent"].round().value_counts().sort_index())
    st.caption(DISCLAIMER)

else:
    st.title("Batch inference")
    st.markdown(
        "Run the locked pipeline from the command line, then push the routed batch to CVAT:\n\n"
        f"```\nalce decide --split {split}\n"
        f"alce export-cvat --split {split} --batch-id <name> --limit 50\n```"
    )
    if decisions_path is not None:
        decisions = read_parquet(str(decisions_path))
        st.download_button(
            "Download decisions CSV",
            decisions.to_csv(index=False).encode(),
            file_name=f"decisions_{split}.csv",
        )
    for path in sorted((data / "cvat").glob("*_mapping.json")):
        mapping = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
        st.subheader(path.stem)
        st.dataframe(mapping.groupby(["route", "task_id"]).size().rename("images"))
