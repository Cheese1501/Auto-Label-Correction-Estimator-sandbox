"""ALCE dashboard (PROJECT_PLAN §9.1).

Run `streamlit run dashboard/app.py` after `pip install -e .[dashboard]`.

Reads only stored outputs (decisions, predictions, policy results, sensitivity); it never runs
a model itself. The "Live demo" page sends an image to the internal API (`alce serve`, address
in ALCE_API_URL, default http://127.0.0.1:8000), which runs the locked pipeline. GT appears only
on the offline-evaluation page and, for BDD test images, in the demo's clearly marked
"offline check" block.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet as parquet
import streamlit as st
from PIL import Image, ImageDraw

from alce.configuration import load_configuration, resolve_path
from alce.data.schema import BDD_CLASSES, ROUTES

DISCLAIMER = "Simulated costs from GT-derived operations: not measured human annotation time."
API_URL = os.environ.get("ALCE_API_URL", "http://127.0.0.1:8000").rstrip("/")
ROUTE_COLORS = {"ACCEPT": "green", "CORRECTION": "orange", "MANUAL": "red"}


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


def api_health() -> dict | None:
    import requests

    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        return response.json() if response.ok else None
    except requests.RequestException:
        return None


def api_predict(content: bytes, file_name: str, image_id: str | None, profile: str) -> dict:
    import requests

    data = {"cost_profile": profile}
    if image_id:
        data["image_id"] = image_id
    response = requests.post(
        f"{API_URL}/predict", files={"image": (file_name, content)}, data=data, timeout=300
    )
    if not response.ok:
        raise RuntimeError(f"API {response.status_code}: {response.text[:300]}")
    return response.json()


def draw_prelabels(content: bytes, prelabels: list[dict]) -> Image.Image:
    image = Image.open(io.BytesIO(content)).convert("RGB")
    draw = ImageDraw.Draw(image)
    for index, box in enumerate(prelabels, start=1):
        x1, y1, x2, y2 = box["box_xyxy"]
        draw.rectangle([x1, y1, x2, y2], outline="yellow", width=3)
        label = f"{index} {box['class_name']} {box['confidence']:.2f}"
        draw.text((x1, max(y1 - 12, 0)), label, fill="yellow")
    return image


def show_live_demo() -> None:
    st.title("Live demo")
    st.caption(
        "One image through the locked pipeline: YOLO26s pre-label -> features -> estimator -> "
        "route. Jev is not called here. " + DISCLAIMER
    )
    health = api_health()
    if health is None:
        st.error(f"The API at {API_URL} is not answering. Start it with `alce serve`.")
        return
    st.success(f"API ready: model {health['model_version']}, detector {health['detector_version']}")
    source = st.radio("Image", ["Upload an image", "BDD test image"], horizontal=True)
    content, file_name, image_id = None, "image.jpg", None
    if source == "Upload an image":
        upload = st.file_uploader("JPEG or PNG", type=["jpg", "jpeg", "png"])
        if upload is not None:
            content, file_name = upload.getvalue(), upload.name
    else:
        manifest_path = data / "manifests" / "manifest.parquet"
        if not manifest_path.exists():
            st.info("No manifest here: run `alce prepare` or copy data/manifests.")
            return
        manifest = read_manifest(str(manifest_path))
        test_images = manifest[manifest["split"] == "final_test"]
        image_id = st.selectbox("Image", sorted(test_images.index)[:2000])
        path = Path(test_images.at[image_id, "path"])
        if not path.is_file():
            st.warning(f"{path} is not on this machine (bdd_images_val in configs/paths.yaml).")
            return
        content, file_name = path.read_bytes(), path.name
    profiles = list(load_configuration("cost_profiles")["profiles"])
    profile = st.selectbox("Cost profile", profiles)
    if content is None or not st.button("Analyse", type="primary"):
        return
    with st.spinner("Running the locked pipeline..."):
        try:
            answer = api_predict(content, file_name, image_id, profile)
        except RuntimeError as error:
            st.error(str(error))
            return
    route = answer["route"]
    st.markdown(f"## :{ROUTE_COLORS.get(route, 'gray')}[{route}]  ·  {answer['reason']}")
    left, right = st.columns([3, 2])
    left.image(draw_prelabels(content, answer["prelabels"]), caption="YOLO26s pre-label")
    with right:
        first, second = st.columns(2)
        first.metric("Predicted quality Q", f"{answer['quality_score']:.3f}")
        second.metric("P(severe error)", f"{answer['p_bad']:.3f}")
        first.metric("Pre-label boxes", answer["n_predictions"])
        if answer.get("p_critical_miss") is not None:
            second.metric("P(missed pedestrian/rider)", f"{answer['p_critical_miss']:.3f}")
        if answer["estimated_gt_count"] is not None:
            second.metric("Estimated objects", f"{answer['estimated_gt_count']:.1f}")
        st.subheader("Expected operations")
        st.bar_chart(pd.Series(answer["expected_errors"], name="expected count"))
        st.subheader("Simulated cost (seconds)")
        low, high = answer["proxy_delta_interval_90"]
        st.dataframe(
            pd.DataFrame(
                {
                    "seconds": [
                        answer["proxy_correction_seconds"],
                        answer["proxy_manual_seconds"],
                        answer["proxy_delta_seconds"],
                    ]
                },
                index=["correct the pre-label", "draw from scratch", "saving of correcting"],
            )
        )
        if low is not None:
            st.caption(f"90% interval of the saving: {low:.1f} to {high:.1f} s")
        st.caption(f"OOD score {answer['ood_score']} · timings {answer['timings_ms']}")
    targets_path = data / "targets" / "targets.parquet"
    if source == "BDD test image" and targets_path.exists():
        targets = read_parquet(str(targets_path)).set_index("image_id")
        if image_id in targets.index:
            truth = targets.loc[image_id]
            with st.expander("Offline check against GT (never an input of the decision)"):
                st.dataframe(
                    pd.DataFrame(
                        {
                            "predicted": [answer["expected_errors"][name] for name in
                                          ("add", "delete", "resize", "relabel")],
                            "from GT": [truth[f"n_{name}"] for name in
                                        ("add", "delete", "resize", "relabel")],
                        },
                        index=["ADD", "DELETE", "RESIZE", "RELABEL"],
                    )
                )  # fmt: skip
                st.write(f"Best route from GT: **{truth['oracle_route']}**")
    with st.expander("API response (JSON)"):
        st.json(answer)


data, experiments = resolve_path("data"), resolve_path("experiments")
split = st.sidebar.selectbox("Split", ["final_test", "calibration", "estimator_val"])
page = st.sidebar.radio(
    "Page",
    [
        "Live demo",
        "Overview",
        "Image inspection",
        "Offline evaluation",
        "Experiments",
        "Batch inference",
    ],
)
st.sidebar.caption(DISCLAIMER)
decisions_path = existing(data / "decisions" / f"decisions_{split}.parquet")
results_path = existing(experiments / split / "policy_results.csv")

if page == "Live demo":
    show_live_demo()

elif page == "Overview":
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
        quality_bins = pd.cut(decisions["quality"], bins=[index / 10 for index in range(11)])
        histogram = quality_bins.value_counts().sort_index().astype(int)
        histogram.index = [
            f"{interval.left:.1f}-{interval.right:.1f}" for interval in histogram.index
        ]
        st.caption("Predicted quality Q (images per bin)")
        st.bar_chart(histogram)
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
                "p_critical_miss": float(row.get("p_critical_miss", float("nan"))),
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
        joined = decisions.merge(
            targets, left_index=True, right_index=True, how="inner", suffixes=("", "_target")
        )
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
    curves_path = existing(experiments / split / "risk_coverage_curves.csv")
    if curves_path is not None:
        st.subheader("Risk-coverage: accepting the safest images first")
        st.caption(
            "Coverage = share of images accepted without review; risk = share of accepted "
            "images that still needed a fix. Lower curve = better ranking (lower AURC)."
        )
        curves = pd.read_csv(curves_path)
        st.line_chart(curves, x="coverage", y="risk", color="method")
        if report is not None:
            summary = json.loads(report.read_text(encoding="utf-8")).get("risk_coverage", {})
            st.dataframe(
                pd.DataFrame(
                    {"method": list(summary), "aurc": [item["aurc"] for item in summary.values()]}
                ).sort_values("aurc")
            )
    near_tie_path = existing(experiments / split / "correction_manual_near_tie.csv")
    if near_tie_path is not None:
        st.subheader("CORRECTION vs MANUAL near a tie")
        st.caption(
            "Images neither the policy nor the oracle accepts, binned by the predicted gap "
            "|C_m - C_c|: wrong choices and their regret."
        )
        st.dataframe(pd.read_csv(near_tie_path))
    levels_path = existing(experiments / split / "risk_coverage_levels.csv")
    if levels_path is not None:
        st.subheader("Coverage at each tolerated risk (threshold chosen on calibration)")
        st.dataframe(pd.read_csv(levels_path))
    for path in sorted((experiments / split).glob("subgroups_*.csv")):
        st.subheader(path.stem)
        st.dataframe(pd.read_csv(path))
    for path in sorted((experiments / split / "sensitivity").glob("noisy_prelabel_*.csv")):
        noisy = pd.read_csv(path)
        st.subheader(f"Noisy pre-labels: when does MANUAL pay off? ({path.stem})")
        st.caption(
            "Checking a box (verify) and judging a false box (delete) cost more; other weights "
            "stay at the default profile. Shares of images routed to MANUAL by the oracle and "
            "by the policy."
        )
        st.line_chart(noisy, x="verify", y=["oracle_manual_share", "manual_share"])
        st.dataframe(noisy)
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
