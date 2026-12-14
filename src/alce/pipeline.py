"""Stage-by-stage pipeline CLI (PROJECT_PLAN §10.3): `python -m alce.pipeline <stage>` or `alce`.

Data layout under paths.data:
  manifests/manifest.parquet              inference store: no GT counts
  targets/ground_truth.parquet            target store: GT boxes (offline only)
  targets/targets.parquet                 operation / quality / cost targets
  yolo_dataset/                           detector_train + detector_val only
  predictions/<split>/part-*.parquet      frozen pre-labels
  features/<split>/part-*.parquet
  jev/jev_cache.jsonl
Models under paths.models (estimator/<variant>/, fusion/<variant>/, policy/locked_policy.json),
reports under paths.experiments.
"""

from __future__ import annotations

import dataclasses
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as parquet
import typer

from alce.configuration import (
    current_environment,
    environment_paths,
    list_configuration_names,
    load_configuration,
    read_environment_file,
    resolve_path,
)
from alce.data.schema import (
    ESTIMATOR_SPLITS,
    GROUND_TRUTH_SCHEMA,
    MANIFEST_SCHEMA,
    SPLIT_NAMES,
)

app = typer.Typer(help="ALCE pipeline: BDD100K pre-label quality, cost and routing.")


@app.callback()
def load_secrets_from_environment_file() -> None:
    """Every command sees TYPESAFE_API_KEY, HF_TOKEN and the CVAT settings of `.env`."""
    read_environment_file()


config_app = typer.Typer(help="Inspect configuration.")
app.add_typer(config_app, name="config")

ShardOption = Annotated[str, typer.Option(help="i/N: process the i-th of N slices of images")]
DeviceOption = Annotated[str, typer.Option(help="cuda device index, 'cpu' or 'cuda'")]
SendImageOption = Annotated[
    bool | None, typer.Option(help="send the image overlay to Jev (default: configs/jev.yaml)")
]
IncludeBaseScoresOption = Annotated[
    bool | None, typer.Option(help="show Jev the base estimate (default: configs/jev.yaml)")
]


# --- helpers -------------------------------------------------------------------------------------


def data_path(*parts: str) -> Path:
    return resolve_path("data").joinpath(*parts)


def model_path(*parts: str) -> Path:
    return resolve_path("models").joinpath(*parts)


def experiment_path(*parts: str) -> Path:
    return resolve_path("experiments").joinpath(*parts)


def read_table(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        raise typer.BadParameter(f"{path} is missing: run the earlier stage first")
    return parquet.read_table(path).to_pandas()


def write_table(frame: pd.DataFrame, path: Path, schema: pa.Schema | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
    temporary = path.with_suffix(".tmp")
    parquet.write_table(table, temporary)
    temporary.replace(path)


def write_json(value, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, default=_json_default), encoding="utf-8")


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def parse_shard(shard: str) -> tuple[int, int]:
    index, count = (int(value) for value in shard.split("/"))
    if not 1 <= index <= count:
        raise typer.BadParameter("shard must be i/N with 1 <= i <= N")
    return index, count


def shard_rows(frame: pd.DataFrame, shard: str) -> pd.DataFrame:
    index, count = parse_shard(shard)
    frame = frame.sort_values("image_id").reset_index(drop=True)
    return frame.iloc[index - 1 :: count]


def parse_splits(value: str) -> list[str]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    unknown = set(names) - set(SPLIT_NAMES)
    if unknown:
        raise typer.BadParameter(f"unknown splits {sorted(unknown)}; expected {SPLIT_NAMES}")
    return names


def load_manifest() -> pd.DataFrame:
    """Manifest with image paths moved to this environment's BDD image folders."""
    from alce.data.prepare import relocate_image_paths

    manifest = read_table(data_path("manifests", "manifest.parquet"))
    directories = {
        official_split: resolve_path(f"bdd_images_{official_split}")
        for official_split in manifest["official_split"].unique()
    }
    return relocate_image_paths(manifest, directories)


def load_predictions(split_name: str) -> pd.DataFrame:
    from alce.detectors.infer import read_parts

    return read_parts(data_path("predictions", split_name))


def aligned(features: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Rows of `other` in the order of features.image_id (1:1, all present)."""
    indexed = other.set_index("image_id")
    missing = set(features["image_id"]) - set(indexed.index)
    if missing:
        raise ValueError(f"{len(missing)} images lack rows, e.g. {sorted(missing)[:3]}")
    return indexed.loc[features["image_id"]].reset_index()


def stop(message: str) -> None:
    typer.echo(message, err=True)
    raise typer.Exit(1)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def compute_log_path() -> Path:
    return experiment_path("compute_log.jsonl")


def read_compute_log() -> list[dict]:
    path = compute_log_path()
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def log_compute(command: str, started_at: str, seconds: float, status: str) -> None:
    """One line per command run: wall time is part of the reported compute cost."""
    entry = {
        "command": command,
        "started_at": started_at,
        "seconds": round(seconds, 3),
        "status": status,
        "environment": current_environment(),
    }
    try:
        path = compute_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")
    except OSError:
        pass  # logging must never break a stage


def timed(command: str, function):
    """Wrap a command so its wall time and outcome go to compute_log.jsonl."""
    import functools
    import time

    @functools.wraps(function)
    def wrapper(*arguments, **keyword_arguments):
        started_at, start = now(), time.perf_counter()
        status = "error"
        try:
            result = function(*arguments, **keyword_arguments)
            status = "ok"
            return result
        except typer.Exit as exit_signal:
            status = "ok" if exit_signal.exit_code == 0 else "stopped"
            raise
        finally:
            log_compute(command, started_at, time.perf_counter() - start, status)

    return wrapper


# --- config --------------------------------------------------------------------------------------


@config_app.command("list")
def config_list() -> None:
    for name in list_configuration_names():
        typer.echo(name)


@config_app.command("show")
def config_show(name: str) -> None:
    typer.echo(json.dumps(load_configuration(name), indent=1, ensure_ascii=False))


@config_app.command("paths")
def config_paths() -> None:
    typer.echo(f"ALCE_ENV={current_environment()}")
    for key in environment_paths():
        path = resolve_path(key)
        typer.echo(f"{key:<20} {'ok ' if path.exists() else '-- '} {path}")


# --- 1. data -------------------------------------------------------------------------------------


@app.command()
def prepare(
    worker_count: int = 8,
    official_splits: Annotated[str, typer.Option(help="train,val")] = "train,val",
) -> None:
    """Inventory images + labels, clean GT, group / stratify and assign leakage-safe splits."""
    from alce.data.bdd_labels import load_bdd_labels
    from alce.data.prepare import build_manifest_and_ground_truth, ground_truth_count_per_image
    from alce.data.splits import (
        SplitParameters,
        assign_splits,
        split_assignment_sha256,
        summarize_splits,
    )

    names = [name.strip() for name in official_splits.split(",")]
    images = {name: load_bdd_labels(resolve_path(f"bdd_labels_{name}")) for name in names}
    directories = {name: resolve_path(f"bdd_images_{name}") for name in names}
    manifest, ground_truth, report = build_manifest_and_ground_truth(
        images, directories, worker_count=worker_count, show_progress=True
    )
    typer.echo(report.summary())
    allowed_missing = float(
        load_configuration("dataset").get("maximum_missing_image_fraction", 0.01)
    )
    if report.missing_fraction() > allowed_missing:
        stop(
            f"{report.missing_fraction():.1%} of labelled images have no file (allowed "
            f"{allowed_missing:.1%}): check the bdd_images_* folders before splitting"
        )
    parameters = SplitParameters.from_configuration()
    manifest = assign_splits(
        manifest, ground_truth_count_per_image(manifest, ground_truth).tolist(), parameters
    )
    checksum = split_assignment_sha256(manifest)
    if parameters.expected_split_sha256 and checksum != parameters.expected_split_sha256:
        stop(
            f"split sha256 {checksum} != frozen {parameters.expected_split_sha256} in "
            "configs/dataset.yaml: data or settings changed"
        )
    manifest = manifest[MANIFEST_SCHEMA.names]
    write_table(manifest, data_path("manifests", "manifest.parquet"), MANIFEST_SCHEMA)
    write_table(ground_truth, data_path("targets", "ground_truth.parquet"), GROUND_TRUTH_SCHEMA)
    summary = summarize_splits(manifest)
    data_path("manifests", "preparation_report.txt").write_text(
        report.summary() + "\n" + summary + "\n", encoding="utf-8"
    )
    typer.echo(summary)
    if not parameters.expected_split_sha256:
        typer.echo(f"freeze it: set splits.expected_split_sha256: {checksum} in dataset.yaml")


# --- 2. detector ---------------------------------------------------------------------------------


@app.command("export-yolo-dataset")
def export_yolo_dataset_command() -> None:
    """YOLO-format images/labels for detector_train / detector_val only."""
    from alce.detectors.train import export_yolo_dataset

    data_file = export_yolo_dataset(
        load_manifest(),
        read_table(data_path("targets", "ground_truth.parquet")),
        data_path("yolo_dataset"),
    )
    typer.echo(f"wrote {data_file}")


@app.command("train-detector")
def train_detector_command(
    device: DeviceOption = "0",
    resume_from: Annotated[Path | None, typer.Option(help="last.pt of an earlier run")] = None,
    time_limit_hours: Annotated[float | None, typer.Option(help="stop before this")] = None,
) -> None:
    """Fine-tune YOLO26s on detector_train; best checkpoint chosen on detector_val."""
    from alce.detectors.infer import verify_weight_checksum
    from alce.detectors.train import DetectorTrainingSettings, train_detector

    configuration = load_configuration("detector")
    pretrained = resolve_path("pretrained_weights") / configuration["pretrained_file"]
    verify_weight_checksum(pretrained, configuration["pretrained_sha256"])
    best = train_detector(
        pretrained,
        data_path("yolo_dataset", "data.yaml"),
        resolve_path("models"),
        DetectorTrainingSettings.from_configuration(),
        device=device,
        resume_from=resume_from,
        time_limit_hours=time_limit_hours,
    )
    typer.echo(f"best checkpoint: {best}")


@app.command("evaluate-detector")
def evaluate_detector_command(device: DeviceOption = "0") -> None:
    """detector_val mAP / recall per class and per candidate confidence threshold."""
    from alce.detectors.infer import detector_version_of
    from alce.detectors.train import evaluate_detector

    configuration = load_configuration("detector")
    weights = resolve_path("detector_weights")
    report = evaluate_detector(
        weights,
        data_path("yolo_dataset", "data.yaml"),
        configuration["confidence_thresholds_to_compare"],
        int(configuration["predict"]["image_size"]),
        device=device,
    )
    output = experiment_path("detector", detector_version_of(weights))
    output.mkdir(parents=True, exist_ok=True)
    report.to_csv(output / "detector_validation.csv", index=False)
    typer.echo(report.to_string(index=False))


@app.command("predict-detector")
def predict_detector_command(
    splits: str = ",".join(ESTIMATOR_SPLITS),
    shard: ShardOption = "1/1",
    device: DeviceOption = "0",
) -> None:
    """Frozen pre-labels for the estimator splits (resumable parts)."""
    from alce.detectors.infer import PredictionSettings, run_detector

    manifest = load_manifest()
    settings = PredictionSettings.from_configuration()
    shard_index, shard_count = parse_shard(shard)
    for split_name in parse_splits(splits):
        rows = shard_rows(manifest[manifest["split"] == split_name], shard)
        run_detector(
            resolve_path("detector_weights"),
            [Path(path) for path in rows["path"]],
            settings,
            data_path("predictions", split_name),
            device=device,
            part_prefix=f"shard{shard_index}of{shard_count}",
            show_progress=True,
        )
        typer.echo(f"{split_name}: {len(rows)} images predicted")


@app.command("predict-second-opinion")
def predict_second_opinion_command(
    splits: str = ",".join(ESTIMATOR_SPLITS),
    shard: ShardOption = "1/1",
    device: DeviceOption = "0",
    kind: Annotated[str, typer.Option(help="second (1280 px) | flip (mirrored image, TTA)")] = (
        "second"
    ),
) -> None:
    """The same detector as a second opinion (`second`: 1280 px; `flip`: mirrored image) ->
    resumable parts in data/predictions_<group>/<split>/ (features only, never a pre-label)."""
    from dataclasses import replace

    from alce.detectors.infer import PredictionSettings, run_detector
    from alce.features.second_opinion import OPINION_KINDS, SecondOpinionSettings

    if kind not in OPINION_KINDS:
        raise typer.BadParameter(f"kind must be one of {sorted(OPINION_KINDS)}")
    second = SecondOpinionSettings.from_configuration(kind)
    folder = f"predictions_{OPINION_KINDS[kind][2]}"
    settings = replace(
        PredictionSettings.from_configuration(),
        image_size=second.image_size,
        batch_size=second.batch_size,
        store_confidence_threshold=second.store_confidence_threshold,
        rows_per_part=second.rows_per_part,
    )
    manifest = load_manifest()
    shard_index, shard_count = parse_shard(shard)
    for split_name in parse_splits(splits):
        rows = shard_rows(manifest[manifest["split"] == split_name], shard)
        run_detector(
            resolve_path("detector_weights"),
            [Path(path) for path in rows["path"]],
            settings,
            data_path(folder, split_name),
            device=device,
            part_prefix=f"shard{shard_index}of{shard_count}",
            show_progress=True,
            horizontal_flip=second.horizontal_flip,
        )
        typer.echo(f"{split_name}: {len(rows)} images, {kind} opinion at {second.image_size} px")


@app.command("extract-second-opinion-features")
def extract_second_opinion_features_command(
    splits: str = ",".join(ESTIMATOR_SPLITS),
    kind: Annotated[str, typer.Option(help="second (1280 px) | flip (mirrored image, TTA)")] = (
        "second"
    ),
) -> None:
    """Second-opinion features (that run vs the 640 px pre-label) -> resumable parts in
    data/features_<group>/<split>/; merged into the split features when present."""
    from alce.detectors.infer import read_parts
    from alce.features.extract import extract_second_opinion_features
    from alce.features.second_opinion import OPINION_KINDS, SecondOpinionSettings

    if kind not in OPINION_KINDS:
        raise typer.BadParameter(f"kind must be one of {sorted(OPINION_KINDS)}")
    settings = SecondOpinionSettings.from_configuration(kind)
    suffix = OPINION_KINDS[kind][2]
    threshold = float(load_configuration("detector")["predict"]["prelabel_confidence_threshold"])
    manifest = load_manifest()
    for split_name in parse_splits(splits):
        image_ids = manifest.loc[manifest["split"] == split_name, "image_id"]
        extract_second_opinion_features(
            image_ids,
            load_predictions(split_name),
            read_parts(data_path(f"predictions_{suffix}", split_name)),
            threshold,
            settings,
            data_path(f"features_{suffix}", split_name),
            show_progress=True,
        )
        typer.echo(f"{split_name}: {kind} opinion features for {len(image_ids)} images")


# --- 3. targets ----------------------------------------------------------------------------------


@app.command("build-targets")
def build_targets_command(
    splits: str = ",".join(ESTIMATOR_SPLITS),
    minimum_iou: Annotated[float | None, typer.Option(help="sensitivity override")] = None,
    keep_iou: Annotated[float | None, typer.Option(help="sensitivity override")] = None,
    profile: Annotated[str | None, typer.Option(help="cost profile name")] = None,
    bad_definition: Annotated[
        str | None, typer.Option(help="any | severe; default from matching.yaml")
    ] = None,
    output_name: str = "targets.parquet",
) -> None:
    """Hungarian matching + taxonomy + quality + simulated costs for each image."""
    from dataclasses import replace

    from alce.data.schema import TARGETS_SCHEMA
    from alce.detectors.infer import prelabels_only
    from alce.matching.taxonomy import MatchingParameters, SevereErrorParameters
    from alce.simulator.cost import load_cost_profile
    from alce.simulator.targets import build_targets_table

    parameters = MatchingParameters.from_configuration()
    if minimum_iou is not None:
        parameters = replace(parameters, minimum_iou=minimum_iou)
    if keep_iou is not None:
        parameters = replace(parameters, keep_iou=keep_iou)
    severe_parameters = SevereErrorParameters.from_configuration()
    if bad_definition is not None:
        severe_parameters = replace(severe_parameters, bad_definition=bad_definition)
    cost_profile = load_cost_profile(profile)
    manifest = load_manifest()
    ground_truth = read_table(data_path("targets", "ground_truth.parquet"))
    tables = []
    for split_name in parse_splits(splits):
        image_ids = sorted(manifest.loc[manifest["split"] == split_name, "image_id"])
        predictions = prelabels_only(load_predictions(split_name))
        missing = set(image_ids) - set(predictions["image_id"])
        # images without any stored box simply have no rows: P is empty there
        tables.append(
            build_targets_table(
                image_ids, predictions, ground_truth, parameters, cost_profile, severe_parameters
            )
        )
        typer.echo(f"{split_name}: {len(image_ids)} images ({len(missing)} with no pre-label)")
    table = pa.concat_tables(tables)
    write_table(table.to_pandas(), data_path("targets", output_name), TARGETS_SCHEMA)
    frame = table.to_pandas()
    typer.echo(
        frame[["n_add", "n_delete", "n_resize", "n_relabel", "n_severe", "quality"]]
        .describe()
        .T.to_string()
    )
    typer.echo(
        f"bad ({severe_parameters.bad_definition}): {frame['bad'].mean():.1%} of images; "
        f"severe error: {frame['bad_severe'].mean():.1%}; "
        f"any error: {frame['bad_any'].mean():.1%}; "
        f"missed pedestrian / rider that matters: {frame['critical_miss'].mean():.1%}"
    )
    typer.echo("oracle routes: " + frame["oracle_route"].value_counts().to_json())


@app.command("build-controlled-sets")
def build_controlled_sets_command(
    split: str = "estimator_val",
    source: Annotated[
        str, typer.Option(help="prelabels (YOLO boxes of good images) | ground_truth")
    ] = "prelabels",
    images_per_set: Annotated[int | None, typer.Option(help="override the config")] = None,
    kinds: Annotated[str | None, typer.Option(help="comma list; default from config")] = None,
) -> None:
    """Retake test sets: good / bad images and progressively corrupted pre-labels (needs
    build-targets). Offline evaluation only; run on final_test once, with the locked protocol."""
    from dataclasses import replace

    from alce.detectors.infer import prelabels_only
    from alce.evaluation.controlled_sets import (
        SET_GOOD,
        SelectionParameters,
        build_corrupted_targets,
        select_controlled_images,
    )
    from alce.matching.taxonomy import MatchingParameters, SevereErrorParameters
    from alce.simulator.corruption import (
        CorruptionParameters,
        build_corrupted_predictions,
        variant_table,
    )
    from alce.simulator.cost import load_cost_profile

    (split,) = parse_splits(split)
    if source not in ("prelabels", "ground_truth"):
        stop("--source must be prelabels or ground_truth")
    configuration = load_configuration("controlled_sets")
    selection = SelectionParameters.from_configuration()
    if images_per_set is not None:
        selection = replace(selection, images_per_set=images_per_set)
    kind_names = (
        [name.strip() for name in kinds.split(",") if name.strip()]
        if kinds
        else list(configuration["corruption"]["kinds"])
    )
    levels = [float(level) for level in configuration["corruption"]["levels"]]
    targets = read_table(data_path("targets", "targets.parquet"))
    if "effort" not in targets.columns:
        stop("targets.parquet predates the effort index: run `alce build-targets` again")
    manifest = load_manifest()
    split_targets = targets[
        targets["image_id"].isin(manifest.loc[manifest["split"] == split, "image_id"])
    ]
    selected = select_controlled_images(split_targets, manifest, selection)
    ground_truth = read_table(data_path("targets", "ground_truth.parquet"))
    good = selected[selected["controlled_set"] == SET_GOOD]
    if source == "prelabels":
        boxes = prelabels_only(load_predictions(split))
    else:
        boxes = ground_truth.drop(columns=["confidence"], errors="ignore")
    boxes = boxes[boxes["image_id"].isin(good["image_id"])]
    corrupted = build_corrupted_predictions(
        boxes,
        good[["image_id", "width", "height"]],
        kind_names,
        levels,
        CorruptionParameters.from_configuration(),
        SevereErrorParameters.from_configuration(),
        default_confidence=float(configuration["corruption"]["ground_truth_confidence"]),
    )
    variants = variant_table(good["image_id"].tolist(), kind_names, levels)
    corrupted_targets = build_corrupted_targets(
        corrupted, variants, ground_truth, MatchingParameters.from_configuration(),
        load_cost_profile(),
    )  # fmt: skip
    output_directory = data_path("controlled", split)
    write_table(selected, output_directory / "controlled_images.parquet")
    write_table(corrupted, output_directory / f"corrupted_{source}.parquet")
    write_table(corrupted_targets, output_directory / f"corrupted_{source}_targets.parquet")
    typer.echo(selected.groupby("controlled_set")["effort_level"].value_counts().to_string())
    if corrupted_targets.empty:
        typer.echo("no good image to corrupt")
        return
    typer.echo(
        corrupted_targets.pivot_table(
            index="corruption_level", columns="corruption_kind", values="effort"
        )
        .round(3)
        .to_string()
    )


# --- 4. features ---------------------------------------------------------------------------------


@app.command("extract-features")
def extract_features_command(
    splits: str = ",".join(ESTIMATOR_SPLITS),
    shard: ShardOption = "1/1",
    with_dinov3: bool = True,
    device: DeviceOption = "cuda",
) -> None:
    """Handcrafted + DINOv3 global (+ dense) features, resumable parts."""
    from alce.features.extract import extract_features

    detector = load_configuration("detector")["predict"]
    dataset = load_configuration("dataset")
    dinov3_configuration = load_configuration("dinov3")
    runner, cache_key, batch_size = None, "", 16
    if with_dinov3:
        from alce.features.dinov3 import DinoRunner, DinoSettings

        settings = DinoSettings.from_configuration()
        runner = DinoRunner(settings, device=device)
        cache_key, batch_size = settings.cache_key, settings.batch_size
    manifest = load_manifest()
    shard_index, shard_count = parse_shard(shard)
    for split_name in parse_splits(splits):
        rows = shard_rows(manifest[manifest["split"] == split_name], shard)
        extract_features(
            rows,
            load_predictions(split_name),
            float(detector["prelabel_confidence_threshold"]),
            data_path("features", split_name, f"shard{shard_index}of{shard_count}"),
            rows_per_part=int(dinov3_configuration["rows_per_part"]),
            include_metadata=bool(dataset["use_metadata_features"]),
            dinov3_runner=runner,
            dinov3_cache_key=cache_key,
            dinov3_batch_size=batch_size,
            with_dense=bool(dinov3_configuration["dense"]["enabled"]),
            context_ring_patches=int(dinov3_configuration["dense"]["context_ring_patches"]),
            show_progress=True,
        )
        typer.echo(f"{split_name}: features for {len(rows)} images")


def load_split_features(split_name: str) -> pd.DataFrame:
    from alce.features.extract import read_features

    directory = data_path("features", split_name)
    shard_directories = sorted(path for path in directory.glob("shard*") if path.is_dir())
    frames = [read_features(path) for path in shard_directories] or [read_features(directory)]
    frame = pd.concat(frames, ignore_index=True).sort_values("image_id").reset_index(drop=True)
    if frame["image_id"].duplicated().any():
        raise ValueError(f"duplicated images across feature shards of {split_name}")
    context_path = data_path("features_context", f"{split_name}.parquet")
    has_context = any(str(column).startswith("prelabel_context__") for column in frame.columns)
    if not has_context and context_path.exists():
        # caches extracted before the prelabel_context group: columns from extract-context-features
        context = read_table(context_path)
        frame = frame.merge(context, on="image_id", how="left", validate="one_to_one")
    from alce.features.second_opinion import OPINION_KINDS

    for _, _, suffix in OPINION_KINDS.values():  # second / flip opinion groups, when extracted
        opinion = data_path(f"features_{suffix}", split_name)
        if opinion.is_dir() and any(opinion.glob("part-*.parquet")):
            extra = read_features(opinion).drop(columns=["feature_version"])
            if set(extra["image_id"]) != set(frame["image_id"]):
                raise ValueError(f"{suffix} features of {split_name} do not match its images")
            frame = frame.merge(extra, on="image_id", how="left", validate="one_to_one")
    return frame


@app.command("extract-context-features")
def extract_context_features_command(
    splits: str = "estimator_train,estimator_val,calibration,final_test",
) -> None:
    """prelabel_context columns (per-class and per-box summaries of the stored detections, no
    image reading) for feature caches extracted before that group existed. Same function as
    build_feature_frame, so offline and API columns match."""
    from alce.features.prelabel_context import build_prelabel_context_frame

    detector = load_configuration("detector")["predict"]
    manifest = load_manifest()
    for split_name in parse_splits(splits):
        rows = manifest[manifest["split"] == split_name].sort_values("image_id")
        frame = build_prelabel_context_frame(
            rows, load_predictions(split_name), float(detector["prelabel_confidence_threshold"])
        )
        output = data_path("features_context", f"{split_name}.parquet")
        write_table(frame, output)
        typer.echo(f"{split_name}: {len(frame)} images, {frame.shape[1] - 1} columns -> {output}")


# --- 5. estimators -------------------------------------------------------------------------------


def estimator_inputs(split_name: str, manifest: pd.DataFrame, targets: pd.DataFrame):
    features = load_split_features(split_name)
    expected = set(manifest.loc[manifest["split"] == split_name, "image_id"])
    if set(features["image_id"]) != expected:
        raise ValueError(f"features of {split_name} do not cover exactly its images")
    return features, aligned(features, targets), aligned(features, manifest)


def variant_settings(variant: str) -> tuple[str, tuple[str, ...]]:
    variants = load_configuration("estimator")["variants"]
    if variant not in variants:
        raise typer.BadParameter(f"unknown variant {variant}; have {sorted(variants)}")
    return variants[variant]["kind"], tuple(variants[variant]["feature_groups"])


def locked_effort_cuts() -> tuple[float, float] | None:
    """Effort decision cuts locked by tune-gate (None before tuning or without an effort head)."""
    path = model_path("policy", "locked_policy.json")
    if not path.exists():
        return None
    cuts = json.loads(path.read_text("utf-8")).get("effort_level_cuts")
    return (cuts["low_maximum"], cuts["medium_maximum"]) if cuts else None


def effort_metrics(
    targets: pd.DataFrame, predicted: pd.DataFrame, decision_cuts: tuple[float, float] | None = None
) -> dict:
    """Effort index E and its Low / Medium / High level (rows aligned). The predicted level uses
    p_critical_miss at the policy's safety threshold, never the observed critical miss."""
    from alce.evaluation.metrics import effort_level_metrics, regression_metrics
    from alce.simulator.effort import EffortParameters, predicted_effort_level

    threshold = float(load_configuration("routing")["accept"]["critical_miss_probability_maximum"])
    levels = predicted_effort_level(
        predicted["effort"], predicted["p_critical_miss"], EffortParameters.from_configuration(),
        threshold, decision_cuts,
    )  # fmt: skip
    return {
        "effort": regression_metrics(targets["effort"], predicted["effort"]),
        "effort_level": effort_level_metrics(targets["effort_level"], levels),
    }


@app.command("train-estimator")
def train_estimator_command(
    variants: Annotated[str, typer.Option(help="comma list; default all")] = "",
) -> None:
    """Fit on estimator_train (5-fold OOF + final model, early stopping on estimator_val);
    store frozen predictions for estimator_val, calibration and final_test."""
    from alce.data.splits import assert_no_leak
    from alce.estimators.base import LightGBMSettings
    from alce.estimators.estimator import (
        EFFORT_PROBABILITY_COLUMNS,
        ImageEstimator,
        has_effort_targets,
        out_of_fold_predictions,
    )
    from alce.evaluation.metrics import (
        classification_metrics,
        effort_level_metrics,
        regression_metrics,
    )
    from alce.simulator.cost import load_cost_profile

    settings = LightGBMSettings.from_configuration()
    profile = load_cost_profile()
    manifest = load_manifest()
    targets = read_table(data_path("targets", "targets.parquet"))
    if not has_effort_targets(targets):
        stop("targets.parquet has no effort / effort_level (schema < 3.1): run build-targets")
    train_features, train_targets, train_manifest = estimator_inputs(
        "estimator_train", manifest, targets
    )
    assert_no_leak(
        train_features["image_id"],
        manifest,
        forbidden_splits=("detector_train", "detector_val", "calibration", "final_test"),
    )
    val_features, val_targets, _ = estimator_inputs("estimator_val", manifest, targets)
    names = [name for name in variants.split(",") if name] or list(
        load_configuration("estimator")["variants"]
    )
    for variant in names:
        kind, groups = variant_settings(variant)
        available = {name.split("__", 1)[0] for name in train_features.columns}
        if not set(groups) <= available:
            typer.echo(f"skip {variant}: missing feature groups {sorted(set(groups) - available)}")
            continue
        typer.echo(f"{variant}: out-of-fold predictions ({settings.fold_count} folds)")
        out_of_fold = out_of_fold_predictions(
            kind, groups, settings, profile, train_features, train_targets,
            train_manifest["group_id"],
        )  # fmt: skip
        estimator = ImageEstimator(kind, groups, settings, profile).fit(
            train_features, train_targets, train_manifest["group_id"], val_features, val_targets
        )
        out_of_fold_targets = aligned(out_of_fold, train_targets)
        estimator.calibrate_bad_probability(out_of_fold["p_bad_raw"], out_of_fold_targets["bad"])
        estimator.calibrate_critical_miss_probability(
            out_of_fold["p_critical_miss_raw"], out_of_fold_targets["critical_miss"]
        )
        estimator.feature_version = str(train_features["feature_version"].iloc[0])
        directory = model_path("estimator", variant)
        estimator.save(directory / "estimator.pkl")
        write_table(out_of_fold, directory / "out_of_fold_estimator_train.parquet")
        for split_name in ("estimator_val", "calibration", "final_test"):
            features = load_split_features(split_name)
            write_table(
                estimator.predict(features), directory / f"predictions_{split_name}.parquet"
            )
        validation = aligned(read_table(directory / "predictions_estimator_val.parquet"), targets)
        predicted = read_table(directory / "predictions_estimator_val.parquet")
        metrics = {
            "proxy_corr": regression_metrics(
                validation["proxy_corr"], predicted["cost_correction"]
            ),
            "proxy_manual": regression_metrics(
                validation["proxy_manual"], predicted["cost_manual"]
            ),
            "quality": regression_metrics(validation["quality"], predicted["quality"]),
            "bad": classification_metrics(validation["bad"], predicted["p_bad"]),
            "critical_miss": classification_metrics(
                validation["critical_miss"], predicted["p_critical_miss"]
            ),
        }
        if kind == "operation":
            for name in ("add", "delete", "resize", "relabel"):
                metrics[f"n_{name}"] = regression_metrics(
                    validation[f"n_{name}"], predicted[f"expected_{name}"]
                )
        metrics["effort"] = regression_metrics(validation["effort"], predicted["effort"])
        metrics["effort_level"] = effort_level_metrics(
            validation["effort_level"],
            predicted["effort_level"],
            predicted[list(EFFORT_PROBABILITY_COLUMNS)],
        )
        metrics["effort_level_from_effort"] = effort_level_metrics(
            validation["effort_level"], predicted["effort_level_from_effort"]
        )
        write_json(
            {"variant": variant, "kind": kind, "groups": groups, "estimator_val": metrics},
            directory / "metrics.json",
        )
        typer.echo(json.dumps(metrics, indent=1, default=_json_default))


@app.command("retake-report")
def retake_report_command(
    variant: str = "B5_operation",
    split: Annotated[str, typer.Option(help="estimator_val while developing")] = "estimator_val",
    good_f1: float = 0.9,
    bad_f1: float = 0.4,
) -> None:
    """Retake checks of the effort index: good / bad AUROC and crowding of E against the old
    costs, predicted effort levels, and the seconds the tau_manual rule costs. Offline only."""
    from alce.estimators.estimator import ImageEstimator
    from alce.evaluation.retake_report import (
        crowding_at_fixed_damage,
        crowding_on_good_images,
        good_bad_separation,
        manual_rule_cost,
    )
    from alce.routing.policy import RoutingPolicy

    if split == "final_test":
        typer.echo("final_test: run once, with the locked protocol")
    targets = read_table(data_path("targets", "targets.parquet"))
    if "effort" not in targets:
        stop("targets.parquet predates the effort index: run `alce build-targets` again")
    split_ids = load_manifest().query("split == @split")["image_id"]
    split_targets = targets[targets["image_id"].isin(split_ids)].reset_index(drop=True)
    seed = int(load_configuration("estimator")["seed"])
    report = {
        "split": split,
        "variant": variant,
        "targets": {
            "level_shares": split_targets["effort_level"].value_counts(normalize=True).to_dict(),
            "good_bad_separation": good_bad_separation(split_targets, good_f1, bad_f1),
            "crowding": crowding_on_good_images(split_targets, good_f1, seed),
        },
    }
    controlled = data_path("controlled", split, "corrupted_ground_truth_targets.parquet")
    if controlled.exists():  # alce build-controlled-sets --source ground_truth
        report["crowding_at_fixed_damage"] = crowding_at_fixed_damage(read_table(controlled))
    directory = model_path("estimator", variant)
    predictions_path = directory / f"predictions_{split}.parquet"
    if predictions_path.exists():
        estimates = read_table(predictions_path)
        aligned_targets = aligned(estimates, targets)
        if estimates["effort"].notna().all():
            report["predicted"] = effort_metrics(aligned_targets, estimates)
            cuts = locked_effort_cuts()
            if cuts is not None:
                report["predicted_with_locked_cuts"] = {
                    "cuts": list(cuts),
                    **effort_metrics(aligned_targets, estimates, cuts),
                }
            estimator = ImageEstimator.load(directory / "estimator.pkl")
            accept = load_configuration("routing")["accept"]
            policy = RoutingPolicy.from_configuration(
                ood_threshold=estimator.preprocessor.ood_threshold(float(accept["ood_quantile"]))
            )
            report["manual_rule"] = manual_rule_cost(policy, estimates, aligned_targets)
            if "effort_low" in estimates and estimates["effort_low"].notna().all():
                from alce.estimators.uncertainty import grouped_interval_coverage

                report["effort_interval"] = {
                    "raw_quantiles": grouped_interval_coverage(
                        estimates["effort_low_raw"], estimates["effort_high_raw"],
                        aligned_targets["effort"], estimates["uncertainty_group"],
                    ),
                    "calibrated_per_group": grouped_interval_coverage(
                        estimates["effort_low"], estimates["effort_high"],
                        aligned_targets["effort"], estimates["uncertainty_group"],
                    ),
                }  # fmt: skip
                interval = getattr(estimator, "effort_interval", None)
                if interval is not None:  # one offset for every image, for comparison
                    report["effort_interval"]["calibrated_pooled"] = grouped_interval_coverage(
                        np.clip(estimates["effort_low_raw"] - interval.pooled_offset, 0, 1),
                        np.clip(estimates["effort_high_raw"] + interval.pooled_offset, 0, 1),
                        aligned_targets["effort"], estimates["uncertainty_group"],
                    )  # fmt: skip
        else:
            typer.echo(f"{variant} has no effort head: retrain it on the new targets")
    write_json(report, experiment_path(f"retake_report_{split}_{variant}.json"))
    typer.echo(json.dumps(report, indent=1, default=_json_default))


@app.command("controlled-set-report")
def controlled_set_report_command(
    splits: str = "estimator_val,calibration",
    variant: str = "B5c_context",
) -> None:
    """Retake good / bad sets pooled over splits (build-controlled-sets on each first): AUROC of
    old seconds, true and predicted E; level and route shares of the locked policy. Offline."""
    from alce.evaluation.retake_report import controlled_set_summary
    from alce.routing.decide import build_decisions, final_estimates
    from alce.routing.policy import locked_routing_policy
    from alce.simulator.effort import EffortParameters, predicted_effort_level

    split_names = parse_splits(splits)
    if "final_test" in split_names:
        stop("final_test: run once, with the locked protocol")
    locked = json.loads(model_path("policy", "locked_policy.json").read_text("utf-8"))
    policy = locked_routing_policy(locked)
    profile = str(load_configuration("cost_profiles")["default_profile"])
    critical_maximum = float(
        load_configuration("routing")["accept"]["critical_miss_probability_maximum"]
    )
    targets = read_table(data_path("targets", "targets.parquet"))
    frames = []
    for split_name in split_names:
        selected = read_table(data_path("controlled", split_name, "controlled_images.parquet"))
        estimates = read_table(
            model_path("estimator", variant, f"predictions_{split_name}.parquet")
        )
        estimates = estimates[estimates["image_id"].isin(selected["image_id"])].reset_index(
            drop=True
        )
        decisions = build_decisions(
            final_estimates(estimates, np.zeros(len(estimates), dtype=bool)),
            policy,
            variant,
            profile,
        )
        predicted = estimates[["image_id", "effort", "p_critical_miss"]].rename(
            columns={"effort": "effort_predicted"}
        )
        predicted["effort_level_predicted"] = predicted_effort_level(
            predicted["effort_predicted"],
            predicted["p_critical_miss"],
            EffortParameters.from_configuration(),
            critical_maximum,
            locked_effort_cuts(),
        )
        frames.append(
            selected[["image_id", "controlled_set"]]
            .assign(split=split_name)
            .merge(
                targets[["image_id", "proxy_corr", "effort", "effort_level", "oracle_route"]],
                on="image_id",
            )
            .merge(predicted, on="image_id")
            .merge(decisions[["image_id", "route"]], on="image_id")
        )
    rows = pd.concat(frames, ignore_index=True)
    report = {
        "variant": variant,
        "pooled": controlled_set_summary(rows),
        **{
            split_name: controlled_set_summary(group) for split_name, group in rows.groupby("split")
        },
    }
    write_table(rows, experiment_path("controlled_set_report.parquet"))
    write_json(report, experiment_path("controlled_set_report.json"))
    typer.echo(json.dumps(report, indent=1, default=_json_default))


@app.command("weak-detector-check")
def weak_detector_check_command(
    split: str = "estimator_val",
    weights: Annotated[str, typer.Option(help="COCO weights; default pretrained yolo26s.pt")] = "",
    device: DeviceOption = "cuda",
    limit: Annotated[int | None, typer.Option(help="images per controlled set")] = None,
) -> None:
    """Retake (proposal section 3): label the controlled good / bad images with a YOLO not
    fine-tuned on BDD (COCO classes mapped) and with the fine-tuned one, through the locked
    pipeline; compare E, true and predicted. Needs build-controlled-sets. Offline only."""
    from alce.detectors.infer import PredictionSettings, YoloDetector, prelabels_only
    from alce.evaluation.controlled_sets import build_corrupted_targets
    from alce.evaluation.weak_detector import (
        CocoMappedDetector,
        RecordingDetector,
        summarize_weak_detector,
    )
    from alce.matching.taxonomy import MatchingParameters
    from alce.service.inference import InferenceEngine, yolo_device_of
    from alce.simulator.cost import load_cost_profile
    from alce.simulator.effort import EffortParameters, predicted_effort_level

    (split,) = parse_splits(split)
    if split == "final_test":
        stop("final_test: run once, with the locked protocol")
    selected = read_table(data_path("controlled", split, "controlled_images.parquet"))
    if limit is not None:
        selected = selected.groupby("controlled_set", sort=False).head(limit)
    paths = load_manifest().set_index("image_id")["path"]
    weights_path = Path(weights) if weights else resolve_path("pretrained_weights") / "yolo26s.pt"
    settings = PredictionSettings.from_configuration()
    yolo_device = yolo_device_of(device)
    detectors = {
        "fine_tuned": RecordingDetector(
            YoloDetector(resolve_path("detector_weights"), settings, yolo_device)
        ),
        "coco_untuned": RecordingDetector(CocoMappedDetector(weights_path, settings, yolo_device)),
    }
    effort_parameters = EffortParameters.from_configuration()
    critical_maximum = float(
        load_configuration("routing")["accept"]["critical_miss_probability_maximum"]
    )
    cuts = locked_effort_cuts()
    rows, dinov3_runner = [], None
    for detector_name, detector in detectors.items():
        engine = InferenceEngine.from_artifacts(
            device=device, detector=detector, dinov3_runner=dinov3_runner, legacy=True
        )
        dinov3_runner = engine.dinov3_runner
        for position, image in enumerate(selected.itertuples(index=False), start=1):
            answer = engine.predict(Path(paths[image.image_id]), image.image_id)
            rows.append(
                {
                    "image_id": image.image_id,
                    "controlled_set": image.controlled_set,
                    "detector": detector_name,
                    "n_prelabels": answer["n_predictions"],
                    "effort_predicted": answer["effort_index"],
                    "p_bad": answer["p_bad"],
                    "p_critical_miss": answer["p_critical_miss"],
                    "route": answer["route"],
                }
            )
            if position % 50 == 0 or position == len(selected):
                typer.echo(f"{detector_name}: {position}/{len(selected)}")
    frame = pd.DataFrame(rows)
    frame["effort_level_predicted"] = predicted_effort_level(
        frame["effort_predicted"],
        frame["p_critical_miss"],
        effort_parameters,
        critical_maximum,
        cuts,
    )
    variants, boxes = [], []
    for detector_name, detector in detectors.items():
        prelabels = prelabels_only(pd.concat(detector.frames, ignore_index=True))
        boxes.append(prelabels.assign(variant_id=detector_name + "|" + prelabels["image_id"]))
        variants.append(
            pd.DataFrame(
                {
                    "variant_id": detector_name + "|" + selected["image_id"],
                    "image_id": selected["image_id"].to_numpy(),
                    "corruption_kind": detector_name,
                    "corruption_level": 0.0,
                }
            )
        )
    scored = build_corrupted_targets(
        pd.concat(boxes, ignore_index=True),
        pd.concat(variants, ignore_index=True),
        read_table(data_path("targets", "ground_truth.parquet")),
        MatchingParameters.from_configuration(),
        load_cost_profile(),
    )
    scored = scored.rename(
        columns={
            "corruption_kind": "detector",
            "effort": "effort_true",
            "effort_level": "effort_level_true",
        }
    )[["image_id", "detector", "effort_true", "effort_level_true", "bad", "critical_miss"]]
    frame = frame.merge(scored, on=["image_id", "detector"], validate="one_to_one")
    summary = {
        "split": split,
        "weights": str(weights_path),
        "effort_level_cuts": list(cuts) if cuts else None,
        "sets": summarize_weak_detector(frame, "fine_tuned", "coco_untuned"),
    }
    write_table(frame, experiment_path(f"weak_detector_{split}.parquet"))
    write_json(summary, experiment_path(f"weak_detector_{split}.json"))
    typer.echo(json.dumps(summary, indent=1, default=_json_default))


@app.command("build-vlm-judge-dataset")
def build_vlm_judge_dataset_command(
    splits: str = "estimator_train,estimator_val,calibration",
    corrupted_variants: Annotated[
        int | None,
        typer.Option(
            help="corrupted samples per image; default: config for estimator_train, 0 else"
        ),
    ] = None,
) -> None:
    """Prompts (image + shown boxes, never GT) and six-line targets for the fine-tuned VLM judge
    (retake proposal 2(c)). Train on estimator_train; score real pre-labels of the other splits."""
    from copy import deepcopy

    from alce.judges.vlm_judge_data import build_vlm_judge_samples

    configuration = load_configuration("vlm_judge")
    targets = read_table(data_path("targets", "targets.parquet"))
    if "effort" not in targets.columns:
        stop("targets.parquet predates the effort index: run `alce build-targets` again")
    ground_truth = read_table(data_path("targets", "ground_truth.parquet"))
    manifest = load_manifest()
    for split in parse_splits(splits):
        if split == "final_test":
            stop("the VLM judge never sees final_test")
        split_configuration = deepcopy(configuration)
        variants = corrupted_variants
        if variants is None and split != "estimator_train":
            variants = 0
        if variants is not None:
            split_configuration["dataset"]["corrupted_variants_per_image"] = int(variants)
        image_sizes = manifest.loc[manifest["split"] == split, ["image_id", "width", "height"]]
        image_sizes = image_sizes[image_sizes["image_id"].isin(targets["image_id"])]
        samples = build_vlm_judge_samples(
            split,
            load_predictions(split),
            ground_truth[ground_truth["image_id"].isin(image_sizes["image_id"])],
            targets[targets["image_id"].isin(image_sizes["image_id"])],
            image_sizes.reset_index(drop=True),
            split_configuration,
        )
        output_path = data_path("vlm_judge", split) / "samples.parquet"
        write_table(samples, output_path)
        typer.echo(
            f"{split}: {len(samples)} samples from {len(image_sizes)} images "
            f"(skipped, too many boxes: {samples.attrs.get('skipped_too_many_boxes', 0)}) "
            f"-> {output_path}"
        )
        if not samples.empty:
            typer.echo(samples.groupby("source")["effort_level"].value_counts().to_string())


def vision_judge_image_paths(samples: pd.DataFrame) -> dict[str, str]:
    manifest = load_manifest()
    paths = manifest.set_index("image_id")["path"].astype(str)
    missing = [image_id for image_id in samples["image_id"].unique() if image_id not in paths.index]
    if missing:
        stop(f"{len(missing)} images are not in the manifest, e.g. {missing[:3]}")
    paths = paths.loc[samples["image_id"].unique()]
    absent = [path for path in paths if not Path(path).exists()]
    if absent:
        stop(
            f"{len(absent)} image files are missing here, e.g. {absent[:2]}; set "
            "ALCE_PATH_BDD_IMAGES_TRAIN to the folder that holds them"
        )
    return paths.to_dict()


@app.command("train-vlm-judge")
def train_vlm_judge_command(
    run_name: str,
    device: str = "mps",
    repository: Annotated[str, typer.Option(help="empty = configs/vlm_judge.yaml")] = "",
    max_samples: Annotated[int | None, typer.Option(help="seeded estimator_train subset")] = None,
    epochs: float | None = None,
    learning_rate: float | None = None,
    load_in_4bit: Annotated[bool | None, typer.Option(help="QLoRA on a small CUDA card")] = None,
    batch_size: Annotated[int | None, typer.Option(help="samples per forward pass")] = None,
    gradient_accumulation: Annotated[
        int | None, typer.Option(help="forward passes per optimizer step")
    ] = None,
    gradient_checkpointing: Annotated[
        bool | None, typer.Option(help="off = faster, more memory")
    ] = None,
    workers: Annotated[
        str, typer.Option(help="local SGD: name:weight list, e.g. air:0.4,pro:0.4,zephyrus:0.2")
    ] = "",
    worker_name: Annotated[str, typer.Option(help="this machine's name in --workers")] = "",
    round_minutes: Annotated[float, typer.Option(help="training time between averages")] = 20.0,
    takeover: Annotated[
        str,
        typer.Option(
            help="train what other workers leave after the step they stop at "
            "(their stop_at_step file), e.g. air:1480,zephyrus:1040; --worker-name is a new name"
        ),
    ] = "",
    time_limit_hours: float | None = None,
    resume: Annotated[bool, typer.Option(help="continue from the saved adapter")] = False,
) -> None:
    """LoRA fine-tuning of the vision-language judge on estimator_train samples
    (build-vlm-judge-dataset). Adapter in models/vlm_judge/<run>/adapter. With --workers, this
    machine trains its share and averages weights with the others every --round-minutes
    (files in models/vlm_judge/<run>/sync; run merge-vlm-judge-rounds on the coordinator)."""
    from alce.judges.vlm_judge_model import (
        RoundSynchronizer,
        VisionJudgeSettings,
        fine_tune_vision_judge,
        parse_takeover,
        parse_worker_weights,
        remaining_shard_samples,
        select_training_samples,
        shard_samples,
    )

    configuration = load_configuration("vlm_judge")
    settings = VisionJudgeSettings.from_configuration(
        configuration,
        repository=repository or None,
        epochs=epochs,
        learning_rate=learning_rate,
        load_in_4bit=load_in_4bit,
        batch_size=batch_size,
        gradient_accumulation=gradient_accumulation,
        gradient_checkpointing=gradient_checkpointing,
    )
    maximum_samples = (
        max_samples if max_samples is not None else configuration["training"].get("maximum_samples")
    )
    samples = read_table(data_path("vlm_judge", "estimator_train", "samples.parquet"))
    samples = select_training_samples(samples, maximum_samples, settings.seed)
    run_directory = model_path("vlm_judge", run_name)
    output = run_directory
    synchronizer = None
    if workers:
        if not worker_name:
            stop("--worker-name is required with --workers")
        weights = parse_worker_weights(workers)
        if takeover:
            if worker_name in weights:
                stop("a takeover worker needs a new --worker-name (not one of --workers)")
            pieces, done_steps, share_steps = [], 0, 0
            for taken_worker, stop_step in parse_takeover(takeover).items():
                rest, share = remaining_shard_samples(
                    samples, weights, taken_worker, stop_step, settings
                )
                pieces.append(rest)
                done_steps += stop_step
                share_steps += math.ceil(share / settings.gradient_accumulation)
            samples = pd.concat(pieces, ignore_index=True)
            # continue the taken workers' learning-rate decay where they stopped
            remaining_steps = max(share_steps - done_steps, 1)
            settings = dataclasses.replace(
                settings,
                schedule_offset_steps=round(
                    math.ceil(len(samples) / settings.gradient_accumulation)
                    * done_steps
                    / remaining_steps
                ),
            )
            typer.echo(f"takeover of {takeover}: offset {settings.schedule_offset_steps} steps")
        else:
            samples = shard_samples(samples, weights, worker_name, settings.seed)
        output = run_directory / f"worker_{worker_name}"
        synchronizer = RoundSynchronizer(
            run_directory / "sync", worker_name, round_minutes, log=typer.echo
        )
    write_json(
        {
            "repository": settings.repository,
            "load_in_4bit": settings.load_in_4bit,
            "image_maximum_side": settings.image_maximum_side,
            "model_dtype": settings.model_dtype,
            "samples": len(samples),
            "workers": workers,
            "takeover": takeover,
        },
        output / "run.json",
    )
    typer.echo(
        f"{len(samples)} samples from {samples['image_id'].nunique()} images, "
        f"{settings.repository}, batch {settings.batch_size} x {settings.gradient_accumulation}"
        f" -> {output}"
    )
    state = fine_tune_vision_judge(
        samples,
        vision_judge_image_paths(samples),
        settings,
        output,
        device,
        None if time_limit_hours is None else time_limit_hours * 3600,
        log=typer.echo,
        resume=resume,
        synchronizer=synchronizer,
    )
    write_json(state, output / "training_summary.json")


@app.command("merge-vlm-judge-rounds")
def merge_vlm_judge_rounds_command(
    run_name: str,
    workers: Annotated[str, typer.Option(help="the same name:weight list as the workers")],
    template_worker: Annotated[
        str, typer.Option(help="worker whose adapter folder (config) is reused for the final one")
    ] = "air",
    straggler_minutes: Annotated[
        float,
        typer.Option(
            help="how long a round waits for a slow worker while others wait for the merge "
            "(a round where every arrival has finished waits for all workers)"
        ),
    ] = 15.0,
) -> None:
    """Coordinator of a multi-machine run: averages each round's worker weights (files must be
    brought into models/vlm_judge/<run>/sync by a transport loop), and at the end writes the
    averaged adapter to models/vlm_judge/<run>/adapter for score-vlm-judge."""
    import shutil

    from safetensors.torch import load_file, save_file

    from alce.judges.vlm_judge_model import (
        FINAL_MERGED_FILE,
        merge_rounds,
        parse_worker_weights,
    )

    run_directory = model_path("vlm_judge", run_name)
    sync_directory = run_directory / "sync"
    merge_rounds(
        sync_directory,
        list(parse_worker_weights(workers)),
        straggler_minutes=straggler_minutes,
        log=typer.echo,
    )
    template = run_directory / f"worker_{template_worker}"
    if not (template / "adapter" / "adapter_config.json").exists():
        stop(f"{template}/adapter has no adapter_config.json to reuse")
    final = run_directory / "adapter"
    shutil.rmtree(final, ignore_errors=True)
    final.mkdir(parents=True)
    shutil.copy(template / "adapter" / "adapter_config.json", final / "adapter_config.json")
    merged = load_file(str(sync_directory / FINAL_MERGED_FILE))
    save_file(merged, str(final / "adapter_model.safetensors"))
    write_json({"merged_from": workers, "step": "final"}, final / "training_state.json")
    shutil.copy(template / "run.json", run_directory / "run.json")
    typer.echo(f"final averaged adapter -> {final}")


@app.command("score-vlm-judge")
def score_vlm_judge_command(
    split: str = "estimator_val",
    run_name: Annotated[str, typer.Option(help="trained run; empty = zero-shot base model")] = "",
    repository: Annotated[str, typer.Option(help="zero-shot model; empty = config")] = "",
    device: str = "mps",
    shard: ShardOption = "1/1",
    limit: int | None = None,
    load_in_4bit: Annotated[
        bool | None, typer.Option(help="zero-shot on a small CUDA card")
    ] = None,
    time_limit_hours: float | None = None,
) -> None:
    """Judge scores (p_significant_error, p_person_missed, p_effort_*) for the real pre-labels of
    a split. Parts in models/vlm_judge/<run or base-...>/scores_<split>/; reruns continue."""
    from alce.judges.vlm_judge_model import VisionJudgeSettings, score_vision_judge

    (split,) = parse_splits(split)
    if split == "final_test":
        stop("the VLM judge never sees final_test")
    configuration = load_configuration("vlm_judge")
    adapter = None
    overrides = {"repository": repository or None, "load_in_4bit": load_in_4bit}
    if run_name:
        run_directory = model_path("vlm_judge", run_name)
        adapter = run_directory / "adapter"
        if not (adapter / "training_state.json").exists():
            stop(f"{adapter} has no trained adapter")
        # the model is scored as it was trained (same base, quantization and image size)
        trained = json.loads((run_directory / "run.json").read_text("utf-8"))
        overrides = {
            key: trained.get(key)
            for key in ("repository", "load_in_4bit", "image_maximum_side", "model_dtype")
        }
    settings = VisionJudgeSettings.from_configuration(configuration, **overrides)
    run_name = run_name or "base-" + settings.repository.split("/")[-1]
    samples = read_table(data_path("vlm_judge", split, "samples.parquet"))
    samples = shard_rows(samples[samples["source"] == "prelabel"], shard)
    if limit is not None:
        samples = samples.head(limit)
    written = score_vision_judge(
        samples,
        vision_judge_image_paths(samples),
        settings,
        model_path("vlm_judge", run_name, f"scores_{split}"),
        device,
        adapter_directory=adapter,
        part_size=int(configuration.get("scoring", {}).get("part_size", 100)),
        time_limit_seconds=None if time_limit_hours is None else time_limit_hours * 3600,
        log=typer.echo,
    )
    typer.echo(f"{written} images scored ({run_name}, {split}, shard {shard})")


@app.command("vlm-judge-report")
def vlm_judge_report_command(
    runs: Annotated[str, typer.Option(help="comma list of models/vlm_judge/<run> folders")],
    split: str = "estimator_val",
    variant: str = "",
    base_models: Annotated[
        str, typer.Option(help="folder holding estimator/<variant>; empty = the models path")
    ] = "",
    folds: int = 5,
    repeats: int = 20,
) -> None:
    """Judge runs side by side on the same images: raw metrics and stacking with the base
    estimator (base / judge / base + judge, paired gain). Offline; targets for scoring only."""
    from alce.evaluation.vlm_judge_report import vlm_judge_report
    from alce.judges.vlm_judge_model import read_vision_judge_scores

    (split,) = parse_splits(split)
    if split == "final_test":
        stop("final_test runs once with the locked protocol, not while developing")
    variant = variant or "B5c_context"
    run_names = [name.strip() for name in runs.split(",") if name.strip()]
    run_scores = {
        name: read_vision_judge_scores(model_path("vlm_judge", name, f"scores_{split}"))
        for name in run_names
    }
    for name, scores in run_scores.items():
        if scores.empty:
            stop(f"{name} has no scores for {split}: run score-vlm-judge first")
    report = vlm_judge_report(
        run_scores,
        read_table(
            (Path(base_models) if base_models else model_path())
            / "estimator"
            / variant
            / f"predictions_{split}.parquet"
        ),
        read_table(data_path("targets", "targets.parquet")),
        folds=folds,
        repeats=repeats,
    )
    report.update({"split": split, "variant": variant})
    output = experiment_path(f"vlm_judge_report_{split}.json")
    write_json(report, output)
    typer.echo(f"{report['images']} images in common, base model {variant} -> {output}")
    for name, result in report["runs"].items():
        raw = result["raw"]
        typer.echo(
            f"{name}: AUROC bad {raw['bad']['auroc']}, critical {raw['critical_miss']['auroc']}, "
            f"effort Spearman {raw['effort_spearman']:.3f}"
        )
        for metric, gain in result["stacking"]["gain_over_base"]["base_plus_openjev"].items():
            typer.echo(
                f"  gain {metric:24s} {gain['mean']:+.4f} [{gain['low']:+.4f}, {gain['high']:+.4f}]"
            )


@app.command("compare-variants")
def compare_variants_command(
    candidate: str = "B8_second_opinion",
    baseline: str = "B5_operation",
    rows: Annotated[
        str, typer.Option(help="out_of_fold (estimator_train, default) | estimator_val")
    ] = "out_of_fold",
    resamples: int = 1000,
) -> None:
    """Paired group-bootstrap comparison of two trained variants with the decision rule fixed
    in evaluation/variant_comparison.py. Never on final_test."""
    from alce.evaluation.variant_comparison import compare_variants

    if rows not in ("out_of_fold", "estimator_val"):
        raise typer.BadParameter("rows must be out_of_fold or estimator_val")
    file_name = (
        "out_of_fold_estimator_train.parquet"
        if rows == "out_of_fold"
        else "predictions_estimator_val.parquet"
    )
    first = read_table(model_path("estimator", baseline, file_name))
    second = read_table(model_path("estimator", candidate, file_name))
    if set(first["image_id"]) != set(second["image_id"]):
        stop(f"{baseline} and {candidate} predicted different images: train both again")
    first = first.sort_values("image_id").reset_index(drop=True)
    second = second.sort_values("image_id").reset_index(drop=True)
    targets = aligned(first, read_table(data_path("targets", "targets.parquet")))
    groups = aligned(first, load_manifest())["group_id"]
    result = compare_variants(
        targets, first, second, groups, resamples, int(load_configuration("estimator")["seed"])
    )
    result |= {"baseline_variant": baseline, "candidate_variant": candidate, "rows": rows}
    write_json(result, experiment_path(f"compare_{candidate}_vs_{baseline}_{rows}.json"))
    typer.echo(json.dumps(result, indent=1, default=_json_default))


# --- 6. Jev and fusion ---------------------------------------------------------------------------


def development_subset(
    manifest_rows: pd.DataFrame, out_of_fold: pd.DataFrame, count: int, seed: int
) -> list[str]:
    """Fixed before looking at any test result: stratified by time of day x predicted
    uncertainty tertile (OOF interval width), so easy and hard images are both present."""
    frame = manifest_rows[["image_id", "time_of_day"]].merge(
        out_of_fold[["image_id", "delta_low_raw", "delta_high_raw"]], on="image_id"
    )
    width = frame["delta_high_raw"] - frame["delta_low_raw"]
    frame["uncertainty"] = pd.qcut(width.rank(method="first"), 3, labels=False)
    frame["stratum"] = frame["time_of_day"] + "|" + frame["uncertainty"].astype(str)
    random_generator = np.random.default_rng(seed)
    share = min(1.0, count / len(frame))
    chosen = []
    for _, members in frame.sort_values("image_id").groupby("stratum"):
        take = int(round(share * len(members)))
        chosen += list(random_generator.choice(members["image_id"], size=take, replace=False))
    return sorted(chosen)[:count]


@app.command("collect-jev")
def collect_jev_command(
    split: str = "estimator_train",
    variant: str = "",
    selection: Annotated[str, typer.Option(help="development | gate | all")] = "development",
    limit: Annotated[int | None, typer.Option(help="call at most this many images")] = None,
    send_image: SendImageOption = None,
    include_base_scores: IncludeBaseScoresOption = None,
) -> None:
    """Call Jev on a fixed image selection; judgments cached in jev_cache.jsonl."""
    from dataclasses import replace as replace_fields

    from alce.detectors.infer import prelabels_only
    from alce.judges.cache import JudgmentCache
    from alce.judges.jev_adapter import JevClient, JevSettings

    variant = variant or load_configuration("estimator")["proposed_variant"]
    manifest = load_manifest()
    rows = manifest[manifest["split"] == split]
    directory = model_path("estimator", variant)
    if selection == "development":
        if split != "estimator_train":
            raise typer.BadParameter("development selection is drawn from estimator_train")
        fusion = load_configuration("estimator")["fusion"]
        out_of_fold = read_table(directory / "out_of_fold_estimator_train.parquet")
        image_ids = development_subset(
            rows, out_of_fold, int(fusion["development_image_count"]),
            int(load_configuration("estimator")["seed"]),
        )  # fmt: skip
    elif selection == "gate":
        from alce.routing.gate import RuleGate

        locked = json.loads(model_path("policy", "locked_policy.json").read_text("utf-8"))
        estimates = read_table(directory / f"predictions_{split}.parquet")
        mask = RuleGate(**locked["gate"]).select(estimates)
        image_ids = sorted(estimates.loc[mask, "image_id"])
    elif selection == "all":
        image_ids = sorted(rows["image_id"])
    else:
        raise typer.BadParameter("selection must be development, gate or all")
    if limit is not None:
        image_ids = image_ids[:limit]
    base = read_table(
        directory
        / (
            "out_of_fold_estimator_train.parquet"
            if split == "estimator_train"
            else f"predictions_{split}.parquet"
        )
    ).set_index("image_id")
    predictions = prelabels_only(load_predictions(split))
    boxes_by_image = dict(tuple(predictions.groupby("image_id", sort=False)))
    send, include, setting_name = jev_setting(send_image, include_base_scores)
    settings = replace_fields(
        JevSettings.from_configuration(), send_image=send, include_base_scores=include
    )
    typer.echo(f"Jev setting {setting_name}: {len(image_ids)} images")
    client = JevClient(settings, JudgmentCache(data_path("jev", "jev_cache.jsonl")))
    by_image = rows.set_index("image_id")
    status_counts: dict[str, int] = {}
    for position, image_id in enumerate(image_ids, start=1):
        boxes = boxes_by_image.get(image_id, predictions.iloc[0:0])
        base_scores = {
            "quality": round(float(base.at[image_id, "quality"]), 3),
            "p_bad": round(float(base.at[image_id, "p_bad"]), 3),
        }
        record = client.evaluate(
            image_id,
            Path(by_image.at[image_id, "path"]),
            by_image.at[image_id, "sha256"],
            boxes[["x1", "y1", "x2", "y2"]].to_numpy().tolist(),
            boxes["class_id"].tolist(),
            boxes["confidence"].tolist(),
            base_scores,
        )
        status_counts[record["status"]] = status_counts.get(record["status"], 0) + 1
        if position % 50 == 0 or position == len(image_ids):
            typer.echo(f"{position}/{len(image_ids)} {status_counts}")


OPENJEV_CLAIM_MODES = {"all", "missing"}


def openjev_judgment_file_name(split: str, claims: str) -> str:
    """collect-openjev output file: the box + overlay pilot keeps its original name."""
    return f"openjev_{split}.jsonl" if claims == "all" else f"openjev_{split}_{claims}.jsonl"


@app.command("collect-openjev")
def collect_openjev_command(
    split: Annotated[str, typer.Option(help="estimator_val for the zero-shot pilot")] = (
        "estimator_val"
    ),
    limit: Annotated[int | None, typer.Option(help="default: pilot_image_count")] = None,
    device: str = "cuda",
    claims: Annotated[
        str, typer.Option(help="all (box crops + overlay) | missing (overlay claims only)")
    ] = "all",
    time_limit_hours: Annotated[
        float | None, typer.Option(help="stop cleanly after this long (rerun to resume)")
    ] = None,
    groups: Annotated[
        str, typer.Option(help="comma list of openjev.yaml class_groups to claim; default all")
    ] = "",
    reverse: Annotated[
        bool, typer.Option(help="score from the end of the list (second worker on one split)")
    ] = False,
) -> None:
    """Score the pre-label with the open openjev NLI judge (GPU). Only the image and the
    pre-label reach the model. Resumable: images already in the output file are skipped.
    `--claims missing` scores only the three whole-image "every <group> is boxed" claims,
    about ten times faster, into its own file."""
    import time

    from PIL import Image

    from alce.detectors.infer import prelabels_only
    from alce.evaluation.openjev_pilot import pilot_image_selection
    from alce.judges.openjev_features import OpenJevSettings, judge_image
    from alce.judges.openjev_scorer import TransformersOpenJevScorer

    if split == "final_test":
        stop("openjev is a pilot: do not run it on final_test")
    if claims not in OPENJEV_CLAIM_MODES:
        stop(f"--claims must be one of {sorted(OPENJEV_CLAIM_MODES)}")
    settings = OpenJevSettings.from_configuration()
    if groups:
        chosen = [name.strip() for name in groups.split(",") if name.strip()]
        unknown = sorted(set(chosen) - set(settings.class_groups))
        if unknown:
            stop(f"unknown class groups {unknown}; known: {sorted(settings.class_groups)}")
        settings = dataclasses.replace(
            settings, class_groups={name: settings.class_groups[name] for name in chosen}
        )
    manifest = load_manifest()
    rows = manifest[manifest["split"] == split].set_index("image_id")
    image_ids = pilot_image_selection(
        rows.index,
        limit or settings.pilot_image_count,
        int(load_configuration("estimator")["seed"]),
    )
    output = data_path("openjev", openjev_judgment_file_name(split, claims))
    output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if output.exists():
        done = {json.loads(line)["image_id"] for line in output.read_text("utf-8").splitlines()}
    remaining = [image_id for image_id in image_ids if image_id not in done]
    if reverse:
        remaining.reverse()
    typer.echo(f"openjev {settings.subfolder}: {len(remaining)} of {len(image_ids)} images left")
    if not remaining:
        return
    scorer = TransformersOpenJevScorer(
        settings.repository,
        settings.subfolder,
        settings.image_processor,
        settings.premise_template,
        settings.maximum_length,
        device=device,
        batch_size=settings.batch_size,
    )
    predictions = prelabels_only(load_predictions(split))
    boxes_by_image = dict(tuple(predictions.groupby("image_id", sort=False)))
    run_started = time.perf_counter()
    with output.open("a", encoding="utf-8") as handle:
        for position, image_id in enumerate(remaining, start=1):
            if time_limit_hours is not None and (
                time.perf_counter() - run_started > time_limit_hours * 3600
            ):
                typer.echo(f"time limit reached after {position - 1} images: rerun to resume")
                break
            boxes = boxes_by_image.get(image_id, predictions.iloc[0:0])
            started = time.perf_counter()
            record = {"image_id": image_id, "subfolder": settings.subfolder}
            try:
                with Image.open(rows.at[image_id, "path"]) as image:
                    record.update(
                        judge_image(
                            image.convert("RGB"),
                            boxes[["x1", "y1", "x2", "y2"]].to_numpy().tolist(),
                            boxes["class_id"].tolist(),
                            scorer,
                            settings,
                            score_boxes=claims == "all",
                        )
                    )
                record["status"] = "ok"
            except (OSError, ValueError, RuntimeError) as error:
                record.update(status="error", error=f"{type(error).__name__}: {error}")
            record["seconds"] = round(time.perf_counter() - started, 3)
            handle.write(json.dumps(record, default=_json_default) + "\n")
            handle.flush()
            if position % 20 == 0 or position == len(remaining):
                typer.echo(f"{position}/{len(remaining)}")


def openjev_image_scores(judgments: pd.DataFrame) -> pd.DataFrame:
    """openjev image judgments (one row per image) as decision scores: every probability-like
    `openjev__*` feature (contradiction / entailment / share) becomes an
    `openjev_decision__p_*` column, so stacking and build-openjev-decision-variant use it."""
    from alce.judges.decision_dataset import DECISION_PROBABILITY_PREFIX

    successful = judgments[judgments["status"] == "ok"].drop_duplicates("image_id", keep="last")
    columns = [
        column
        for column in successful.columns
        if column.startswith("openjev__")
        and any(word in column for word in ("contradiction", "entailment", "share"))
    ]
    if not columns:
        raise ValueError("no openjev probability features in the judgments")
    scores = successful[["image_id", *columns]].rename(
        columns={
            column: DECISION_PROBABILITY_PREFIX + column[len("openjev__") :] for column in columns
        }
    )
    return scores.reset_index(drop=True)


@app.command("import-openjev-judgments")
def import_openjev_judgments_command(
    run_name: str,
    split: str = "estimator_val",
    claims: Annotated[str, typer.Option(help="all | missing: which collect-openjev file")] = (
        "missing"
    ),
) -> None:
    """Turn collect-openjev image judgments into decision scores of run RUN_NAME
    (models/openjev_decision/<run>/predictions_<split>.parquet) for openjev-decision-stacking
    and build-openjev-decision-variant. Images without a judgment get the column median."""
    if claims not in OPENJEV_CLAIM_MODES:
        stop(f"--claims must be one of {sorted(OPENJEV_CLAIM_MODES)}")
    if split == "final_test":
        stop("openjev is not run on final_test")
    path = data_path("openjev", openjev_judgment_file_name(split, claims))
    if not path.exists():
        stop(f"{path} is missing: download it from the Kaggle output")
    records = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    scores = openjev_image_scores(pd.DataFrame(records))
    image_ids = load_manifest().query("split == @split")["image_id"]
    missing_count = int((~image_ids.isin(scores["image_id"])).sum())
    scores = pd.DataFrame({"image_id": image_ids.to_numpy()}).merge(
        scores, on="image_id", how="left"
    )
    score_columns = [column for column in scores.columns if column != "image_id"]
    scores[score_columns] = scores[score_columns].fillna(scores[score_columns].median())
    output = model_path("openjev_decision", run_name, f"predictions_{split}.parquet")
    output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(output, index=False)
    typer.echo(
        f"{len(scores)} images ({missing_count} without a judgment, median-filled), "
        f"{len(score_columns)} scores -> {output}"
    )


@app.command("openjev-pilot-report")
def openjev_pilot_report_command(
    split: str = "estimator_val",
    variant: str = "",
    claims: Annotated[str, typer.Option(help="all | missing: which collect-openjev file")] = (
        "all"
    ),
) -> None:
    """Does openjev carry signal the base model lacks? AUROC for bad images and Spearman with
    E, missed objects and the base model's E residual. Offline (GT targets for scoring only)."""
    from alce.evaluation.openjev_pilot import openjev_signal

    variant = variant or load_configuration("estimator")["proposed_variant"]
    if claims not in OPENJEV_CLAIM_MODES:
        stop(f"--claims must be one of {sorted(OPENJEV_CLAIM_MODES)}")
    path = data_path("openjev", openjev_judgment_file_name(split, claims))
    if not path.exists():
        stop(f"{path} is missing: run `alce collect-openjev --split {split} --claims {claims}`")
    records = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    judgments = pd.DataFrame(records)
    successful = judgments[judgments["status"] == "ok"].drop_duplicates("image_id", keep="last")
    targets = read_table(data_path("targets", "targets.parquet"))
    predictions_path = model_path("estimator", variant, f"predictions_{split}.parquet")
    base = read_table(predictions_path) if predictions_path.exists() else None
    report = openjev_signal(successful, targets, base)
    report.update(
        split=split,
        variant=variant,
        errors=int((judgments["status"] != "ok").sum()),
        median_seconds_per_image=float(successful["seconds"].median()) if len(successful) else None,
    )
    suffix = "" if claims == "all" else f"_{claims}"
    write_json(report, experiment_path(f"openjev_pilot_{split}{suffix}.json"))
    typer.echo(json.dumps(report, indent=1, default=_json_default))


STATE_CARD_VERSIONS = ("v1", "v2", "v3")


def base_predictions_for_cards(split: str, variant: str) -> pd.DataFrame:
    """Base-model predictions written into v3 "second checker" cards: out-of-fold on
    estimator_train (the LLM never sees in-sample predictions), frozen predictions elsewhere."""
    file_name = (
        "out_of_fold_estimator_train.parquet"
        if split == "estimator_train"
        else f"predictions_{split}.parquet"
    )
    path = model_path("estimator", variant, file_name)
    if not path.exists():
        stop(f"{path} is missing: run `alce train-estimator` first")
    return read_table(path)


def openjev_decision_pairs(
    split: str,
    max_images: int | None,
    seed: int,
    card_version: str = "v1",
    with_base_predictions: bool = False,
    variant: str = "",
) -> pd.DataFrame:
    """Decision pairs of a split (state card premise; labels from targets for training and
    offline scoring only). A fixed random image subset when `max_images` is given. v3 cards add
    the least confident boxes and uncovered candidates (from stored detections) and, with
    `with_base_predictions`, the base model's p_bad / p_critical_miss / effort."""
    from alce.evaluation.openjev_pilot import pilot_image_selection
    from alce.judges.decision_dataset import build_base_texts, build_box_texts, decision_pairs

    if card_version not in STATE_CARD_VERSIONS:
        stop(f"--card-version must be one of {list(STATE_CARD_VERSIONS)}")
    if with_base_predictions and card_version != "v3":
        stop("--with-base-predictions needs --card-version v3")
    features = load_split_features(split)
    if max_images is not None:
        keep = set(pilot_image_selection(features["image_id"], max_images, seed))
        features = features[features["image_id"].isin(keep)]
    targets = read_table(data_path("targets", "targets.parquet"))
    if card_version != "v3":
        return decision_pairs(features, targets, state_card_version=card_version).reset_index(
            drop=True
        )
    detector = load_configuration("detector")["predict"]
    manifest = load_manifest()
    sizes = manifest.loc[manifest["split"] == split, ["image_id", "width", "height"]]
    card_lengths = load_configuration("openjev_decision").get("state_card_v3", {})
    box_texts = build_box_texts(
        features["image_id"].tolist(),
        load_predictions(split),
        sizes,
        float(detector["prelabel_confidence_threshold"]),
        maximum_boxes=int(card_lengths.get("maximum_boxes", 12)),
        maximum_candidates=int(card_lengths.get("maximum_candidates", 6)),
    )
    base_texts = None
    if with_base_predictions:
        variant = variant or load_configuration("estimator")["proposed_variant"]
        base = base_predictions_for_cards(split, variant)
        base_texts = build_base_texts(base[base["image_id"].isin(set(features["image_id"]))])
    return decision_pairs(
        features,
        targets,
        state_card_version="v3",
        box_texts=box_texts,
        base_texts=base_texts,
    ).reset_index(drop=True)


@app.command("train-openjev-decision")
def train_openjev_decision_command(
    checkpoint: Annotated[str, typer.Option(help="subfolder of the openjev repository")] = (
        "qwen3.5-0.8b-nli-v2s-long"
    ),
    run_name: str = "",
    device: str = "mps",
    max_images: Annotated[int | None, typer.Option(help="estimator_train subset")] = None,
    epochs: float | None = None,
    learning_rate: float | None = None,
    time_limit_hours: float | None = None,
    resume: Annotated[bool, typer.Option(help="continue from the saved adapter")] = False,
    card_version: Annotated[str, typer.Option(help="v1 | v2 | v3; empty = config")] = "",
    with_base_predictions: Annotated[
        bool, typer.Option(help="v3: add the base model's out-of-fold predictions to the card")
    ] = False,
    variant: Annotated[str, typer.Option(help="base model for --with-base-predictions")] = "",
) -> None:
    """LoRA fine-tuning of openjev as a Jev-style decision scorer (D-LLM) on estimator_train
    state cards. Adapter in models/openjev_decision/<run>/adapter."""
    from alce.judges.decision_training import DecisionTrainingSettings, fine_tune

    configuration = load_configuration("openjev_decision")
    settings = DecisionTrainingSettings.from_configuration(
        configuration, checkpoint, epochs=epochs, learning_rate=learning_rate
    )
    card_version = card_version or str(configuration.get("state_card_version", "v1"))
    pairs = openjev_decision_pairs(
        "estimator_train",
        max_images,
        settings.seed,
        card_version,
        with_base_predictions,
        variant,
    )
    run_name = run_name or f"{checkpoint}-lora"
    output = model_path("openjev_decision", run_name)
    write_json(
        {
            "card_version": card_version,
            "with_base_predictions": with_base_predictions,
            "variant": variant,
        },
        output / "card_settings.json",
    )
    typer.echo(f"{len(pairs)} pairs from {pairs['image_id'].nunique()} images -> {output}")
    state = fine_tune(
        pairs,
        settings,
        output,
        device,
        None if time_limit_hours is None else time_limit_hours * 3600,
        log=typer.echo,
        resume=resume,
    )
    write_json(state, output / "training_summary.json")


@app.command("predict-openjev-decision")
def predict_openjev_decision_command(
    split: str = "estimator_val",
    checkpoint: str = "qwen3.5-0.8b-nli-v2s-long",
    run_name: Annotated[str, typer.Option(help="trained run; empty = zero-shot")] = "",
    device: str = "mps",
    max_images: int | None = None,
    batch_size: int = 32,
    card_version: Annotated[str, typer.Option(help="empty = the run's card_settings.json")] = "",
    with_base_predictions: Annotated[
        bool | None, typer.Option(help="empty = the run's card_settings.json")
    ] = None,
    variant: str = "",
) -> None:
    """Entailment probability of every decision hypothesis per image (no targets are read
    for scoring; the pairs helper reads them only to build labels, which are dropped)."""
    import time

    from alce.judges.decision_dataset import decision_probabilities_frame
    from alce.judges.decision_training import DecisionModel, DecisionTrainingSettings

    if split == "final_test":
        stop("final_test runs once with the locked protocol, not while developing")
    configuration = load_configuration("openjev_decision")
    settings = DecisionTrainingSettings.from_configuration(configuration, checkpoint)
    adapter = model_path("openjev_decision", run_name, "adapter") if run_name else None
    card_settings_path = model_path("openjev_decision", run_name, "card_settings.json")
    card_settings = (
        json.loads(card_settings_path.read_text("utf-8"))
        if run_name and card_settings_path.exists()
        else {}
    )
    card_version = card_version or str(
        card_settings.get("card_version", configuration.get("state_card_version", "v1"))
    )
    if with_base_predictions is None:
        with_base_predictions = bool(card_settings.get("with_base_predictions", False))
    variant = variant or str(card_settings.get("variant", ""))
    pairs = openjev_decision_pairs(
        split, max_images, settings.seed, card_version, with_base_predictions, variant
    )
    scorer = DecisionModel(settings, device, adapter_directory=adapter)
    started = time.perf_counter()
    probabilities = scorer.probabilities(
        pairs["premise"].tolist(), pairs["hypothesis"].tolist(), batch_size=batch_size
    )
    seconds = time.perf_counter() - started
    frame = decision_probabilities_frame(
        pairs["image_id"].tolist(), pairs["hypothesis_name"].tolist(), probabilities[:, 1]
    )
    name = run_name or f"{checkpoint}-zero-shot"
    write_table(frame, model_path("openjev_decision", name, f"predictions_{split}.parquet"))
    typer.echo(
        f"{len(frame)} images, {len(pairs)} pairs in {seconds / 60:.1f} min "
        f"({len(pairs) / seconds:.1f} pairs/s) -> {name}"
    )


@app.command("openjev-decision-stacking")
def openjev_decision_stacking_command(
    run_name: str,
    split: str = "estimator_val",
    variant: str = "",
    folds: int = 5,
    repeats: int = 20,
) -> None:
    """Does openjev add to the base model? Repeated K-fold stacking inside one split
    (base / openjev / base + openjev). Offline (targets for scoring only)."""
    from alce.evaluation.openjev_decision import decision_stacking

    if split == "final_test":
        stop("final_test runs once with the locked protocol, not while developing")
    variant = variant or load_configuration("estimator")["proposed_variant"]
    report = decision_stacking(
        read_table(model_path("openjev_decision", run_name, f"predictions_{split}.parquet")),
        read_table(model_path("estimator", variant, f"predictions_{split}.parquet")),
        read_table(data_path("targets", "targets.parquet")),
        folds=folds,
        repeats=repeats,
    )
    report.update({"run_name": run_name, "split": split, "variant": variant})
    write_json(report, experiment_path(f"openjev_decision_stacking_{run_name}_{split}.json"))
    typer.echo(f"{report['images']} images, {folds} folds x {repeats} repeats")
    for name, metrics in report["feature_sets"].items():
        typer.echo(
            f"{name:18s} "
            + "  ".join(f"{metric} {value['mean']:.3f}" for metric, value in metrics.items())
        )
    for metric, gain in report["gain_over_base"]["base_plus_openjev"].items():
        typer.echo(
            f"gain {metric:24s} {gain['mean']:+.4f} [{gain['low']:+.4f}, {gain['high']:+.4f}]"
            f" positive {gain['share_positive']:.2f}"
        )


def with_decision_override(predictions: pd.DataFrame, override: pd.DataFrame) -> pd.DataFrame:
    """Base predictions restricted to the override's images, with its decision columns."""
    columns = [column for column in override.columns if column != "image_id"]
    kept = predictions.drop(columns=columns).merge(override, on="image_id", how="inner")
    return kept.loc[:, list(predictions.columns)]


@app.command("build-openjev-decision-variant")
def build_openjev_decision_variant_command(
    run_name: str,
    name: Annotated[str, typer.Option(help="estimator variant to write")] = "D_LLM",
    feature_set: Annotated[
        str, typer.Option(help="openjev | base_plus_openjev | base (control)")
    ] = "openjev",
    variant: str = "",
) -> None:
    """D-LLM as an estimator variant: the base variant's predictions with the decision columns
    replaced by heads on openjev scores (fitted out-of-fold on estimator_val, applied to
    calibration), so tune-gate / calibrate / evaluate run on it unchanged. Use a separate
    ALCE_PATH_MODELS so the locked policy of the base model is not overwritten."""
    import shutil

    from alce.evaluation.openjev_decision import decision_variant_predictions
    from alce.simulator.effort import EffortParameters

    variant = variant or load_configuration("estimator")["proposed_variant"]
    splits = ("estimator_val", "calibration")
    base = {
        s: read_table(model_path("estimator", variant, f"predictions_{s}.parquet")) for s in splits
    }
    scores = {
        s: read_table(model_path("openjev_decision", run_name, f"predictions_{s}.parquet"))
        for s in splits
    }
    parameters = EffortParameters.from_configuration()
    result = decision_variant_predictions(
        base,
        scores,
        read_table(data_path("targets", "targets.parquet")),
        feature_set=feature_set,
        low_maximum=parameters.low_maximum,
        medium_maximum=parameters.medium_maximum,
    )
    from alce.evaluation.openjev_decision import DECISION_VARIANT_REPLACED_COLUMNS

    model_path("estimator", name).mkdir(parents=True, exist_ok=True)
    for file_name in ("estimator.pkl", "metrics.json"):
        source = model_path("estimator", variant, file_name)
        if source.exists():
            shutil.copyfile(source, model_path("estimator", name, file_name))
    write_json(
        {"base_variant": variant, "run_name": run_name, "feature_set": feature_set},
        model_path("estimator", name, "decision_variant.json"),
    )
    for split, frame in result.items():
        write_table(frame, model_path("estimator", name, f"predictions_{split}.parquet"))
        write_table(
            frame.loc[:, ["image_id", *DECISION_VARIANT_REPLACED_COLUMNS]],
            model_path("estimator", name, f"decision_override_{split}.parquet"),
        )
        typer.echo(f"{split}: {len(frame)} images -> estimator/{name}")


@app.command("openjev-decision-report")
def openjev_decision_report_command(
    run_name: str,
    split: str = "estimator_val",
    variant: str = "",
) -> None:
    """D-LLM (openjev decision scores) against D-GBM (LightGBM) on the same images.
    Offline (targets for scoring only)."""
    from alce.evaluation.metrics import classification_metrics, effort_level_metrics
    from alce.judges.decision_dataset import DECISION_PROBABILITY_PREFIX

    variant = variant or load_configuration("estimator")["proposed_variant"]
    scores = read_table(model_path("openjev_decision", run_name, f"predictions_{split}.parquet"))
    targets = read_table(data_path("targets", "targets.parquet"))
    base = read_table(model_path("estimator", variant, f"predictions_{split}.parquet"))
    frame = scores.merge(targets, on="image_id").merge(
        base[["image_id", "p_bad", "p_critical_miss", "effort", "effort_level"]].rename(
            columns=lambda name: name if name == "image_id" else f"base_{name}"
        ),
        on="image_id",
    )
    column = lambda name: DECISION_PROBABILITY_PREFIX + name  # noqa: E731
    levels = np.array(["Low", "Medium", "High"])
    level_scores = frame[[column("effort_low"), column("effort_medium"), column("effort_high")]]
    predicted_levels = levels[level_scores.to_numpy().argmax(axis=1)]
    observed_bad = frame["bad"].astype(int)
    report = {
        "run": run_name,
        "split": split,
        "images": int(len(frame)),
        "openjev": {
            "bad": classification_metrics(observed_bad, 1 - frame[column("acceptable")]),
            "critical_miss": classification_metrics(
                frame["critical_miss"].astype(int), frame[column("missed_person")]
            ),
            "effort_level": effort_level_metrics(frame["effort_level"], predicted_levels),
        },
        "lightgbm": {
            "bad": classification_metrics(observed_bad, frame["base_p_bad"]),
            "critical_miss": classification_metrics(
                frame["critical_miss"].astype(int), frame["base_p_critical_miss"]
            ),
            "effort_level": effort_level_metrics(frame["effort_level"], frame["base_effort_level"]),
        },
    }
    write_json(report, experiment_path(f"openjev_decision_{run_name}_{split}.json"))
    for model_name in ("openjev", "lightgbm"):
        part = report[model_name]
        typer.echo(
            f"{model_name:9s} bad AUROC {part['bad']['auroc']:.3f}  "
            f"critical_miss AUROC {part['critical_miss']['auroc']:.3f}  "
            f"effort QWK {part['effort_level']['quadratic_kappa']:.3f}"
        )


def jev_setting(
    send_image: bool | None = None, include_base_scores: bool | None = None
) -> tuple[bool, bool, str]:
    """(send_image, include_base_scores, setting name); unset flags come from configs/jev.yaml."""
    from alce.judges.cache import jev_setting_name

    configuration = load_configuration("jev")
    send = bool(configuration["send_image"]) if send_image is None else send_image
    include = (
        bool(configuration["include_base_scores"])
        if include_base_scores is None
        else include_base_scores
    )
    return send, include, jev_setting_name(send, include)


def jev_flags_of(setting_name: str | None) -> tuple[bool | None, bool | None]:
    """Inverse of jev_setting_name; None = the configured setting."""
    if setting_name is None:
        return None, None
    input_kind, scores = setting_name.split("_")
    return input_kind == "image", scores == "scores"


def fusion_directory(variant: str, setting_name: str | None = None) -> Path:
    """The configured Jev setting drives the system; other settings are ablations."""
    default_name = jev_setting()[2]
    if setting_name is None or setting_name == default_name:
        return model_path("fusion", variant)
    return model_path("fusion", variant, "ablations", setting_name)


def jev_records() -> list[dict]:
    from alce.judges.cache import read_records

    return read_records(data_path("jev", "jev_cache.jsonl"))


def load_judgments(
    image_ids, send_image: bool | None = None, include_base_scores: bool | None = None
) -> pd.DataFrame:
    """Latest successful judgment per image for one Jev input setting (any image otherwise
    gets status 'missing')."""
    from alce.judges.cache import latest_judgments_by_image
    from alce.judges.questions import JUDGMENT_FIELDS

    send, include, _ = jev_setting(send_image, include_base_scores)
    model = load_configuration("jev")["model"]
    records = latest_judgments_by_image(jev_records(), model, send, include)
    rows = []
    for image_id in image_ids:
        record = records.get(image_id, {"status": "missing", "normalized_judgments": {}})
        judgments = record.get("normalized_judgments") or {}
        rows.append(
            {
                "image_id": image_id,
                "status": record["status"],
                **{name: judgments.get(name) for name in JUDGMENT_FIELDS},
            }
        )
    return pd.DataFrame(rows)


@app.command("train-fusion")
def train_fusion_command(
    variant: str = "",
    send_image: SendImageOption = None,
    include_base_scores: IncludeBaseScoresOption = None,
) -> None:
    """Fusion of base OOF outputs + Jev judgments on the development subset; frozen fused
    predictions for every image of val / calibration / test that has a successful judgment."""
    from alce.estimators.base import LightGBMSettings
    from alce.estimators.estimator import ImageEstimator
    from alce.estimators.fusion import fusion_input
    from alce.simulator.cost import load_cost_profile

    variant = variant or load_configuration("estimator")["proposed_variant"]
    fusion_settings = load_configuration("estimator")["fusion"]
    _, groups = variant_settings(variant)
    manifest = load_manifest()
    targets = read_table(data_path("targets", "targets.parquet"))
    features = load_split_features("estimator_train")
    out_of_fold = read_table(
        model_path("estimator", variant, "out_of_fold_estimator_train.parquet")
    )
    send, include, setting_name = jev_setting(send_image, include_base_scores)
    judgments = load_judgments(features["image_id"], send, include)
    frame = fusion_input(features, out_of_fold, judgments)
    if len(frame) < int(fusion_settings["minimum_successful_judgments"]):
        stop(f"only {len(frame)} successful judgments: fusion not trained (base system stands)")
    frame_targets = aligned(frame, targets)
    group_ids = aligned(frame, manifest)["group_id"]
    fusion = ImageEstimator(
        "operation", (*groups, "base", "jev"), LightGBMSettings.from_configuration(),
        load_cost_profile(),
    ).fit(frame, frame_targets, group_ids)  # fmt: skip
    directory = fusion_directory(variant, setting_name)
    fusion.save(directory / "fusion.pkl")
    for split_name in ("estimator_val", "calibration", "final_test"):
        split_features = load_split_features(split_name)
        base = read_table(model_path("estimator", variant, f"predictions_{split_name}.parquet"))
        split_judgments = load_judgments(split_features["image_id"], send, include)
        split_frame = fusion_input(split_features, base, split_judgments)
        fused = fusion.predict(split_frame) if len(split_frame) else pd.DataFrame()
        write_table(fused, directory / f"fused_{split_name}.parquet")
        typer.echo(f"{split_name}: fused {len(fused)} images")
    typer.echo(f"fusion ({setting_name}) trained on {len(frame)} development images")


# --- 7. gate, policy, calibration ----------------------------------------------------------------


def combined_estimates(
    variant: str, split_name: str, gate=None, setting_name: str | None = None
) -> pd.DataFrame:
    """Base estimates, fused where the gate selects an image and its Jev call succeeded."""
    from alce.routing.decide import final_estimates

    base = read_table(model_path("estimator", variant, f"predictions_{split_name}.parquet"))
    fused_path = fusion_directory(variant, setting_name) / f"fused_{split_name}.parquet"
    if gate is None or not fused_path.exists():
        return final_estimates(base, np.zeros(len(base), dtype=bool))
    send, include = jev_flags_of(setting_name)
    judgments = load_judgments(base["image_id"], send, include).set_index("image_id")["status"]
    called = gate.select(base)
    fused = read_table(fused_path)
    return final_estimates(base, called, judgments, fused if len(fused) else None)


def tune_effort_cuts(variant: str, split: str, targets: pd.DataFrame) -> dict | None:
    """Decision cuts of the predicted effort levels on validation (None: no effort head)."""
    from alce.simulator.effort import EffortParameters, tune_effort_level_cuts

    estimates = read_table(model_path("estimator", variant, f"predictions_{split}.parquet"))
    if "effort" not in estimates or estimates["effort"].isna().any() or "effort" not in targets:
        return None
    routing = load_configuration("routing")
    return tune_effort_level_cuts(
        aligned(estimates, targets)["effort_level"],
        estimates["effort"],
        estimates["p_critical_miss"],
        EffortParameters.from_configuration(),
        float(routing["accept"]["critical_miss_probability_maximum"]),
        routing["tuning"]["effort_low_cut_grid"],
        routing["tuning"]["effort_medium_cut_grid"],
    )


@app.command("tune-gate")
def tune_gate_command(variant: str = "", split: str = "estimator_val") -> None:
    """Choose policy thresholds (and the gate call rate when fusion exists) on validation by
    total simulated cost under the quality constraint; lock them in locked_policy.json."""
    from itertools import product

    from alce.estimators.estimator import ImageEstimator
    from alce.evaluation.metrics import policy_outcome
    from alce.evaluation.policy_replay import meets_quality_constraint
    from alce.routing.gate import RuleGate
    from alce.routing.policy import RoutingPolicy, accept_guarantee_options, optional_limit
    from alce.simulator.cost import load_quick_review

    if split != "estimator_val":
        raise typer.BadParameter("the gate and thresholds are tuned on estimator_val only")
    variant = variant or load_configuration("estimator")["proposed_variant"]
    routing = load_configuration("routing")
    tuning, accept = routing["tuning"], routing["accept"]
    estimator = ImageEstimator.load(model_path("estimator", variant, "estimator.pkl"))
    ood_policy = estimator.preprocessor.ood_threshold(float(accept["ood_quantile"]))
    ood_gate = estimator.preprocessor.ood_threshold(float(routing["gate"]["ood_quantile"]))
    targets = read_table(data_path("targets", "targets.parquet"))
    has_fusion = model_path("fusion", variant, f"fused_{split}.parquet").exists()
    call_rates = tuning["maximum_call_rate_grid"] if has_fusion else [0.0]
    guarantee = accept_guarantee_options(accept, load_quick_review().catch_rate)  # as calibrate
    base_policy = RoutingPolicy.from_configuration(ood_threshold=ood_policy)
    effort_cuts = tune_effort_cuts(variant, split, targets)
    if effort_cuts is not None and accept.get("effort_maximum") is not None:
        # ACCEPT only for a predicted Low level (accept.effort_maximum null = rule off)
        base_policy = base_policy.with_changes(effort_accept_maximum=effort_cuts["low_maximum"])
    best = None
    for call_rate in call_rates:
        gate = RuleGate.from_configuration(ood_threshold=ood_gate)
        gate = RuleGate(**{**gate.to_dict(), "maximum_call_rate": float(call_rate)})
        estimates = combined_estimates(variant, split, gate if has_fusion else None)
        split_targets = aligned(estimates, targets)
        call_cost = float(tuning["call_cost_seconds"]) * estimates["called_jev"].sum()
        for quality_minimum, bad_maximum, operations_maximum, margin in product(
            tuning["quality_minimum_grid"],
            tuning["bad_probability_maximum_grid"],
            tuning["expected_operations_maximum_grid"],
            tuning["correction_margin_grid"],
        ):
            policy = base_policy.with_changes(
                quality_minimum=float(quality_minimum),
                bad_probability_maximum=float(bad_maximum),
                expected_operations_maximum=optional_limit(operations_maximum),
                correction_margin=float(margin),
            )
            routes = policy.decide(estimates)["route"].to_numpy(object)
            if not meets_quality_constraint(routes, split_targets, **guarantee):
                continue
            total = policy_outcome(routes, split_targets)["total_cost"] + call_cost
            if best is None or total < best["total_cost"]:
                best = {
                    "total_cost": total,
                    "policy": policy.to_dict(),
                    "gate": gate.to_dict(),
                    "fusion_enabled": has_fusion,
                    "call_rate": float(estimates["called_jev"].mean()),
                }
    if best is None:
        stop("no setting meets the quality constraint on validation")
    locked = {"variant": variant, "locked_at": now(), "tuned_on": split, **best}
    if effort_cuts is not None:
        locked["effort_level_cuts"] = effort_cuts
    write_json(locked, model_path("policy", "locked_policy.json"))
    typer.echo(json.dumps(locked, indent=1, default=_json_default))


def calibrated_effort_interval(base: pd.DataFrame, observed_effort, features, coverage: float):
    """Group-conditional CQR of E on the calibration rows (groups from features, never GT)."""
    from alce.estimators.uncertainty import (
        effort_interval_configuration,
        fit_group_conformal_interval,
        groups_from_features,
    )

    settings = effort_interval_configuration()
    features = aligned(base, features)
    groups = groups_from_features(
        features, settings["dark_brightness_maximum"], settings["sparse_prelabel_maximum"]
    )
    return fit_group_conformal_interval(
        base["effort_low_raw"], base["effort_high_raw"], observed_effort, groups, coverage,
        settings["minimum_group_size"], settings["dark_brightness_maximum"],
        settings["sparse_prelabel_maximum"],
    )  # fmt: skip


@app.command()
def calibrate(variant: str = "", split: str = "calibration") -> None:
    """After locking: CQR interval of Delta on the calibration split, and the one-sided false
    acceptance bound of the locked policy; ACCEPT is switched off if the bound is too high."""
    from alce.estimators.estimator import ImageEstimator
    from alce.estimators.uncertainty import fit_conformal_interval
    from alce.routing.gate import RuleGate
    from alce.routing.policy import RoutingPolicy, accept_guarantee_options, accept_risk_check
    from alce.simulator.cost import load_quick_review

    if split != "calibration":
        raise typer.BadParameter("calibration uses the calibration split only")
    locked_path = model_path("policy", "locked_policy.json")
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    variant = variant or locked["variant"]
    targets = read_table(data_path("targets", "targets.parquet"))
    estimator_path = model_path("estimator", variant, "estimator.pkl")
    estimator = ImageEstimator.load(estimator_path)
    base = read_table(model_path("estimator", variant, f"predictions_{split}.parquet"))
    observed = aligned(base, targets)["proxy_delta"]
    coverage = estimator.settings.interval_coverage
    estimator.delta_interval = fit_conformal_interval(
        base["delta_low_raw"], base["delta_high_raw"], observed, coverage
    )
    has_effort_interval = "effort_low_raw" in base and base["effort_low_raw"].notna().all()
    if has_effort_interval:
        estimator.effort_interval = calibrated_effort_interval(
            base, aligned(base, targets)["effort"], load_split_features(split), coverage
        )
    estimator.save(estimator_path)
    # refresh stored predictions so they carry the calibrated interval
    decision_variant = model_path("estimator", variant, "decision_variant.json").exists()
    for split_name in ("estimator_val", "calibration", "final_test"):
        override = model_path("estimator", variant, f"decision_override_{split_name}.parquet")
        if decision_variant and not override.exists():
            continue  # a D-LLM variant has no scores on this split
        refreshed = estimator.predict(load_split_features(split_name))
        if decision_variant:
            refreshed = with_decision_override(refreshed, read_table(override))
        write_table(
            refreshed, model_path("estimator", variant, f"predictions_{split_name}.parquet")
        )
    accept = load_configuration("routing")["accept"]
    policy = RoutingPolicy(**locked["policy"])  # tuned thresholds, ACCEPT not yet restricted

    def check_rows(estimates: pd.DataFrame, rows: np.ndarray) -> dict:
        routes = policy.decide(estimates[rows].reset_index(drop=True))["route"]
        return accept_risk_check(
            routes,
            aligned(estimates[rows], targets)["bad"],
            **accept_guarantee_options(accept, load_quick_review().catch_rate),
        ) | {"image_count": int(rows.sum())}

    # base model on every image: what the API and every failed / skipped Jev call use
    base_estimates = combined_estimates(variant, split, None)
    checks = {"base": check_rows(base_estimates, np.ones(len(base_estimates), dtype=bool))}
    if locked.get("fusion_enabled"):
        # fused estimates only where the gate called Jev and the call succeeded
        estimates = combined_estimates(variant, split, RuleGate(**locked["gate"]))
        fused = estimates["fused"].to_numpy(bool)
        checks["fused"] = check_rows(estimates, fused) | {
            "called_count": int(estimates["called_jev"].sum()),
            "jev_status_counts": estimates.loc[estimates["called_jev"], "jev_status"]
            .value_counts()
            .to_dict(),
        }
    else:
        checks["fused"] = {"accept_kept": False, "reason": "fusion not enabled"}
    locked["accept_checks"] = checks
    locked.pop("accept_check", None)
    locked["delta_interval"] = estimator.delta_interval.to_dict()
    if getattr(estimator, "effort_interval", None) is not None:
        locked["effort_interval"] = estimator.effort_interval.to_dict()
    locked["calibrated_at"] = now()
    write_json(locked, locked_path)
    typer.echo(json.dumps({"delta_interval": locked["delta_interval"], **checks}, indent=1))


# --- 8. evaluation -------------------------------------------------------------------------------


@app.command()
def evaluate(split: str = "final_test", resamples: int = 2000) -> None:
    """Run the locked protocol once on the test split: baselines, estimators, Jev, oracle."""
    from alce.data.schema import ROUTE_ACCEPT, ROUTE_CORRECTION, ROUTE_MANUAL
    from alce.estimators.uncertainty import interval_coverage_and_width
    from alce.evaluation.bootstrap import (
        paired_bootstrap_mean_difference,
        paired_bootstrap_saving_percent,
    )
    from alce.evaluation.metrics import (
        classification_metrics,
        correction_manual_regret_by_predicted_gap,
        per_image_route_costs,
        regression_metrics,
        subgroup_table,
    )
    from alce.evaluation.policy_replay import (
        CountConfidenceRegression,
        add_gap_closed,
        add_savings,
        constant_routes,
        evaluate_routes,
        tune_class_calibrated_baseline,
        tune_confidence_baseline,
    )
    from alce.routing.gate import RuleGate
    from alce.routing.policy import locked_routing_policy

    locked = json.loads(model_path("policy", "locked_policy.json").read_text(encoding="utf-8"))
    accept = load_configuration("routing")["accept"]
    from alce.routing.policy import accept_guarantee_options
    from alce.simulator.cost import load_quick_review

    guarantee = accept_guarantee_options(accept, load_quick_review().catch_rate)
    limit, level = guarantee["limit"], guarantee["confidence_level"]
    minimum = guarantee["minimum_accepted"]
    guarantee_kind = {key: guarantee[key] for key in ("guarantee", "catch_rate")}
    manifest = load_manifest()
    targets = read_table(data_path("targets", "targets.parquet"))
    features = load_split_features(split)
    split_targets = aligned(features, targets)
    split_manifest = aligned(features, manifest)
    count = len(features)
    rows, routes_by_method = [], {}

    def record(name: str, routes, call_rate: float = 0.0):
        routes_by_method[name] = np.asarray(routes, dtype=object)
        rows.append(
            evaluate_routes(
                name, routes, split_targets, limit, level, call_rate, minimum, **guarantee_kind
            )
        )

    record("B0_always_manual", constant_routes(ROUTE_MANUAL, count))
    record("B1_always_correction", constant_routes(ROUTE_CORRECTION, count))
    record("B1a_always_accept", constant_routes(ROUTE_ACCEPT, count))
    val_features = load_split_features("estimator_val")
    val_targets = aligned(val_features, targets)
    b2 = tune_confidence_baseline(
        val_features, val_targets, [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], limit, level, minimum,
        **guarantee_kind,
    )  # fmt: skip
    record("B2_confidence_threshold", b2.routes(features))
    class_baseline = fit_class_calibrated_baseline()
    class_scores = {
        split_name: class_baseline.image_scores(
            prelabels_of(split_name), load_split_features(split_name)["image_id"]
        )
        for split_name in dict.fromkeys(("estimator_val", "calibration", split))
    }
    class_baseline = tune_class_calibrated_baseline(
        class_baseline, class_scores["estimator_val"], val_targets, limit, level, minimum,
        **guarantee_kind,
    )  # fmt: skip
    record("B2b_class_calibrated_confidence", class_baseline.routes(class_scores[split]))
    train_features = load_split_features("estimator_train")
    b3 = CountConfidenceRegression().fit(train_features, aligned(train_features, targets))
    record("B3_count_confidence_regression", b3.routes(features))

    policy = locked_routing_policy(locked)
    estimate_metrics = {}
    for variant in evaluated_variants(locked["variant"]):
        path = model_path("estimator", variant, f"predictions_{split}.parquet")
        if not path.exists():
            continue
        estimates = aligned(features, read_table(path))
        record(variant, policy.decide(estimates)["route"])
        estimate_metrics[variant] = {
            "proxy_corr": regression_metrics(
                split_targets["proxy_corr"], estimates["cost_correction"]
            ),
            "proxy_delta": regression_metrics(split_targets["proxy_delta"], estimates["delta"]),
            "quality": regression_metrics(split_targets["quality"], estimates["quality"]),
            "bad": classification_metrics(split_targets["bad"], estimates["p_bad"]),
            "critical_miss": classification_metrics(
                split_targets["critical_miss"], estimates["p_critical_miss"]
            ),
            "delta_interval": interval_coverage_and_width(
                estimates["delta_low"], estimates["delta_high"], split_targets["proxy_delta"]
            ),
        }
        if variant == locked["variant"]:
            record(
                "B1b_binary_correction_manual",
                policy.with_changes(accept_enabled=False).decide(estimates)["route"],
            )
    variant = locked["variant"]
    if locked.get("fusion_enabled"):
        judgments = load_judgments(features["image_id"])
        ok = judgments["status"].to_numpy() == "ok"
        route_columns = ["p_route_accept", "p_route_correction", "p_route_manual"]
        direct = np.where(
            ok,
            np.array([ROUTE_ACCEPT, ROUTE_CORRECTION, ROUTE_MANUAL], dtype=object)[
                np.nan_to_num(judgments[route_columns].to_numpy(np.float64), nan=-1).argmax(1)
            ],
            ROUTE_MANUAL,
        )
        record("B8_jev_direct_decision", direct, call_rate=float(ok.mean()))
        full_gate = RuleGate(**{**locked["gate"], "maximum_call_rate": 1.0})
        full = aligned(features, combined_estimates(variant, split, full_gate))
        record("B9_fusion_full_call", policy.decide(full)["route"], float(full["fused"].mean()))
        adaptive = aligned(features, combined_estimates(variant, split, RuleGate(**locked["gate"])))
        record(
            "B10_adaptive_fusion",
            policy.decide(adaptive)["route"],
            float(adaptive["called_jev"].mean()),
        )
        ablations = model_path("fusion", variant, "ablations")
        for setting_directory in sorted(ablations.glob("*")) if ablations.exists() else []:
            if not (setting_directory / f"fused_{split}.parquet").exists():
                continue
            ablated = aligned(
                features,
                combined_estimates(variant, split, full_gate, setting_directory.name),
            )
            record(
                f"B9_fusion_full_call__{setting_directory.name}",
                policy.decide(ablated)["route"],
                float(ablated["fused"].mean()),
            )
    record("B11_oracle", split_targets["oracle_route"].to_numpy(object))

    results = add_gap_closed(add_savings(pd.DataFrame(rows)))
    # CORRECTION vs MANUAL near a tie, on validation (where a margin may be chosen) and on test
    bin_edges = load_configuration("routing")["near_tie_bin_edges"]
    near_tie_tables = []
    for table_split in dict.fromkeys(("estimator_val", split)):
        table_features = features if table_split == split else load_split_features(table_split)
        table_targets = aligned(table_features, targets)
        gate = RuleGate(**locked["gate"]) if locked.get("fusion_enabled") else None
        table_estimates = aligned(table_features, combined_estimates(variant, table_split, gate))
        near_tie_tables.append(
            correction_manual_regret_by_predicted_gap(
                policy.decide(table_estimates)["route"],
                table_targets,
                table_estimates["delta"],
                bin_edges,
            ).assign(split=table_split, method=variant if gate is None else "B10_adaptive_fusion")
        )
    output = experiment_path(split)
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "policy_results.csv", index=False)
    near_tie = pd.concat(near_tie_tables, ignore_index=True)
    near_tie.to_csv(output / "correction_manual_near_tie.csv", index=False)
    risk_coverage = write_risk_coverage(
        locked, split, features, split_targets, targets, accept, output,
        extra_scores={
            split_name: {"B2b_class_calibrated_confidence": scores["risk"].to_numpy(np.float64)}
            for split_name, scores in class_scores.items()
        },
    )  # fmt: skip

    review_priority = write_review_priority(
        locked, split, features, split_targets, split_manifest["group_id"],
        class_scores[split]["risk"].to_numpy(np.float64), output, resamples,
    )  # fmt: skip

    # primary comparison declared up front: B10 vs B7 (or the best available pair)
    comparisons = {}
    group_ids = split_manifest["group_id"]
    candidates = [
        ("B10_adaptive_fusion", variant),
        (variant, "B6_dinov3_global"),
        (variant, "B1_always_correction"),
        (variant, "B2b_class_calibrated_confidence"),
    ]
    for first, second in candidates:
        if first in routes_by_method and second in routes_by_method and first != second:
            first_costs = per_image_route_costs(routes_by_method[first], split_targets)
            second_costs = per_image_route_costs(routes_by_method[second], split_targets)
            comparisons[f"{first}_vs_{second}"] = {
                "cost_per_image_difference": paired_bootstrap_mean_difference(
                    first_costs, second_costs, group_ids, resamples
                ),
                "saving_percent_vs_second": paired_bootstrap_saving_percent(
                    first_costs, second_costs, group_ids, resamples
                ),
            }
    subgroup_frame = split_manifest[["image_id", "time_of_day", "weather", "scene"]].copy()
    subgroup_frame["density_quartile"] = pd.qcut(
        split_targets["n_gt"].rank(method="first"), 4, labels=["q1", "q2", "q3", "q4"]
    ).astype(str)
    main_method = "B10_adaptive_fusion" if "B10_adaptive_fusion" in routes_by_method else variant
    if main_method in routes_by_method:
        subgroup_frame["regret"] = per_image_route_costs(
            routes_by_method[main_method], split_targets
        ) - per_image_route_costs(split_targets["oracle_route"].to_numpy(object), split_targets)
        subgroup_table(
            subgroup_frame, "regret", ["time_of_day", "weather", "scene", "density_quartile"]
        ).to_csv(output / f"subgroups_{main_method}.csv", index=False)
    write_json(
        {
            "split": split,
            "evaluated_at": now(),
            "locked_policy": locked,
            "estimator_metrics": estimate_metrics,
            "paired_comparisons": comparisons,
            "compute": compute_summary(locked["variant"], split, features),
            "risk_coverage": risk_coverage,
            "review_priority": review_priority,
            "correction_manual_near_tie": json.loads(near_tie.to_json(orient="records")),
            "disclaimer": "Simulated costs from GT-derived operations, not human annotation time",
        },
        output / "report.json",
    )
    columns = [
        "method", "cost_per_image", "saving_vs_manual_percent", "saving_vs_assisted_percent",
        "regret", "regret_accept_decisions", "regret_correction_manual_choice", "gap_closed",
        "acceptance_coverage", "false_acceptance_rate", "meets_quality_constraint", "call_rate",
    ]  # fmt: skip
    typer.echo(results[[name for name in columns if name in results]].to_string(index=False))


def prelabels_of(split_name: str) -> pd.DataFrame:
    from alce.detectors.infer import prelabels_only

    return prelabels_only(load_predictions(split_name))


def fit_class_calibrated_baseline():
    """B2b fitted on estimator_train pre-label boxes against GT (offline, like the estimator)."""
    from alce.evaluation.policy_replay import ClassCalibratedConfidenceBaseline
    from alce.matching.taxonomy import MatchingParameters, SevereErrorParameters
    from alce.simulator.targets import prediction_correctness

    boxes = prediction_correctness(
        prelabels_of("estimator_train"),
        read_table(data_path("targets", "ground_truth.parquet")),
        MatchingParameters.from_configuration(),
        SevereErrorParameters.from_configuration(),
    )
    return ClassCalibratedConfidenceBaseline.fit(boxes)


def acceptance_risk_scores(
    locked: dict, split: str, features: pd.DataFrame
) -> dict[str, np.ndarray]:
    """Per method, a risk score for every image of `split` (higher = accept later)."""
    from alce.evaluation.policy_replay import CONFIDENCE_COLUMN
    from alce.routing.gate import RuleGate

    scores = {"B2_confidence_threshold": 1.0 - features[CONFIDENCE_COLUMN].to_numpy(np.float64)}
    for variant in evaluated_variants(locked["variant"]):
        path = model_path("estimator", variant, f"predictions_{split}.parquet")
        if path.exists():
            scores[variant] = aligned(features, read_table(path))["p_bad"].to_numpy(np.float64)
    if locked.get("fusion_enabled"):
        adaptive = combined_estimates(locked["variant"], split, RuleGate(**locked["gate"]))
        scores["B10_adaptive_fusion"] = aligned(features, adaptive)["p_bad"].to_numpy(np.float64)
    variant = locked["variant"]
    if model_path("estimator", variant, f"predictions_{split}.parquet").exists():
        estimates = aligned(features, combined_estimates(variant, split, None))
        scores[f"{variant}{ACCEPT_RULES_SUFFIX}"] = accept_rules_score(locked, estimates)
    return scores


ACCEPT_RULES_SUFFIX = "__accept_rules"


def accept_rules_score(locked: dict, estimates: pd.DataFrame) -> np.ndarray:
    """p_bad of the images that pass every other ACCEPT rule of the locked policy (critical
    miss, OOD, quality, expected operations, predicted effort level); NaN elsewhere, so those
    images are never accepted at a risk level. The plain p_bad curve ranks all images and so
    reports a coverage the policy can never reach. The p_bad threshold and the calibrate check
    are left out: the risk level chooses the threshold instead."""
    from alce.routing.policy import RoutingPolicy

    policy = RoutingPolicy(**locked["policy"]).with_changes(
        accept_enabled=True,
        bad_probability_maximum=float("inf"),
        accept_base_estimates=True,
        accept_fused_estimates=True,
    )
    eligible = policy.accept_mask(estimates)
    return np.where(eligible, estimates["p_bad"].to_numpy(np.float64), np.nan)


def write_risk_coverage(
    locked: dict,
    split: str,
    features: pd.DataFrame,
    split_targets: pd.DataFrame,
    targets: pd.DataFrame,
    accept: dict,
    output: Path,
    extra_scores: dict[str, dict[str, np.ndarray]] | None = None,
) -> dict:
    """Risk-coverage curves on the test split and, per tolerated risk level, the coverage of a
    threshold chosen on calibration (SGR). Writes risk_coverage_curves.csv and
    risk_coverage_levels.csv; returns AURC and levels per method for report.json.
    extra_scores: per split, scores of methods fitted inside `evaluate` (row order = features)."""
    from alce.evaluation.risk_coverage import (
        area_under_risk_coverage,
        coverage_at_risk_levels,
        risk_coverage_curve,
    )

    calibration_features = load_split_features("calibration")
    calibration_bad = aligned(calibration_features, targets)["bad"].to_numpy(bool)
    calibration_scores = acceptance_risk_scores(locked, "calibration", calibration_features)
    calibration_scores.update((extra_scores or {}).get("calibration", {}))
    test_bad = split_targets["bad"].to_numpy(bool)
    test_scores = acceptance_risk_scores(locked, split, features)
    test_scores.update((extra_scores or {}).get(split, {}))
    # reference: a perfect ranking that knows the GT (not deployable). Distinct scores inside
    # each class, so ties do not pool every bad image into one step (AURC 0.68 instead of 0.52).
    test_scores["B11_oracle_ranking"] = test_bad.astype(np.float64) + np.arange(len(test_bad)) / (
        2.0 * max(len(test_bad), 1)
    )
    curves, levels, summary = [], [], {}
    for method, score in test_scores.items():
        curves.append(risk_coverage_curve(score, test_bad).assign(method=method))
        summary[method] = {"aurc": area_under_risk_coverage(score, test_bad)}
        if method in calibration_scores:
            table = coverage_at_risk_levels(
                calibration_scores[method],
                calibration_bad,
                score,
                test_bad,
                [float(level) for level in accept["risk_coverage_levels"]],
                float(accept["confidence_level"]),
                int(accept["minimum_accepted_for_bound"]),
            ).assign(method=method)
            levels.append(table)
            summary[method]["levels"] = json.loads(table.to_json(orient="records"))
    pd.concat(curves, ignore_index=True).to_csv(output / "risk_coverage_curves.csv", index=False)
    if levels:
        pd.concat(levels, ignore_index=True).to_csv(
            output / "risk_coverage_levels.csv", index=False
        )
    return summary


def write_review_priority(
    locked: dict,
    split: str,
    features: pd.DataFrame,
    split_targets: pd.DataFrame,
    group_ids,
    class_calibrated_risk: np.ndarray,
    output: Path,
    resamples: int,
) -> list[dict]:
    """Recall at an inspection budget for the review queues (review_priority.csv); the
    report keeps the locked variant against the class-calibrated baseline."""
    from alce.evaluation.policy_replay import CONFIDENCE_COLUMN
    from alce.evaluation.review_priority import review_priority_table

    settings = load_configuration("routing")["review_priority"]
    reference = "B2b_class_calibrated_confidence"
    queues = {
        reference: class_calibrated_risk,
        "B2_low_confidence": -features[CONFIDENCE_COLUMN].to_numpy(np.float64),
    }
    variant = locked["variant"]
    path = model_path("estimator", variant, f"predictions_{split}.parquet")
    if path.exists():
        estimates = aligned(features, read_table(path))
        queues[f"{variant}__p_bad"] = estimates["p_bad"].to_numpy(np.float64)
        if "p_critical_miss" in estimates:
            queues[f"{variant}__p_critical_miss"] = estimates["p_critical_miss"].to_numpy(
                np.float64
            )
        if "effort" in estimates:
            queues[f"{variant}__effort"] = estimates["effort"].to_numpy(np.float64)
    problems = {
        "bad": split_targets["bad"].to_numpy(bool),
        "critical_miss": split_targets["critical_miss"].to_numpy(bool),
    }
    if "effort_level" in split_targets:
        problems["effort_high"] = (split_targets["effort_level"] == "High").to_numpy(bool)
    table = review_priority_table(
        queues, problems, group_ids, [float(value) for value in settings["budgets"]],
        reference=reference, resamples=resamples,
    )  # fmt: skip
    table.to_csv(output / "review_priority.csv", index=False)
    main = table["queue"].str.startswith(variant) | (table["queue"] == reference)
    return json.loads(table[main].to_json(orient="records"))


def evaluated_variants(locked_variant: str) -> list[str]:
    """Configured estimator variants, plus the locked one when it is not configured (such as a
    D-LLM variant built by build-openjev-decision-variant)."""
    variants = list(load_configuration("estimator")["variants"])
    return variants if locked_variant in variants else [*variants, locked_variant]


def compute_summary(variant: str, split: str, features: pd.DataFrame) -> dict:
    """Compute cost of the pipeline (PROJECT_PLAN §8.2, §12): stage wall times from
    compute_log.jsonl, estimator inference time per image, Jev calls on this split."""
    import time

    from alce.estimators.estimator import ImageEstimator
    from alce.judges.cache import usage_summary

    stage_seconds: dict[str, float] = {}
    for entry in read_compute_log():
        if entry.get("status") == "ok":
            stage_seconds[entry["command"]] = stage_seconds.get(entry["command"], 0.0) + float(
                entry["seconds"]
            )
    estimator = ImageEstimator.load(model_path("estimator", variant, "estimator.pkl"))
    start = time.perf_counter()
    estimator.predict(features)
    estimator_seconds = time.perf_counter() - start
    send, include, setting_name = jev_setting()
    split_images = set(features["image_id"])
    model = load_configuration("jev")["model"]
    calls = [
        record
        for record in jev_records()
        if record["image_id"] in split_images
        and record.get("requested_model") == model
        and bool(record.get("send_image", True)) == send
        and bool(record.get("include_base_scores", True)) == include
    ]
    return {
        "stage_seconds_total": stage_seconds,
        "estimator_inference_ms_per_image": 1000 * estimator_seconds / max(len(features), 1),
        "jev": {"setting": setting_name, **usage_summary(calls)},
        "note": "stage times sum every successful run logged on this machine or copied here",
    }


@app.command()
def sensitivity(split: str = "final_test", variant: str = "") -> None:
    """Monte Carlo cost weights + density scenario for the locked operation-aware policy."""
    from alce.evaluation.sensitivity import (
        evaluate_profile,
        noisy_prelabel_profiles,
        relabel_effort_sweep,
        relabel_profiles,
        sample_profiles,
        summarize_sensitivity,
    )
    from alce.routing.policy import locked_routing_policy
    from alce.simulator.cost import load_cost_profile, load_false_acceptance_penalty
    from alce.simulator.effort import EffortParameters

    locked = json.loads(model_path("policy", "locked_policy.json").read_text(encoding="utf-8"))
    variant = variant or locked["variant"]
    kind, _ = variant_settings(variant)
    penalty = load_false_acceptance_penalty()
    if kind != "operation":
        raise typer.BadParameter("sensitivity re-costs expected counts: operation variants only")
    configuration = load_configuration("cost_profiles")["sensitivity"]
    estimates = read_table(model_path("estimator", variant, f"predictions_{split}.parquet"))
    targets = aligned(estimates, read_table(data_path("targets", "targets.parquet")))
    policy = locked_routing_policy(locked)
    profiles = sample_profiles(
        load_cost_profile(configuration["lower_profile"]),
        load_cost_profile(configuration["upper_profile"]),
        int(configuration["sample_count"]),
        float(configuration["correlated_fraction"]),
        int(configuration["seed"]),
    )
    rows = [
        evaluate_profile(profile, targets, estimates, policy, false_acceptance_penalty=penalty)
        | {"scenario": "monte_carlo"}
        for profile in profiles
    ]
    density = float(configuration["density_scan_seconds_per_box"])
    rows += [
        evaluate_profile(load_cost_profile(name), targets, estimates, policy, density, penalty)
        | {"scenario": "density_scan"}
        for name in load_configuration("cost_profiles")["profiles"]
    ]
    # rework-penalty sweep on the default profile (Monte Carlo rows come first for the summary)
    rows += [
        evaluate_profile(load_cost_profile(), targets, estimates, policy, 0.0, float(factor))
        | {"scenario": "false_acceptance_penalty"}
        for factor in configuration["false_acceptance_penalty_grid"]
    ]
    noisy_rows = [
        evaluate_profile(profile, targets, estimates, policy, false_acceptance_penalty=penalty)
        | {"scenario": "noisy_prelabel"}
        for profile in noisy_prelabel_profiles(
            load_cost_profile(), configuration["noisy_prelabel_scenarios"]
        )
    ]
    rows += noisy_rows
    relabel_grid = configuration["relabel_seconds_grid"]
    relabel_rows = [
        evaluate_profile(profile, targets, estimates, policy, false_acceptance_penalty=penalty)
        | {"scenario": "relabel_seconds", "relabel_seconds": profile.relabel}
        for profile in relabel_profiles(load_cost_profile(), relabel_grid)
    ]
    rows += relabel_rows
    results = pd.DataFrame(rows)
    output = experiment_path(split, "sensitivity")
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / f"profiles_{variant}.csv", index=False)
    summary = summarize_sensitivity(results.iloc[: len(profiles)])
    noisy_columns = [
        "verify", "delete", "oracle_manual_share", "manual_share", "accept_share",
        "saving_vs_manual_percent", "saving_vs_assisted_percent", "regret_per_image",
    ]  # fmt: skip
    noisy = pd.DataFrame(noisy_rows)[noisy_columns]
    noisy.to_csv(output / f"noisy_prelabel_{variant}.csv", index=False)
    summary["noisy_prelabel"] = json.loads(noisy.to_json(orient="records"))
    relabel_routing = pd.DataFrame(relabel_rows)[["relabel_seconds", *noisy_columns[2:]]]
    summary["relabel_routing"] = json.loads(relabel_routing.to_json(orient="records"))
    # effort levels of the retake target (GT, offline) under each relabel price
    relabel_effort = relabel_effort_sweep(
        targets, EffortParameters.from_configuration(), relabel_grid
    )
    relabel_effort.to_csv(output / f"relabel_effort_{variant}.csv", index=False)
    summary["relabel_effort"] = json.loads(relabel_effort.to_json(orient="records"))
    write_json(summary, output / f"summary_{variant}.json")
    typer.echo(json.dumps(summary, indent=1))


# --- 9. decisions and CVAT -----------------------------------------------------------------------


def routed_estimates(locked: dict, split: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Estimates of a split with the locked policy's routes (no GT)."""
    from alce.routing.gate import RuleGate
    from alce.routing.policy import locked_routing_policy

    gate = RuleGate(**locked["gate"]) if locked.get("fusion_enabled") else None
    estimates = combined_estimates(locked["variant"], split, gate).reset_index(drop=True)
    routes = locked_routing_policy(locked).decide(estimates)["route"].to_numpy(object)
    return estimates, routes


@app.command("workload")
def workload_command(
    split: str = "final_test",
    calibration_split: str = "calibration",
    confidence: float = 0.9,
    check_batch_size: int = typer.Option(
        100, help="batch size of the held-out coverage check on the calibration split"
    ),
) -> None:
    """Predicted annotation seconds of a batch (a split), per route, with an interval from
    calibration residuals. GT is read only on the calibration split."""
    from alce.evaluation.metrics import per_image_route_costs
    from alce.evaluation.workload import (
        batch_coverage_check,
        batch_total_interval,
        predicted_route_seconds,
    )
    from alce.simulator.cost import load_false_acceptance_penalty, load_quick_review

    if calibration_split == "final_test":
        stop("residuals must come from a calibration split, not final_test")
    locked = json.loads(model_path("policy", "locked_policy.json").read_text(encoding="utf-8"))
    quick_review, penalty = load_quick_review(), load_false_acceptance_penalty()
    calibration, calibration_routes = routed_estimates(locked, calibration_split)
    calibration_targets = aligned(calibration, read_table(data_path("targets", "targets.parquet")))
    calibration_predicted = predicted_route_seconds(
        calibration, calibration_routes, quick_review, penalty
    )
    calibration_actual = per_image_route_costs(calibration_routes, calibration_targets)
    residuals = calibration_actual - calibration_predicted
    check = None
    if check_batch_size < len(calibration):
        check = batch_coverage_check(
            calibration_predicted, calibration_actual, check_batch_size, confidence
        )
    estimates, routes = routed_estimates(locked, split)
    predicted = predicted_route_seconds(estimates, routes, quick_review, penalty)
    total = batch_total_interval(predicted, residuals, confidence)
    by_route = (
        pd.DataFrame({"route": routes, "seconds": predicted})
        .groupby("route")["seconds"]
        .agg(images="size", predicted_seconds="sum")
        .reset_index()
    )
    summary = {
        "split": split,
        "variant": locked["variant"],
        "calibration_split": calibration_split,
        "total": total,
        "by_route": json.loads(by_route.to_json(orient="records")),
        "calibration_bias_seconds_per_image": float(residuals.mean()),
        "held_out_batch_check": check,
        "disclaimer": "Simulated seconds from GT-derived operations, not human annotation time",
    }
    output = experiment_path(split)
    output.mkdir(parents=True, exist_ok=True)
    write_json(summary, output / "workload.json")
    hours = {key: total[key] / 3600 for key in ("predicted_seconds", "lower", "upper")}
    typer.echo(
        f"{split}: {total['images']} images, predicted {hours['predicted_seconds']:.1f} h "
        f"({confidence:.0%} interval {hours['lower']:.1f}-{hours['upper']:.1f} h)"
    )
    typer.echo(by_route.to_string(index=False))
    if check is not None:
        typer.echo(
            f"held-out batches of {check_batch_size}: interval covers the simulated total "
            f"{check['coverage']:.0%} of the time (target {confidence:.0%}), median error "
            f"{check['median_relative_error']:.1%}"
        )


@app.command("pilot-plan")
def pilot_plan_command(
    split: str = "calibration",
    images: int = 120,
    annotators: str = typer.Option("annotator_1,annotator_2,annotator_3"),
    correction_share: float = 0.5,
    manual_share: float = 0.15,
    quick_review_share: float = 0.35,
    seed: int = 0,
) -> None:
    """Images and tasks of the timing pilot (data/pilot/pilot_plan.csv) and an empty log."""
    from alce.evaluation.pilot import pilot_plan

    if split == "final_test":
        stop("the pilot never uses final_test")
    locked = json.loads(model_path("policy", "locked_policy.json").read_text(encoding="utf-8"))
    estimates, routes = routed_estimates(locked, split)
    decisions = estimates[["image_id", "p_bad"]].assign(route=routes)
    targets = read_table(data_path("targets", "targets.parquet"))
    plan = pilot_plan(
        decisions,
        targets[targets["image_id"].isin(decisions["image_id"])],
        images,
        [name.strip() for name in annotators.split(",") if name.strip()],
        {"correction": correction_share, "manual": manual_share,
         "quick_review": quick_review_share},
        seed=seed,
    )  # fmt: skip
    directory = data_path("pilot")
    directory.mkdir(parents=True, exist_ok=True)
    plan.to_csv(directory / "pilot_plan.csv", index=False)
    log = plan[["annotator", "order", "image_id", "task"]].assign(
        seconds=np.nan, flagged=np.nan, note=""
    )
    log_path = directory / "pilot_log.csv"
    if not log_path.exists():
        log.to_csv(log_path, index=False)
    typer.echo(plan.groupby(["annotator", "task"]).size().unstack(fill_value=0).to_string())
    typer.echo(f"plan: {directory / 'pilot_plan.csv'}; fill seconds/flagged in {log_path}")


@app.command("fit-pilot-seconds")
def fit_pilot_seconds_command(log: str = "", resamples: int = 1000) -> None:
    """Per-operation seconds, quick-review cost and catch rate from the filled pilot log."""
    from alce.evaluation.pilot import cost_profile_snippet, fit_pilot_seconds

    log_path = Path(log) if log else data_path("pilot", "pilot_log.csv")
    pilot_log = pd.read_csv(log_path).dropna(subset=["seconds"])
    if pilot_log.empty:
        stop(f"no timed rows in {log_path}")
    fit = fit_pilot_seconds(
        pilot_log, read_table(data_path("targets", "targets.parquet")), resamples
    )
    output = experiment_path("pilot")
    output.mkdir(parents=True, exist_ok=True)
    write_json(fit | {"log": str(log_path), "fitted_at": now()}, output / "pilot_fit.json")
    snippet = cost_profile_snippet(fit)
    (output / "pilot_cost_profile.yaml").write_text(snippet, encoding="utf-8")
    typer.echo(json.dumps(fit, indent=1, default=_json_default))
    typer.echo(snippet)


@app.command("slice-report")
def slice_report_command(
    split: str = "calibration",
    source: str = typer.Option(
        "predictions", help="predictions (no GT, any batch) or targets (offline, reads GT)"
    ),
    variant: str = "",
    minimum_images: int = typer.Option(0, help="0 = slices.minimum_images in routing.yaml"),
) -> None:
    """Slices of images (time of day, weather, scene, density) where the detector fails most."""
    from alce.evaluation.slices import SLICE_ATTRIBUTES, slice_frame, slice_table

    if source not in ("predictions", "targets"):
        stop(f"unknown source {source!r}: use predictions or targets")
    if split == "final_test" and source == "targets":
        stop("slice-report on final_test with GT is part of evaluate, not a tuning tool")
    settings = load_configuration("routing")["slices"]
    features = load_split_features(split)
    manifest = aligned(features, load_manifest())
    frame = slice_frame(
        manifest, features["box_geometry__prelabel_count"], settings["density_edges"]
    )
    if source == "targets":
        split_targets = aligned(features, read_table(data_path("targets", "targets.parquet")))
        frame["bad"] = split_targets["bad"].to_numpy(float)
        frame["critical_miss"] = split_targets["critical_miss"].to_numpy(float)
        frame["effort"] = split_targets["effort"].to_numpy(float)
        rate_columns, mean_columns = ["bad", "critical_miss"], ["effort"]
    else:
        variant = variant or locked_variant_or_default()
        path = model_path("estimator", variant, f"predictions_{split}.parquet")
        if not path.exists():
            stop(f"missing {path}: run train-estimator first")
        estimates = aligned(features, read_table(path))
        frame["p_bad"] = estimates["p_bad"].to_numpy(float)
        frame["p_critical_miss"] = estimates["p_critical_miss"].to_numpy(float)
        frame["effort"] = estimates["effort"].to_numpy(float)
        rate_columns, mean_columns = ["p_bad", "p_critical_miss"], ["effort"]
    output = experiment_path(split)
    output.mkdir(parents=True, exist_ok=True)
    for rate_column in rate_columns:
        table = slice_table(
            frame, SLICE_ATTRIBUTES, rate_column,
            mean_columns=[name for name in rate_columns + mean_columns if name != rate_column],
            minimum_images=minimum_images or int(settings["minimum_images"]),
        )  # fmt: skip
        table.to_csv(output / f"slices_{source}_{rate_column}.csv", index=False)
        typer.echo(f"\n{rate_column}: overall {frame[rate_column].mean():.3f}")
        if not table.empty:
            shown = ["slice", "image_count", f"{rate_column}_rate", "rate_ratio", "above_average"]
            typer.echo(table[shown].head(10).to_string(index=False))


def locked_variant_or_default() -> str:
    path = model_path("policy", "locked_policy.json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["variant"]
    return load_configuration("estimator")["proposed_variant"]


@app.command()
def decide(split: str = "final_test", limit: int | None = None) -> None:
    """decisions.parquet with the locked pipeline (no GT is read)."""
    from alce.evaluation.review_priority import review_queue
    from alce.routing.decide import build_decisions, decisions_table
    from alce.routing.gate import RuleGate
    from alce.routing.policy import locked_routing_policy

    locked = json.loads(model_path("policy", "locked_policy.json").read_text(encoding="utf-8"))
    gate = RuleGate(**locked["gate"]) if locked.get("fusion_enabled") else None
    estimates = combined_estimates(locked["variant"], split, gate)
    if limit is not None:
        estimates = estimates.sort_values("image_id").head(limit)
    frame = build_decisions(
        estimates,
        locked_routing_policy(locked),
        model_version=f"{locked['variant']}@{locked['locked_at']}",
        cost_profile=load_configuration("cost_profiles")["default_profile"],
    )
    path = data_path("decisions", f"decisions_{split}.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    parquet.write_table(decisions_table(frame), path)
    warning = float(
        load_configuration("routing")["review_priority"]["missed_person_warning_threshold"]
    )
    queue = review_queue(frame, warning)
    queue_columns = [
        "review_rank", "image_id", "route", "missed_person_warning", "p_critical_miss", "p_bad",
        "quality", "n_pred", "cost_correction", "cost_manual", "reason",
    ]  # fmt: skip
    queue[queue_columns].to_csv(path.with_name(f"review_queue_{split}.csv"), index=False)
    typer.echo(frame["route"].value_counts().to_string())
    typer.echo(
        f"review queue: {len(queue)} images, "
        f"{int(queue['missed_person_warning'].sum())} with a missed-person warning"
    )


@app.command("export-cvat")
def export_cvat_command(
    split: str = "final_test",
    batch_id: Annotated[str, typer.Option(help="idempotency key of this batch")] = "demo",
    limit: Annotated[int | None, typer.Option(help="first N images")] = None,
    sandbox: Annotated[bool, typer.Option(help="use the SIMULATED sandbox project")] = False,
) -> None:
    """Push routed tasks to CVAT: ACCEPT keeps P, CORRECTION imports P, MANUAL is empty."""
    from alce.annotation.cvat_adapter import CvatAdapter, CvatSettings, connect_to_cvat
    from alce.annotation.formats import plan_routed_tasks, write_sidecar
    from alce.detectors.infer import prelabels_only

    settings = CvatSettings.from_configuration()
    decisions = read_table(data_path("decisions", f"decisions_{split}.parquet"))
    decisions = decisions.sort_values("image_id")
    if limit is not None:
        decisions = decisions.head(limit)
    manifest = load_manifest()
    model_version = str(decisions["model_version"].iloc[0]).replace(":", "").replace("@", "-")
    plans = plan_routed_tasks(decisions, manifest, batch_id, model_version[:40])
    prelabels = prelabels_only(load_predictions(split))
    sizes = {
        row.image_id: (int(row.width), int(row.height))
        for row in manifest[manifest["image_id"].isin(decisions["image_id"])].itertuples()
    }
    project = settings.sandbox_project_name if sandbox else settings.project_name
    with connect_to_cvat(settings.default_url) as client:
        adapter = CvatAdapter(client, settings, project_name=project)
        mappings = adapter.create_routed_tasks(plans, prelabels, sizes)
    sidecar = data_path("cvat", f"{batch_id}_mapping.json")
    write_sidecar(sidecar, mappings, decisions)
    for plan in plans:
        typer.echo(f"{plan.name}: {len(plan.image_ids)} images, pre-labels {plan.import_prelabels}")
    typer.echo(f"mapping: {sidecar}")


@app.command("cvat-round-trip")
def cvat_round_trip_command(
    split: str = "final_test",
    limit: Annotated[
        int | None, typer.Option(help="images; default smoke_test_image_count")
    ] = None,
    batch_id: str = "roundtrip",
) -> None:
    """Sandbox only: upload the GT boxes of a few images, export them back and check that
    nothing was lost, duplicated or moved (PROJECT_PLAN §9.2 round trip)."""
    from alce.annotation.cvat_adapter import CvatAdapter, CvatSettings, connect_to_cvat
    from alce.annotation.formats import (
        ROUND_TRIP_EXPORT_FORMAT,
        RoutedTaskPlan,
        compare_round_trip,
        read_cvat_export,
    )
    from alce.data.schema import BDD_CLASSES, ROUTE_CORRECTION

    settings = CvatSettings.from_configuration()
    count = limit or int(load_configuration("cvat")["smoke_test_image_count"])
    manifest = load_manifest()
    rows = manifest[manifest["split"] == split].sort_values("image_id").head(count)
    ground_truth = read_table(data_path("targets", "ground_truth.parquet"))
    ground_truth = ground_truth[ground_truth["image_id"].isin(rows["image_id"])]
    sizes = {row.image_id: (int(row.width), int(row.height)) for row in rows.itertuples()}
    plan = RoutedTaskPlan(
        name=f"alce-{batch_id}-roundtrip-ground-truth",
        route=ROUTE_CORRECTION,
        image_ids=tuple(rows["image_id"]),
        image_paths=tuple(rows["path"]),
        import_prelabels=False,
    )
    export_file = data_path("cvat", f"{batch_id}_roundtrip_export.zip")
    export_file.parent.mkdir(parents=True, exist_ok=True)
    with connect_to_cvat(settings.default_url) as client:
        adapter = CvatAdapter(client, settings, project_name=settings.sandbox_project_name)
        mappings = adapter.create_routed_tasks([plan], ground_truth.iloc[0:0], sizes)
        frame_image_ids = [
            mapping.image_id for mapping in sorted(mappings, key=lambda item: item.frame_index)
        ]
        task = adapter.find_task(plan.name)
        imported = adapter.import_predictions(
            task, frame_image_ids, ground_truth, sizes, ground_truth=True
        )
        adapter.export_annotations(plan.name, export_file, ROUND_TRIP_EXPORT_FORMAT)
    file_names = {row.image_id: Path(row.path).name for row in rows.itertuples()}
    expected = pd.DataFrame(
        {
            "file_name": ground_truth["image_id"].map(file_names),
            "class_name": [BDD_CLASSES[int(value)] for value in ground_truth["class_id"]],
            "x1": ground_truth["x1"].astype(float),
            "y1": ground_truth["y1"].astype(float),
            "x2": ground_truth["x2"].astype(float),
            "y2": ground_truth["y2"].astype(float),
        }
    )
    report = {
        "task": plan.name,
        "boxes_imported_now": imported,
        **compare_round_trip(expected, read_cvat_export(export_file)),
    }
    write_json(report, data_path("cvat", f"{batch_id}_roundtrip_report.json"))
    typer.echo(json.dumps(report, indent=1))
    if not report["passed"]:
        stop("round trip changed the boxes: see the report")


@app.command("cvat-status")
def cvat_status_command(batch_id: str = "demo", sandbox: bool = False) -> None:
    """Job stage / state of every task of a batch -> data/cvat/<batch>_status.csv."""
    from alce.annotation.cvat_adapter import CvatAdapter, CvatSettings, connect_to_cvat

    settings = CvatSettings.from_configuration()
    project = settings.sandbox_project_name if sandbox else settings.project_name
    with connect_to_cvat(settings.default_url) as client:
        adapter = CvatAdapter(client, settings, project_name=project)
        status = adapter.sync_task_status(adapter.task_names_of_batch(batch_id))
    path = data_path("cvat", f"{batch_id}_status.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    status.to_csv(path, index=False)
    typer.echo(status.to_string(index=False) if len(status) else f"no tasks for {batch_id}")


@app.command("cvat-export")
def cvat_export_command(
    batch_id: str = "demo",
    sandbox: bool = False,
    export_format: str = "CVAT for images 1.1",
) -> None:
    """Export the annotations of every task of a batch to data/cvat/exports/ (no images)."""
    from alce.annotation.cvat_adapter import CvatAdapter, CvatSettings, connect_to_cvat

    settings = CvatSettings.from_configuration()
    project = settings.sandbox_project_name if sandbox else settings.project_name
    directory = data_path("cvat", "exports")
    directory.mkdir(parents=True, exist_ok=True)
    with connect_to_cvat(settings.default_url) as client:
        adapter = CvatAdapter(client, settings, project_name=project)
        for name in adapter.task_names_of_batch(batch_id):
            output = adapter.export_annotations(name, directory / f"{name}.zip", export_format)
            typer.echo(f"{name}: {output}")


@app.command("export-model-package")
def export_model_package_command(
    output: Annotated[str, typer.Option(help="zip to write; empty = outputs/<name>.zip")] = "",
    judge_directory: Annotated[
        str, typer.Option(help="fine-tuned VLM judge run folder to include (adapter + run.json)")
    ] = "",
) -> None:
    """Zip the locked serving artifacts (detector weights, locked policy and its estimator,
    optionally a VLM judge adapter) with a SHA-256 manifest, to share outside Git. Reads the
    models folder of configs/paths.yaml (ALCE_PATH_MODELS to pick another)."""
    import subprocess

    from alce.service.model_package import serving_package_entries, write_model_package

    try:
        entries = serving_package_entries(
            resolve_path("models"),
            resolve_path("detector_weights"),
            Path(judge_directory) if judge_directory else None,
        )
    except FileNotFoundError as error:
        stop(str(error))
    variant = json.loads(entries["models/policy/locked_policy.json"].read_text("utf-8"))["variant"]
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    destination = Path(output) if output else Path("outputs") / f"alce-model-package-{variant}.zip"
    manifest = write_model_package(
        entries,
        destination,
        {
            "variant": variant,
            "judge_run": Path(judge_directory).name if judge_directory else None,
            "code_commit": commit or None,
        },
    )
    total = sum(item["bytes"] for item in manifest["files"].values())
    typer.echo(f"{len(manifest['files'])} files, {total / 1e6:.1f} MB -> {destination}")


@app.command("check-model-package")
def check_model_package_command(
    root: Annotated[str, typer.Option(help="where the package was unzipped")] = ".",
) -> None:
    """Check an unzipped model package against its SHA-256 manifest."""
    from alce.service.model_package import check_model_package

    manifest, problems = check_model_package(Path(root))
    for problem in problems:
        typer.echo(problem)
    if problems:
        stop(f"{len(problems)} problem(s): unzip the model package again at the repository root")
    typer.echo(
        f"model package ok: {len(manifest['files'])} files, variant {manifest.get('variant')}, "
        f"judge {manifest.get('judge_run')}, code {manifest.get('code_commit')}"
    )


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    device: Annotated[str, typer.Option(help="cpu, cuda or cuda:N")] = "cpu",
    web: Annotated[
        bool, typer.Option(help="Serve local frontend dataset and upload endpoints.")
    ] = False,
    web_cvat: Annotated[
        bool, typer.Option(help="Enable authenticated CVAT handoff via the local frontend.")
    ] = False,
    web_jev: Annotated[
        bool, typer.Option(help="Enable manual TypeSafe Jev reviews via the local frontend.")
    ] = False,
    legacy: Annotated[
        bool,
        typer.Option(
            help="Serve the three-route policy (ACCEPT / CORRECTION / MANUAL, locked_policy.json) "
            "used by the web demo; without it, the binary V3 policy (binary_v3.json)."
        ),
    ] = False,
    public_demo: Annotated[
        bool,
        typer.Option(
            help="Public research demo: three-route policy, nothing stored, no dataset browsing, "
            "no server-side CVAT or Jev; may listen on a public host. Implies --legacy."
        ),
    ] = False,
    frontend_directory: Annotated[
        Path | None,
        typer.Option(help="Serve this `npm run build` output at / and the API also under /api."),
    ] = None,
) -> None:
    """Internal API (PROJECT_PLAN §9.3): /health, /predict, /metrics with the locked models."""
    import uvicorn

    from alce.service.api import StripApiPrefix, create_app
    from alce.service.inference import InferenceEngine

    if public_demo and (web or web_cvat or web_jev):
        raise typer.BadParameter("--public-demo cannot be combined with the web extensions.")
    if (web or web_cvat or web_jev) and host not in ("127.0.0.1", "localhost", "::1"):
        raise typer.BadParameter("The web extensions require a loopback host.")
    legacy = legacy or public_demo
    application = create_app(
        lambda: InferenceEngine.from_artifacts(device=device, legacy=legacy),
        web_directory=resolve_path("data") if web or web_cvat or web_jev else None,
        cvat_enabled=web_cvat,
        jev_enabled=web_jev,
        binary=not legacy,
        public_demo=public_demo,
        frontend_directory=frontend_directory,
    )
    uvicorn.run(
        StripApiPrefix(application) if frontend_directory is not None else application,
        host=host,
        port=port,
    )


for _registered in app.registered_commands:
    _name = _registered.name or _registered.callback.__name__.replace("_", "-")
    _registered.callback = timed(_name, _registered.callback)

if __name__ == "__main__":
    app()
