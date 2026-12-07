"""Command-line entry point: `alce <command>`."""

from __future__ import annotations

from pathlib import Path

import typer
import yaml

from alce import __version__, configuration

app = typer.Typer(no_args_is_help=True, help="ALCE — Auto-Label Correction Estimator.")
configuration_app = typer.Typer(no_args_is_help=True, help="Inspect configs in configs/*.yaml.")
app.add_typer(configuration_app, name="config")
bdd_app = typer.Typer(no_args_is_help=True, help="BDD100K labels: statistics and test fixtures.")
app.add_typer(bdd_app, name="bdd")
yolo_app = typer.Typer(no_args_is_help=True, help="YOLO26 pre-label inference.")
app.add_typer(yolo_app, name="yolo")
targets_app = typer.Typer(no_args_is_help=True, help="Per-image targets (Q_proxy, T_proxy, FN).")
app.add_typer(targets_app, name="targets")
splits_app = typer.Typer(no_args_is_help=True, help="splits.json: create once (I1), inspect.")
app.add_typer(splits_app, name="splits")
features_app = typer.Typer(
    no_args_is_help=True, help="Per-image features: 64 statistics, YOLO + DINO cache."
)
app.add_typer(features_app, name="features")
baseline_app = typer.Typer(no_args_is_help=True, help="Baselines (A0 LightGBM).")
app.add_typer(baseline_app, name="baseline")
train_app = typer.Typer(no_args_is_help=True, help="Student training (stage 1: proxy targets).")
app.add_typer(train_app, name="train")
pilot_app = typer.Typer(no_args_is_help=True, help="Pilot: manifest (lead) and packages.")
app.add_typer(pilot_app, name="pilot")
cvat_app = typer.Typer(no_args_is_help=True, help="Pilot tasks in your local CVAT (members).")
app.add_typer(cvat_app, name="cvat")
vlm_app = typer.Typer(no_args_is_help=True, help="VLM teacher (offline only, I7).")
app.add_typer(vlm_app, name="vlm")


def _default_output_path(file_name: str) -> Path:
    return configuration.resolve_path("outputs") / file_name


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@configuration_app.command("list")
def list_configurations() -> None:
    """List available config names."""
    typer.echo(f"directory: {configuration.configuration_directory()}")
    for name in configuration.list_configuration_names():
        typer.echo(name)


@configuration_app.command("show")
def show_configuration(name: str) -> None:
    """Print a loaded config as YAML."""
    try:
        data = configuration.load_configuration(name)
    except FileNotFoundError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    typer.echo(yaml.safe_dump(data, sort_keys=False, allow_unicode=True).rstrip())


@configuration_app.command("paths")
def show_environment_paths() -> None:
    """Print resolved paths for the current ALCE_ENV profile."""
    try:
        paths = configuration.environment_paths()
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    typer.echo(f"environment: {configuration.current_environment()}")
    for key, path in paths.items():
        typer.echo(f"{key}: {path.as_posix()}")


@bdd_app.command("statistics")
def show_bdd_statistics() -> None:
    """Count images, GT boxes per class and image attributes of the BDD val labels."""
    from alce.data import bdd_labels

    labels_path = configuration.resolve_path("bdd_labels")
    images = bdd_labels.load_bdd_labels(labels_path)
    images_directory = configuration.resolve_path("bdd_images")
    image_file_count = (
        sum(1 for _ in images_directory.glob("*.jpg")) if images_directory.is_dir() else 0
    )
    missing_file_count = sum(
        1 for image in images if not (images_directory / image.file_name).is_file()
    )
    box_counts = bdd_labels.count_boxes_per_class(images)
    typer.echo(f"labels: {labels_path.as_posix()}")
    typer.echo(
        f"images: {len(images)} labelled, {image_file_count} jpg in {images_directory.as_posix()}"
    )
    typer.echo(f"missing image files: {missing_file_count}")
    typer.echo(f"boxes: {sum(box_counts.values())}")
    for class_name, count in box_counts.items():
        typer.echo(f"  {class_name:<14}{count:>8}")
    for attribute, distribution in bdd_labels.count_images_per_attribute(images).items():
        typer.echo(f"{attribute}: {distribution}")


@bdd_app.command("make-fixtures")
def make_test_fixtures(
    output_directory: str = "tests/fixtures/bdd", image_count: int = 20, seed: int = 0
) -> None:
    """Copy a deterministic sample of images + labels into the test fixtures folder."""
    from alce.data import bdd_labels

    image_ids = bdd_labels.write_test_fixtures(
        configuration.resolve_path("bdd_labels"),
        configuration.resolve_path("bdd_images"),
        Path(output_directory),
        image_count,
        seed,
    )
    typer.echo(f"wrote {len(image_ids)} images to {output_directory}")


@yolo_app.command("inference")
def run_yolo_inference(
    device: str = "cuda",
    batch_size: int = 16,
    image_limit: int = 0,
    output_path: str = "",
) -> None:
    """Run YOLO26 on the BDD val images -> yolo_preds.parquet (both heads)."""
    import torch
    import ultralytics

    from alce.data import schemas
    from alce.data.yolo_inference import (
        YoloRunner,
        compute_image_ids_checksum,
        run_yolo_on_images,
        summarize_predictions,
    )

    runner = YoloRunner.from_configuration(device=device)
    image_paths = sorted(configuration.resolve_path("bdd_images").glob("*.jpg"))
    if image_limit:
        image_paths = image_paths[:image_limit]
    image_ids = [path.stem for path in image_paths]
    destination = Path(output_path) if output_path else _default_output_path("yolo_preds.parquet")
    typer.echo(
        f"{len(image_paths)} images -> {destination.as_posix()} "
        f"(device {device}, batch size {batch_size})"
    )
    table = run_yolo_on_images(image_paths, runner, batch_size=batch_size, show_progress=True)
    schemas.write_parquet(
        table,
        destination,
        schemas.YOLO_PREDICTIONS_SCHEMA,
        extra_metadata={
            "model": runner.weights_path.name,
            "model_sha256": runner.sha256,
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "device": device,
            "batch_size": str(batch_size),
            "tau_pre": str(runner.tau_pre),
            "store_confidence_threshold": str(runner.store_confidence_threshold),
            "o2m_nms_iou_threshold": str(runner.o2m_nms_iou_threshold),
            # images with zero boxes have no rows: record what was processed
            "n_images": str(len(image_ids)),
            "image_ids_sha256": compute_image_ids_checksum(image_ids),
        },
    )
    typer.echo(summarize_predictions(table, runner.tau_pre, image_ids))


@yolo_app.command("statistics")
def show_yolo_statistics(predictions_path: str = "") -> None:
    """Summarise an existing yolo_preds.parquet."""
    from alce.data import schemas
    from alce.data.yolo_inference import compute_image_ids_checksum, summarize_predictions

    source = (
        Path(predictions_path) if predictions_path else _default_output_path("yolo_preds.parquet")
    )
    table = schemas.read_parquet(source, schemas.YOLO_PREDICTIONS_SCHEMA)
    metadata = table.schema.metadata
    image_ids = sorted(path.stem for path in configuration.resolve_path("bdd_images").glob("*.jpg"))
    if compute_image_ids_checksum(image_ids) != metadata.get(b"image_ids_sha256", b"").decode():
        typer.echo(
            "warning: processed image set differs from current bdd_images; "
            "images without boxes cannot be counted",
            err=True,
        )
        image_ids = None
    typer.echo(summarize_predictions(table, float(metadata[b"tau_pre"]), image_ids))


@targets_app.command("build")
def build_targets(predictions_path: str = "", output_path: str = "") -> None:
    """Match pre-label boxes to GT -> targets.parquet, then print the distributions."""
    from alce.data import bdd_labels, schemas
    from alce.data.matching import MatchingParameters
    from alce.data.targets import TimeCostCoefficients, build_targets_table, summarize_targets
    from alce.data.yolo_inference import compute_image_ids_checksum

    source = (
        Path(predictions_path) if predictions_path else _default_output_path("yolo_preds.parquet")
    )
    destination = Path(output_path) if output_path else _default_output_path("targets.parquet")
    images = bdd_labels.load_bdd_labels(configuration.resolve_path("bdd_labels"))
    predictions = schemas.read_parquet(source, schemas.YOLO_PREDICTIONS_SCHEMA)
    metadata = predictions.schema.metadata
    labelled_image_ids_checksum = compute_image_ids_checksum([image.image_id for image in images])
    if metadata.get(b"image_ids_sha256", b"").decode() != labelled_image_ids_checksum:
        typer.echo("yolo_preds was not run on exactly the labelled image set", err=True)
        raise typer.Exit(code=1)

    coefficients = TimeCostCoefficients.from_configuration()
    table = build_targets_table(
        images, predictions, MatchingParameters.from_configuration(), coefficients
    )
    schemas.write_parquet(
        table,
        destination,
        schemas.TARGETS_SCHEMA,
        extra_metadata={
            "yolo_preds_model_sha256": metadata[b"model_sha256"].decode(),
            "tau_pre": metadata[b"tau_pre"].decode(),
            "t_proxy_version": coefficients.version,
        },
    )
    typer.echo(f"wrote {table.num_rows} rows -> {destination.as_posix()}")
    typer.echo(summarize_targets(table, images))


def _load_strata(targets_path: str) -> dict[str, str]:
    from alce.data import bdd_labels, schemas
    from alce.data.splits import build_strata

    source = Path(targets_path) if targets_path else _default_output_path("targets.parquet")
    images = bdd_labels.load_bdd_labels(configuration.resolve_path("bdd_labels"))
    return build_strata(images, schemas.read_parquet(source, schemas.TARGETS_SCHEMA))


@splits_app.command("create")
def create_splits_file(targets_path: str = "", output_path: str = "") -> None:
    """Stratified pilot / calib / stage1 split -> configs/splits.json (never overwrites)."""
    from alce.data.splits import (
        SplitParameters,
        create_splits,
        default_splits_path,
        summarize_splits,
        write_splits,
    )

    destination = Path(output_path) if output_path else default_splits_path()
    if destination.exists():
        typer.echo(f"{destination.as_posix()} exists; splits.json is created once (I1)", err=True)
        raise typer.Exit(code=1)
    strata = _load_strata(targets_path)
    splits = create_splits(strata, SplitParameters.from_configuration())
    write_splits(splits, destination)
    typer.echo(f"wrote {destination.as_posix()}")
    typer.echo(summarize_splits(splits, strata))
    typer.echo(f"next: set splits.expected_sha256: {splits.sha256} in configs/data.yaml")


@splits_app.command("statistics")
def show_splits_statistics(splits_path: str = "", targets_path: str = "") -> None:
    """Verify splits.json (checksum, disjoint sets) and compare strata per split."""
    from alce.data.splits import load_splits, summarize_splits

    splits = load_splits(Path(splits_path) if splits_path else None)
    typer.echo(summarize_splits(splits, _load_strata(targets_path)))


@features_app.command("image-statistics")
def build_image_statistics(
    predictions_path: str = "", output_path: str = "", worker_count: int = 8
) -> None:
    """64 statistics per image (YOLO boxes + pixels) -> image_statistics.parquet."""
    from alce.data import schemas
    from alce.data.matching import MatchingParameters
    from alce.features.image_statistics import (
        IMAGE_STATISTICS_SCHEMA,
        IMAGE_STATISTICS_VERSION,
        build_image_statistics_table,
    )

    source = (
        Path(predictions_path) if predictions_path else _default_output_path("yolo_preds.parquet")
    )
    destination = (
        Path(output_path) if output_path else _default_output_path("image_statistics.parquet")
    )
    predictions = schemas.read_parquet(source, schemas.YOLO_PREDICTIONS_SCHEMA)
    metadata = predictions.schema.metadata
    tau_pre = float(metadata[b"tau_pre"])
    images_directory = configuration.resolve_path("bdd_images")
    image_ids = sorted(path.stem for path in images_directory.glob("*.jpg"))
    table = build_image_statistics_table(
        image_ids,
        predictions,
        images_directory,
        tau_pre=tau_pre,
        iou_match_threshold=MatchingParameters.from_configuration().iou_match_threshold,
        worker_count=worker_count,
        show_progress=True,
    )
    schemas.write_parquet(
        table,
        destination,
        IMAGE_STATISTICS_SCHEMA,
        extra_metadata={
            "image_statistics_version": IMAGE_STATISTICS_VERSION,
            "yolo_preds_model_sha256": metadata[b"model_sha256"].decode(),
            "tau_pre": str(tau_pre),
        },
    )
    typer.echo(f"wrote {table.num_rows} rows x 64 statistics -> {destination.as_posix()}")


def _feature_extractor(device: str):
    from alce.data.yolo_inference import YoloRunner
    from alce.features.cache_dino import DinoRunner
    from alce.features.feature_cache import make_feature_extractor

    yolo_runner = YoloRunner.from_configuration(device=device)
    dino_runner = DinoRunner.from_configuration(device=device)
    metadata = {
        "yolo_model": yolo_runner.weights_path.name,
        "yolo_sha256": yolo_runner.sha256,
        "dino_model": dino_runner.model_name,
        "dino_revision": dino_runner.revision,
        "dino_sha256": dino_runner.sha256,
        "preprocessing": "OpenCV decode; YOLO rectangular letterbox 640x384; "
        "DINO PIL bilinear 640x352 + ImageNet normalisation; fp32 compute, fp16 storage",
    }
    return make_feature_extractor(yolo_runner, dino_runner), metadata


@features_app.command("cache")
def build_feature_cache_command(
    shard: str = typer.Option("1/1", help="i/N, 1-based: this store's share of the images."),
    device: str = "cuda",
    time_limit_hours: float = typer.Option(0.0, help="Stop cleanly after this; 0 = no limit."),
    image_limit: int = typer.Option(0, help="Dry run: only the first N images of the shard."),
    output_path: str = "",
) -> None:
    """YOLO26 P3/P4/P5 + DINOv3 tokens -> fp16 zarr store per shard, resumable (P2-T1)."""
    from alce.features.feature_cache import FeatureCacheParameters, build_feature_cache
    from alce.vlm.run_teacher import parse_shard, select_shard_image_ids

    try:
        shard_index, shard_count = parse_shard(shard)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    images_directory = configuration.resolve_path("bdd_images")
    all_image_ids = sorted(path.stem for path in images_directory.glob("*.jpg"))
    if not all_image_ids:
        typer.echo(f"no images in {images_directory.as_posix()}", err=True)
        raise typer.Exit(code=1)
    image_ids = select_shard_image_ids(all_image_ids, shard_index, shard_count)
    if image_limit:
        image_ids = image_ids[:image_limit]
    destination = (
        Path(output_path)
        if output_path
        else configuration.resolve_path("cache")
        / f"features_shard{shard_index}of{shard_count}.zarr"
    )
    parameters = FeatureCacheParameters.from_configuration()
    extract, metadata = _feature_extractor(device)
    metadata["shard"] = shard
    typer.echo(f"shard {shard}: {len(image_ids)} images -> {destination.as_posix()}")
    try:
        report = build_feature_cache(
            destination,
            image_ids,
            images_directory,
            extract,
            parameters,
            metadata,
            time_limit_seconds=time_limit_hours * 3600 if time_limit_hours else None,
            progress=typer.echo,
        )
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    typer.echo(
        f"wrote {report.images_written} images in {report.seconds / 60:.1f} min; "
        f"{report.blocks_left} blocks left"
        + (" (resume with the same command)" if report.blocks_left else "")
    )


@features_app.command("verify-cache")
def verify_feature_cache_command(
    store_path: str = typer.Option(..., help="A features_shard<i>of<N>.zarr store."),
    sample_count: int = typer.Option(0, help="0 = verify.sample_count of configs/features.yaml."),
    device: str = "cuda",
) -> None:
    """Read random images back from the cache and compare with a direct recomputation."""
    from alce.features.feature_cache import FeatureCacheStore, verify_feature_cache

    verify_configuration = configuration.load_configuration("features")["verify"]
    store = FeatureCacheStore.open(Path(store_path))
    extract, metadata = _feature_extractor(device)
    for key in ("yolo_sha256", "dino_sha256", "dino_revision"):
        if store.manifest.get(key) != metadata[key]:
            typer.echo(
                f"store {key} {store.manifest.get(key)} != current {metadata[key]}", err=True
            )
            raise typer.Exit(code=1)
    report = verify_feature_cache(
        store,
        configuration.resolve_path("bdd_images"),
        extract,
        sample_count or verify_configuration["sample_count"],
        verify_configuration["seed"],
    )
    for name, value in report.maximum_absolute_difference.items():
        typer.echo(
            f"  {name:<8} max |difference| {value:.2e}  "
            f"max relative {report.maximum_relative_difference[name]:.2e}"
        )
    verdict = "PASSED" if report.passed else "FAILED"
    typer.echo(f"{verdict}: {report.image_count} images read back vs recomputed")
    if not report.passed:
        raise typer.Exit(code=1)


@baseline_app.command("a0")
def run_a0_baseline(
    statistics_path: str = "", targets_path: str = "", output_directory: str = ""
) -> None:
    """Train A0 (LightGBM) on stage1_ids, report Spearman / MAE on stage1_val_ids."""
    import json

    from alce.baseline.a0_lightgbm import A0Parameters, summarize_a0, train_and_evaluate_a0
    from alce.data import schemas
    from alce.data.splits import load_splits
    from alce.features.image_statistics import IMAGE_STATISTICS_SCHEMA

    statistics_source = (
        Path(statistics_path)
        if statistics_path
        else _default_output_path("image_statistics.parquet")
    )
    targets_source = Path(targets_path) if targets_path else _default_output_path("targets.parquet")
    destination = Path(output_directory) if output_directory else _default_output_path("a0")
    image_statistics = (
        schemas.read_parquet(statistics_source, IMAGE_STATISTICS_SCHEMA)
        .to_pandas()
        .set_index("image_id")
    )
    targets = schemas.read_parquet(targets_source, schemas.TARGETS_SCHEMA).to_pandas()
    targets = targets.set_index("image_id")
    parameters = A0Parameters.from_configuration()
    splits = load_splits()
    result = train_and_evaluate_a0(image_statistics, targets, splits, parameters)

    destination.mkdir(parents=True, exist_ok=True)
    for target_name, model in result.models.items():
        model.save_model(str(destination / f"{target_name}_model.txt"))
    run_record = {
        "metrics": result.metrics,
        "parameters": parameters.__dict__,
        "splits_sha256": splits.sha256,
        "image_statistics_version": image_statistics_version(statistics_source),
    }
    (destination / "metrics.json").write_text(json.dumps(run_record, indent=1), encoding="utf-8")
    result.validation_predictions.to_parquet(destination / "stage1_val_predictions.parquet")
    _log_a0_to_mlflow(run_record, destination)
    typer.echo(summarize_a0(result))
    typer.echo(f"wrote models, metrics.json, stage1_val_predictions -> {destination.as_posix()}")


@train_app.command("stage1")
def train_stage1_command(
    variant: str = typer.Option("A4", help="Ablation variant of configs/train_stage1.yaml."),
    seed: int = typer.Option(-1, help="-1 = seed of configs/train_stage1.yaml."),
    epochs: int = typer.Option(0, help="0 = epochs of the config (dry run: 1-2)."),
    batch_size: int = typer.Option(0, help="0 = batch_size of the config."),
    data_loader_workers: int = typer.Option(-1, help="-1 = value of the config."),
    device: str = "cuda",
    feature_cache_directory: list[str] | None = typer.Option(  # noqa: B008
        None, help="Folders searched for features_shard*.zarr (repeatable); default: paths 'cache'."
    ),
    allow_partial_cache: bool = typer.Option(
        False, help="Dry run: train / validate only on the images present in the cache."
    ),
    predictions_path: str = "",
    statistics_path: str = "",
    a0_metrics_path: str = typer.Option("", help="A0 metrics.json, shown next to the result."),
    output_directory: str = "",
    resume_from: str = typer.Option("", help="checkpoint_last.pt (or its directory)."),
    time_limit_hours: float = typer.Option(0.0, help="Stop cleanly between epochs; 0 = none."),
) -> None:
    """Train the Student on stage1_ids, keep the best epoch on stage1_val_ids (P4-T4)."""
    import dataclasses
    import json

    from alce.data import schemas
    from alce.data.bdd_labels import load_bdd_labels
    from alce.data.splits import load_splits
    from alce.features.image_statistics import IMAGE_STATISTICS_SCHEMA
    from alce.train.dataset import FeatureCacheCollection, find_feature_stores
    from alce.train.stage1 import (
        Stage1Settings,
        build_stage1_data,
        summarize_stage1,
        train_stage1,
    )

    try:
        settings = Stage1Settings.from_configuration(variant)
    except KeyError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    overrides = {
        "seed": seed if seed >= 0 else None,
        "epochs": epochs or None,
        "batch_size": batch_size or None,
        "data_loader_workers": data_loader_workers if data_loader_workers >= 0 else None,
    }
    settings = dataclasses.replace(
        settings, **{name: value for name, value in overrides.items() if value is not None}
    )

    roots = [Path(item) for item in feature_cache_directory or []] or [
        configuration.resolve_path("cache")
    ]
    store_paths = find_feature_stores(roots)
    if not store_paths:
        typer.echo(f"no features_shard*.zarr under {[root.as_posix() for root in roots]}", err=True)
        raise typer.Exit(code=1)
    features = FeatureCacheCollection(store_paths)
    for store in features.stores:
        typer.echo(f"feature store {store.path.as_posix()}: {len(store.image_ids)} images")
    if features.duplicate_image_ids:
        typer.echo(
            f"warning: {features.duplicate_image_ids} images appear in two stores "
            "(same shard attached twice?); the first store is used",
            err=True,
        )

    predictions_source = (
        Path(predictions_path) if predictions_path else _default_output_path("yolo_preds.parquet")
    )
    statistics_source = (
        Path(statistics_path)
        if statistics_path
        else _default_output_path("image_statistics.parquet")
    )
    yolo_predictions = schemas.read_parquet(
        predictions_source, schemas.YOLO_PREDICTIONS_SCHEMA
    ).to_pandas()
    image_statistics = schemas.read_parquet(statistics_source, IMAGE_STATISTICS_SCHEMA).to_pandas()
    splits = load_splits()
    try:
        data = build_stage1_data(
            yolo_predictions,
            load_bdd_labels(configuration.resolve_path("bdd_labels")),
            image_statistics,
            splits,
            features,
            features.image_ids,
            settings,
            allow_partial_cache,
        )
    except (KeyError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    typer.echo(
        f"variant {settings.variant}, seed {settings.seed}: train {len(data.training_image_ids)} "
        f"(stage1), validate {len(data.validation_image_ids)} (stage1_val)"
        + (
            f"; {data.images_without_features} images without features skipped"
            if data.images_without_features
            else ""
        )
    )

    first_manifest = features.stores[0].manifest
    run_metadata = {
        "statistics_normalizer": data.normalizer.to_dict(),
        "splits_sha256": splits.sha256,
        "image_statistics_version": image_statistics_version(statistics_source),
        "feature_cache_version": first_manifest.get("feature_cache_version"),
        "yolo_sha256": first_manifest.get("yolo_sha256"),
        "dino_sha256": first_manifest.get("dino_sha256"),
        "git_commit": _git_commit(),
        "partial_cache": allow_partial_cache,
    }
    destination = (
        Path(output_directory)
        if output_directory
        else _default_output_path("stage1") / f"{settings.variant}_seed{settings.seed}"
    )
    run = _start_mlflow_run(
        "student_stage1",
        f"{settings.variant}_seed{settings.seed}",
        settings.to_parameters(),
        {key: str(value) for key, value in run_metadata.items() if key != "statistics_normalizer"},
    )

    def log_epoch(epoch: int, metrics: dict) -> None:
        if run is not None:
            run.log_metrics(
                {name: float(value) for name, value in metrics.items() if value == value},
                step=epoch,
            )

    report = train_stage1(
        data.training_dataset,
        data.validation_dataset,
        settings,
        destination,
        run_metadata,
        device=device,
        resume_from=Path(resume_from) if resume_from else None,
        time_limit_seconds=time_limit_hours * 3600 if time_limit_hours else None,
        on_epoch_end=log_epoch,
        progress=typer.echo,
    )
    if run is not None:  # the resumable checkpoint stays out of MLflow (it is 3x the model)
        for name in ("metrics.json", "model_best.pt", "stage1_val_predictions.parquet"):
            if (destination / name).is_file():
                run.log_artifact(str(destination / name))
        run.end_run()
    a0_source = (
        Path(a0_metrics_path) if a0_metrics_path else _default_output_path("a0/metrics.json")
    )
    a0_metrics = (
        json.loads(a0_source.read_text(encoding="utf-8"))["metrics"]
        if a0_source.is_file()
        else None
    )
    typer.echo(summarize_stage1(report, a0_metrics))
    typer.echo(f"wrote model_best.pt, checkpoint_last.pt, metrics.json -> {destination.as_posix()}")


def _git_commit() -> str:
    import subprocess

    # run inside the package: on Kaggle the working directory is not the repository
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).resolve().parent,
    ).stdout.strip()


def _use_mlflow_experiment(mlflow, experiment: str) -> None:
    """Tracking in <mlruns>/mlflow.db (MLflow 3 no longer writes the plain-folder store),
    artifacts in <mlruns>/artifacts/<experiment>. One file to download from Kaggle; open it
    with `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`."""
    directory = configuration.resolve_path("mlruns")
    directory.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(directory / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(
            experiment, artifact_location=(directory / "artifacts" / experiment).as_uri()
        )
    mlflow.set_experiment(experiment)


def _start_mlflow_run(experiment: str, run_name: str, parameters: dict, tags: dict):
    """The mlflow module with an active run, or None when mlflow is not installed."""
    try:
        import mlflow
    except ImportError:
        typer.echo("mlflow not installed (pip install -e '.[train]'): run not logged", err=True)
        return None
    _use_mlflow_experiment(mlflow, experiment)
    mlflow.start_run(run_name=run_name)
    mlflow.log_params(parameters)
    mlflow.set_tags(tags)
    return mlflow


@pilot_app.command("manifest")
def create_pilot_manifest(targets_path: str = "", output_path: str = "") -> None:
    """Lead: assign pilot images to annotators -> configs/pilot_manifest.csv (created once)."""
    from alce.data import schemas
    from alce.data.splits import load_splits
    from alce.pilot.manifest import (
        PilotParameters,
        build_pilot_manifest,
        default_manifest_path,
        summarize_pilot_manifest,
        write_pilot_manifest,
    )

    destination = Path(output_path) if output_path else default_manifest_path()
    if destination.exists():
        typer.echo(f"{destination.as_posix()} exists; the manifest is created once", err=True)
        raise typer.Exit(code=1)
    parameters = PilotParameters.from_configuration()
    splits = load_splits()
    # warm-up: stage1 images with a typical amount of work (5-25 GT boxes)
    source = Path(targets_path) if targets_path else _default_output_path("targets.parquet")
    warmup_candidates = None
    if source.is_file():
        targets = schemas.read_parquet(source, schemas.TARGETS_SCHEMA).to_pandas()
        stage1 = set(splits.stage1_ids)
        warmup_candidates = sorted(
            targets[targets["image_id"].isin(stage1) & targets["n_gt"].between(5, 25)]["image_id"]
        )
    manifest = build_pilot_manifest(splits, parameters, warmup_candidates)
    checksum = write_pilot_manifest(manifest, destination)
    typer.echo(f"wrote {len(manifest)} rows -> {destination.as_posix()}")
    typer.echo(summarize_pilot_manifest(manifest, parameters.images_per_job))
    typer.echo(f"next: set pilot.expected_sha256: {checksum} in configs/data.yaml, then commit")


@pilot_app.command("package")
def build_pilot_packages(
    annotator: str = typer.Option("", help="One annotator; empty = all annotators."),
    output_directory: str = "",
    predictions_path: str = "",
) -> None:
    """Lead: one zip per annotator (ordered images + pre-labels) to send to members."""
    from alce.data import schemas
    from alce.pilot.manifest import PilotParameters, load_pilot_manifest
    from alce.pilot.package import build_annotator_package, zip_package

    parameters = PilotParameters.from_configuration()
    manifest = load_pilot_manifest()
    annotators = [annotator] if annotator else list(parameters.annotators)
    destination = (
        Path(output_directory) if output_directory else _default_output_path("pilot_packages")
    )
    source = (
        Path(predictions_path) if predictions_path else _default_output_path("yolo_preds.parquet")
    )
    predictions = schemas.read_parquet(source, schemas.YOLO_PREDICTIONS_SCHEMA)
    for name in annotators:
        package_directory = build_annotator_package(
            manifest,
            name,
            configuration.resolve_path("bdd_images"),
            predictions,
            destination,
            parameters.images_per_job,
            parameters.cvat_server_version,
        )
        archive = zip_package(package_directory)
        size_megabytes = archive.stat().st_size / 2**20
        typer.echo(f"{name}: {archive.as_posix()} ({size_megabytes:.0f} MB)")


@cvat_app.command("check")
def check_cvat() -> None:
    """Member: is your local CVAT the right version with analytics on?"""
    from alce.pilot.cvat_setup import check_cvat_server, connect_to_cvat
    from alce.pilot.manifest import PilotParameters

    expected_version = PilotParameters.from_configuration().cvat_server_version
    with connect_to_cvat() as client:
        problems = check_cvat_server(client, expected_version)
        user = client.api_client.users_api.retrieve_self()[0]
    if problems:
        for problem in problems:
            typer.echo(f"PROBLEM: {problem}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"OK: CVAT {expected_version}, analytics on, logged in as '{user.username}'")


@cvat_app.command("setup")
def setup_cvat_tasks(
    package: str = typer.Option(..., help="Unzipped package folder from the lead."),
    limit: int = typer.Option(0, help="Dry run: only the first N images per task (-test)."),
) -> None:
    """Member: create your warm-up / correct / manual tasks in your local CVAT."""
    from alce.pilot.cvat_setup import check_cvat_server, connect_to_cvat, create_pilot_tasks
    from alce.pilot.package import read_package_information

    information = read_package_information(Path(package))
    with connect_to_cvat() as client:
        problems = check_cvat_server(client, information.cvat_server_version)
        if problems:
            for problem in problems:
                typer.echo(f"PROBLEM: {problem}", err=True)
            raise typer.Exit(code=1)
        for line in create_pilot_tasks(client, Path(package), limit or None):
            typer.echo(line)


@cvat_app.command("delete")
def delete_cvat_tasks(
    package: str = typer.Option(..., help="Package folder (gives the annotator name)."),
    test: bool = typer.Option(False, help="Delete only the -test tasks of a dry run."),
) -> None:
    """Member: delete your pilot tasks (only tasks named alce-pilot-<you>-...)."""
    from alce.pilot.cvat_setup import connect_to_cvat, delete_pilot_tasks
    from alce.pilot.package import read_package_information

    annotator = read_package_information(Path(package)).annotator
    with connect_to_cvat() as client:
        deleted = delete_pilot_tasks(client, annotator, test=test)
    typer.echo(f"deleted {len(deleted)} task(s): {deleted}")


@cvat_app.command("export-times")
def export_cvat_times(
    package: str = typer.Option(..., help="Package folder (gives the annotator name)."),
    test: bool = typer.Option(False, help="Use the -test tasks of a dry run."),
    show_images: bool = typer.Option(False, help="Print the seconds of every image."),
    output_path: str = "",
) -> None:
    """Member: per-image seconds from your CVAT event log -> cvat_times_<you>.parquet."""
    import pandas as pd

    from alce.data import schemas
    from alce.pilot.cvat_setup import connect_to_cvat, find_tasks, task_name
    from alce.pilot.export_times import (
        TimeMeasurementParameters,
        build_times_table,
        compute_frame_times,
        describe_task,
        download_task_events,
        read_events_csv,
        summarize_times,
        working_seconds_by_job,
    )
    from alce.pilot.manifest import read_manifest_csv
    from alce.pilot.package import (
        MANIFEST_FILE_NAME,
        TASK_KINDS,
        image_id_from_packaged_file_name,
        read_package_information,
    )

    package_directory = Path(package)
    information = read_package_information(package_directory)
    annotator = information.annotator
    manifest_rows = read_manifest_csv(
        (package_directory / MANIFEST_FILE_NAME).read_text(encoding="utf-8")
    )
    parameters = TimeMeasurementParameters.from_configuration()
    events_directory = _default_output_path("cvat_events")  # raw CSVs hold e-mails: keep local
    destination = (
        Path(output_path)
        if output_path
        else _default_output_path(f"cvat_times_{annotator}.parquet")
    )
    tables = []
    with connect_to_cvat() as client:
        names = {task_name(annotator, kind, test=test): kind for kind in TASK_KINDS}
        tasks = sorted(find_tasks(client, set(names)), key=lambda task: task.id)
        if not tasks:
            typer.echo(f"no tasks named {sorted(names)} in this CVAT", err=True)
            raise typer.Exit(code=1)
        for task in tasks:
            kind = names[task.name]
            events_path = download_task_events(
                client, task.id, events_directory / f"{task.name}_events.csv"
            )
            events = read_events_csv(events_path)
            jobs, frame_file_names = describe_task(task)
            frame_times = compute_frame_times(events, jobs, parameters)
            table = build_times_table(
                frame_times, frame_file_names, manifest_rows, annotator, kind, parameters
            )
            tables.append(table)
            working = working_seconds_by_job(events)
            typer.echo(f"{task.name}: {len(table)} images measured")
            for position, job in enumerate(jobs, start=1):
                job_rows = table[table["job_id"] == job.job_id]
                state = "finished" if job.is_completed else "not finished"
                typer.echo(
                    f"  job {position} ({state}): {len(job_rows)} images, "
                    f"{job_rows['active_seconds'].sum():.1f} s per-image sum, "
                    f"CVAT working_time {working.get(job.job_id, 0.0):.1f} s"
                )
            if show_images:
                frame_by_image = {
                    image_id_from_packaged_file_name(name): frame
                    for frame, name in frame_file_names.items()
                }
                for row in table.itertuples(index=False):
                    typer.echo(
                        f"    frame {frame_by_image[row.image_id]:>4}  {row.image_id}  "
                        f"{row.active_seconds:7.1f} s  actions {row.n_actions:>3}  "
                        f"visits {row.n_visits}  {row.exclude_reason or ''}"
                    )
    table = pd.concat(tables, ignore_index=True)
    schemas.write_parquet(
        schemas.pandas_to_table(table, schemas.CVAT_TIMES_SCHEMA),
        destination,
        schemas.CVAT_TIMES_SCHEMA,
        extra_metadata={
            "annotator": annotator,
            "manifest_sha256": information.manifest_sha256,
            "test_tasks": str(test),
            **{key: str(value) for key, value in parameters.__dict__.items()},
        },
    )
    typer.echo(summarize_times(table))
    typer.echo(f"wrote {len(table)} rows -> {destination.as_posix()} (send this file to the lead)")


@pilot_app.command("merge-times")
def merge_cvat_times(
    input_directory: str = typer.Option("", help="Folder with cvat_times_<name>.parquet files."),
    output_path: str = "",
) -> None:
    """Lead: merge the members' cvat_times_<name>.parquet -> cvat_times.parquet."""
    import pyarrow.parquet as parquet

    from alce.data import schemas
    from alce.pilot.export_times import merge_annotator_times, summarize_times
    from alce.pilot.manifest import PilotParameters, load_pilot_manifest

    source = Path(input_directory) if input_directory else _default_output_path("cvat_times")
    destination = Path(output_path) if output_path else _default_output_path("cvat_times.parquet")
    paths = sorted(source.glob("cvat_times_*.parquet"))
    if not paths:
        typer.echo(f"no cvat_times_*.parquet in {source.as_posix()}", err=True)
        raise typer.Exit(code=1)
    expected_sha256 = PilotParameters.from_configuration().expected_sha256
    manifest = load_pilot_manifest()
    measurement_keys = set(
        zip(manifest["image_id"], manifest["annotator"], manifest["branch"], strict=True)
    )
    tables = []
    for path in paths:
        metadata = parquet.read_schema(path).metadata or {}
        if metadata.get(b"manifest_sha256", b"").decode() != expected_sha256:
            typer.echo(f"{path.name}: exported from another pilot manifest", err=True)
            raise typer.Exit(code=1)
        if metadata.get(b"test_tasks", b"False").decode() == "True":
            typer.echo(f"{path.name}: comes from -test tasks, not the pilot", err=True)
            raise typer.Exit(code=1)
        table = schemas.read_parquet(path, schemas.CVAT_TIMES_SCHEMA).to_pandas()
        unknown = (
            set(zip(table["image_id"], table["annotator"], table["branch"], strict=True))
            - measurement_keys
        )
        if unknown:
            typer.echo(f"{path.name}: {len(unknown)} rows not in the pilot manifest", err=True)
            raise typer.Exit(code=1)
        tables.append(table)
        typer.echo(f"{path.name}: {len(table)} rows")
    try:
        merged = merge_annotator_times(tables)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    schemas.write_parquet(
        schemas.pandas_to_table(merged, schemas.CVAT_TIMES_SCHEMA),
        destination,
        schemas.CVAT_TIMES_SCHEMA,
        extra_metadata={"manifest_sha256": expected_sha256, "source_files": len(paths)},
    )
    typer.echo(summarize_times(merged))
    typer.echo(f"wrote {len(merged)} rows -> {destination.as_posix()}")


@vlm_app.command("run-teacher")
def run_vlm_teacher(
    shard: str = typer.Option("1/1", help="i/N, 1-based: this run's share of the images."),
    resume_from: list[str] | None = typer.Option(  # noqa: B008 (typer default)
        None, help="Partial outputs of earlier sessions (repeatable); copied in, then skipped."
    ),
    time_limit_hours: float = typer.Option(0.0, help="Stop cleanly after this; 0 = no limit."),
    image_limit: int = typer.Option(0, help="Dry run: only the first N images of the shard."),
    model_name: str = typer.Option("", help="Dry run with another model; empty = config."),
    output_path: str = "",
) -> None:
    """VLM teacher on the BDD images -> vlm_labels_shard<i>of<N>.jsonl, resumable (P2-T3)."""
    import dataclasses
    import platform
    import subprocess
    from datetime import UTC, datetime

    from alce.vlm.prompt import PROMPT_VERSION, prompt_sha256
    from alce.vlm.run_teacher import (
        TeacherOutputFile,
        TeacherParameters,
        choose_extra_sample_image_ids,
        parameters_as_dict,
        parse_shard,
        plan_teacher_requests,
        run_teacher,
        select_shard_image_ids,
        write_run_metadata,
    )
    from alce.vlm.teacher_backends import load_teacher_backend

    try:
        shard_index, shard_count = parse_shard(shard)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    parameters = TeacherParameters.from_configuration()
    if model_name:
        parameters = dataclasses.replace(parameters, model_name=model_name)
    images_directory = configuration.resolve_path("bdd_images")
    all_image_ids = sorted(path.stem for path in images_directory.glob("*.jpg"))
    if not all_image_ids:
        typer.echo(f"no images in {images_directory.as_posix()}", err=True)
        raise typer.Exit(code=1)
    shard_image_ids = select_shard_image_ids(all_image_ids, shard_index, shard_count)
    if image_limit:
        shard_image_ids = shard_image_ids[:image_limit]
    extra_image_ids = choose_extra_sample_image_ids(
        all_image_ids, parameters.extra_sample_image_count, parameters.seed
    )
    requests = plan_teacher_requests(
        shard_image_ids, extra_image_ids, parameters.extra_samples_per_image
    )

    def photo(image_id: str) -> str:
        return str(images_directory / f"{image_id}.jpg")

    destination = (
        Path(output_path)
        if output_path
        else _default_output_path(f"vlm_labels_shard{shard_index}of{shard_count}.jsonl")
    )
    try:
        output = TeacherOutputFile(
            destination, [Path(path) for path in resume_from or []], parameters.model_name
        )
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    git_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    write_run_metadata(
        destination.with_suffix(".meta.json"),
        {
            "shard": shard,
            "parameters": parameters_as_dict(parameters),
            "prompt_version": PROMPT_VERSION,
            "prompt_sha256": prompt_sha256(),
            "git_commit": git_commit,
            "platform": platform.platform(),
            "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )
    typer.echo(
        f"shard {shard}: {len(shard_image_ids)} images, {len(requests)} requests "
        f"({len(output.done)} already done, {output.copied_line_count} copied from "
        f"--resume-from) -> {destination.as_posix()}"
    )
    if len(output.done & set(requests)) == len(requests):
        typer.echo("nothing left to do")
        return
    backend = load_teacher_backend(
        parameters.backend, parameters.model_name, parameters.quantization, parameters.max_pixels
    )
    report = run_teacher(
        requests,
        backend,
        photo,
        output,
        parameters,
        time_limit_seconds=time_limit_hours * 3600 if time_limit_hours else None,
        progress=typer.echo,
    )
    remaining = len(requests) - len(output.done & set(requests))
    typer.echo(
        f"wrote {report.written} answers ({report.valid} valid) in {report.seconds / 3600:.2f} h; "
        f"{remaining} requests left"
        + (" (stopped by --time-limit-hours: resume next session)" if remaining else "")
    )


@vlm_app.command("merge-teacher")
def merge_vlm_teacher(
    input_directory: str = typer.Option("", help="Folder with vlm_labels_shard*.jsonl files."),
    output_path: str = "",
) -> None:
    """Join teacher shard files -> vlm_labels.jsonl and report validity."""
    import json

    from alce.vlm.run_teacher import merge_teacher_outputs

    source = Path(input_directory) if input_directory else configuration.resolve_path("outputs")
    destination = Path(output_path) if output_path else _default_output_path("vlm_labels.jsonl")
    paths = sorted(source.glob("vlm_labels_shard*.jsonl"))
    if not paths:
        typer.echo(f"no vlm_labels_shard*.jsonl in {source.as_posix()}", err=True)
        raise typer.Exit(code=1)
    try:
        lines, summary = merge_teacher_outputs(paths)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    destination.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    for path in paths:
        typer.echo(f"  {path.name}")
    typer.echo(json.dumps(summary, indent=1))
    typer.echo(f"wrote {len(lines)} lines -> {destination.as_posix()}")


def image_statistics_version(path: Path) -> str:
    import pyarrow.parquet as parquet

    metadata = parquet.read_schema(path).metadata or {}
    return metadata.get(b"image_statistics_version", b"?").decode()


def _log_a0_to_mlflow(run_record: dict, artifact_directory: Path) -> None:
    try:
        import mlflow
    except ImportError:
        typer.echo("mlflow not installed (pip install -e '.[train]'): run not logged", err=True)
        return
    import subprocess

    _use_mlflow_experiment(mlflow, "a0_lightgbm")
    git_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    with mlflow.start_run():
        mlflow.log_params(run_record["parameters"])
        mlflow.set_tags(
            {
                "git_commit": git_commit,
                "splits_sha256": run_record["splits_sha256"],
                "image_statistics_version": run_record["image_statistics_version"],
            }
        )
        for target_name in ("q_proxy", "t_proxy"):
            for metric_name, value in run_record["metrics"][target_name].items():
                mlflow.log_metric(f"{target_name}_{metric_name}", value)
        mlflow.log_artifacts(str(artifact_directory))


if __name__ == "__main__":
    app()
