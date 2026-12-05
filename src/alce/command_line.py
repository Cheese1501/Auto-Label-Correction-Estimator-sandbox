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


if __name__ == "__main__":
    app()
