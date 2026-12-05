"""Command-line entry point: `alce <command>`."""

from __future__ import annotations

from pathlib import Path

import typer
import yaml

from alce import __version__, config

app = typer.Typer(no_args_is_help=True, help="ALCE — Auto-Label Correction Estimator.")
config_app = typer.Typer(no_args_is_help=True, help="Inspect configs in configs/*.yaml.")
app.add_typer(config_app, name="config")
bdd_app = typer.Typer(no_args_is_help=True, help="BDD100K labels: stats and test fixtures.")
app.add_typer(bdd_app, name="bdd")
yolo_app = typer.Typer(no_args_is_help=True, help="YOLO26 pre-label inference.")
app.add_typer(yolo_app, name="yolo")
targets_app = typer.Typer(no_args_is_help=True, help="Per-image targets (Q_proxy, T_proxy, FN).")
app.add_typer(targets_app, name="targets")


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@config_app.command("list")
def config_list() -> None:
    """List available config names."""
    typer.echo(f"dir: {config.config_dir()}")
    for name in config.list_configs():
        typer.echo(name)


@config_app.command("show")
def config_show(name: str) -> None:
    """Print a loaded config as YAML."""
    try:
        data = config.load_config(name)
    except FileNotFoundError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from e
    typer.echo(yaml.safe_dump(data, sort_keys=False, allow_unicode=True).rstrip())


@config_app.command("paths")
def config_paths() -> None:
    """Print resolved paths for the current ALCE_ENV profile."""
    try:
        paths = config.get_paths()
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from e
    typer.echo(f"env: {config.current_env()}")
    for key, path in paths.items():
        typer.echo(f"{key}: {path.as_posix()}")


@bdd_app.command("stats")
def bdd_stats() -> None:
    """Count images, GT boxes per class and image attributes of the BDD val labels."""
    from alce.data import bdd

    labels = config.resolve_path("bdd_labels")
    images = bdd.load_bdd_labels(labels)
    img_dir = config.resolve_path("bdd_images")
    n_files = sum(1 for _ in img_dir.glob("*.jpg")) if img_dir.is_dir() else 0
    missing = sum(1 for im in images if not (img_dir / im.file_name).is_file())
    counts = bdd.class_counts(images)
    typer.echo(f"labels: {labels.as_posix()}")
    typer.echo(f"images: {len(images)} labelled, {n_files} jpg in {img_dir.as_posix()}")
    typer.echo(f"missing image files: {missing}")
    typer.echo(f"boxes: {sum(counts.values())}")
    for cls, n in counts.items():
        typer.echo(f"  {cls:<14}{n:>8}")
    for attr, dist in bdd.attribute_counts(images).items():
        typer.echo(f"{attr}: {dist}")


@bdd_app.command("make-fixtures")
def bdd_make_fixtures(out: str = "tests/fixtures/bdd", n: int = 20, seed: int = 0) -> None:
    """Copy a deterministic sample of n images + labels into the test fixtures folder."""
    from alce.data import bdd

    ids = bdd.write_fixtures(
        config.resolve_path("bdd_labels"), config.resolve_path("bdd_images"), out, n, seed
    )
    typer.echo(f"wrote {len(ids)} images to {out}")


@yolo_app.command("infer")
def yolo_infer(
    device: str = "cuda",
    batch: int = 16,
    limit: int = 0,
    out: str = "",
) -> None:
    """Run YOLO26 on the BDD val images -> yolo_preds.parquet (both heads)."""
    import torch
    import ultralytics

    from alce.data import schemas
    from alce.data.yolo_infer import YoloRunner, image_ids_digest, run_inference, summarize

    runner = YoloRunner.from_config(device=device)
    paths = sorted(config.resolve_path("bdd_images").glob("*.jpg"))
    if limit:
        paths = paths[:limit]
    ids = [p.stem for p in paths]
    out_path = Path(out) if out else config.resolve_path("outputs") / "yolo_preds.parquet"
    typer.echo(f"{len(paths)} images -> {out_path.as_posix()} (device {device}, batch {batch})")
    table = run_inference(paths, runner, batch_size=batch, progress=True)
    schemas.write_parquet(
        table,
        out_path,
        schemas.YOLO_PREDS,
        extra_metadata={
            "model": runner.weights.name,
            "model_sha256": runner.sha256,
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "device": device,
            "batch": str(batch),
            "tau_pre": str(runner.tau_pre),
            "conf_store": str(runner.conf_store),
            "o2m_nms_iou": str(runner.o2m_nms_iou),
            # images with zero boxes have no rows: record what was processed
            "n_images": str(len(ids)),
            "image_ids_sha256": image_ids_digest(ids),
        },
    )
    typer.echo(summarize(table, runner.tau_pre, ids))


@yolo_app.command("stats")
def yolo_stats(path: str = "") -> None:
    """Summarise an existing yolo_preds.parquet."""
    from alce.data import schemas
    from alce.data.yolo_infer import image_ids_digest, summarize

    p = Path(path) if path else config.resolve_path("outputs") / "yolo_preds.parquet"
    table = schemas.read_parquet(p, schemas.YOLO_PREDS)
    meta = table.schema.metadata
    ids = sorted(q.stem for q in config.resolve_path("bdd_images").glob("*.jpg"))
    if image_ids_digest(ids) != meta.get(b"image_ids_sha256", b"").decode():
        typer.echo(
            "warning: processed image set differs from current bdd_images; "
            "images without boxes cannot be counted",
            err=True,
        )
        ids = None
    typer.echo(summarize(table, float(meta[b"tau_pre"]), ids))


@targets_app.command("build")
def targets_build(yolo: str = "", out: str = "") -> None:
    """Match pre-label boxes to GT -> targets.parquet, then print the distributions."""
    from alce.data import bdd, schemas
    from alce.data.matching import MatchParams
    from alce.data.targets import CostCoefs, build_targets, summarize_targets
    from alce.data.yolo_infer import image_ids_digest

    outputs = config.resolve_path("outputs")
    yolo_path = Path(yolo) if yolo else outputs / "yolo_preds.parquet"
    out_path = Path(out) if out else outputs / "targets.parquet"
    images = bdd.load_bdd_labels(config.resolve_path("bdd_labels"))
    preds = schemas.read_parquet(yolo_path, schemas.YOLO_PREDS)
    meta = preds.schema.metadata
    if meta.get(b"image_ids_sha256", b"").decode() != image_ids_digest(
        [im.image_id for im in images]
    ):
        typer.echo("yolo_preds was not run on exactly the labelled image set", err=True)
        raise typer.Exit(code=1)

    coefs = CostCoefs.from_config()
    table = build_targets(images, preds, MatchParams.from_config(), coefs)
    schemas.write_parquet(
        table,
        out_path,
        schemas.TARGETS,
        extra_metadata={
            "yolo_preds_model_sha256": meta[b"model_sha256"].decode(),
            "tau_pre": meta[b"tau_pre"].decode(),
            "t_proxy_version": coefs.version,
        },
    )
    typer.echo(f"wrote {table.num_rows} rows -> {out_path.as_posix()}")
    typer.echo(summarize_targets(table, images))


if __name__ == "__main__":
    app()
