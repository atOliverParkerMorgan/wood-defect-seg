"""`wood-seg` command-line interface — one entry point for the whole pipeline.

    wood-seg prepare  --images ... --labels ...     # build nnUNet_raw + dataset.json
    wood-seg split-volumes                            # optional longitudinal sub-volumes
    wood-seg plan                                     # ResEnc-L plan + preprocess
    wood-seg gen-splits                               # leave-one-log-out folds
    wood-seg train --fold 0                           # train the wood-defect model
    wood-seg predict --input LOG --output DIR         # predict + 3D Slicer export
    wood-seg postprocess --input ... --output ...     # rule-based cleanup
    wood-seg evaluate --pred-dir ... --gt-dir ...     # Dice/IoU (+ HD95/ASSD)
    wood-seg register-trainer                          # install trainer into nnU-Net
    wood-seg smoke-test                                # tiny synthetic end-to-end check
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Optional

import typer

from wood_seg import config
from wood_seg.env import ensure_env, nnunet_dirs

app = typer.Typer(add_completion=False, help="nnU-Net pipeline for wood-defect CT segmentation.")


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _prep_env() -> None:
    ensure_env()
    d = config.config_dir()
    if d:
        os.environ["WOODSEG_CONFIG_DIR"] = str(d)


def _run(cmd) -> None:
    printable = " ".join(str(c) for c in cmd)
    typer.echo(f"[cmd] {printable}")
    subprocess.run([str(c) for c in cmd], check=True, env=os.environ.copy())


def _preprocessed_dataset_dir(dataset_id: int) -> Optional[Path]:
    base = nnunet_dirs()["nnUNet_preprocessed"]
    matches = sorted(base.glob(f"Dataset{dataset_id:03d}_*"))
    return matches[0] if matches else None


def _apply_experiment(experiment: str) -> str:
    """Point configs at ``experiments/<name>`` and return the alias trainer name."""
    from wood_seg.training.register import register_experiment

    base = config.experiments_dir()
    exp_dir = (base / experiment) if base else None
    if exp_dir is None or not exp_dir.is_dir():
        known = sorted(p.name for p in base.iterdir() if p.is_dir()) if base else []
        typer.echo(f"[experiment] not found: {experiment!r}. Known: {', '.join(known) or '(none)'}")
        raise typer.Exit(1)
    os.environ["WOODSEG_CONFIG_DIR"] = str(exp_dir)
    typer.echo(f"[experiment] {experiment}: configs from {exp_dir}")
    return register_experiment(experiment)


# --------------------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------------------
@app.command()
def prepare(
    images: Path = typer.Option(..., help="Directory of CT volumes (NIfTI or DICOM series/zip)."),
    labels: Path = typer.Option(..., help="Directory of label NIfTI or Slicer .seg.nrrd files."),
) -> None:
    """Build the nnU-Net raw dataset from (image, label) pairs."""
    _prep_env()
    from wood_seg.data.prepare import prepare_dataset

    prepare_dataset(images, labels)


@app.command("split-volumes")
def split_volumes(
    n_splits: int = typer.Option(5), overlap: int = typer.Option(10),
    split_axis: str = typer.Option("auto"),
) -> None:
    """Split the dataset into overlapping longitudinal sub-volumes (enlarge the pool)."""
    _prep_env()
    from wood_seg.data.split_volumes import split_dataset

    raw = nnunet_dirs()["nnUNet_raw"]
    src = raw / config.DATASET_FOLDER
    dst = raw / f"Dataset{config.DATASET_ID + 1:03d}_{config.DATASET_NAME}Split"
    split_dataset(src, dst, n_splits=n_splits, overlap_slices=overlap, split_axis=split_axis)


@app.command("gen-splits")
def gen_splits(dataset_id: int = typer.Option(config.DATASET_ID)) -> None:
    """Write a leave-one-log-out ``splits_final.json``."""
    _prep_env()
    from wood_seg.data.splits import write_leave_one_log_out_splits

    d = _preprocessed_dataset_dir(dataset_id)
    if d is None:
        typer.echo("No preprocessed dataset found — run `wood-seg plan` first.")
        raise typer.Exit(1)
    write_leave_one_log_out_splits(d)


@app.command("register-trainer")
def register_trainer_cmd() -> None:
    """Install ``nnUNetTrainerWoodDefect`` into the nnU-Net package."""
    from wood_seg.training.register import register_trainer

    register_trainer()


@app.command()
def plan(
    dataset_id: int = typer.Option(config.DATASET_ID),
    planner: Optional[str] = typer.Option(None, help="Default: ResEnc-L from configs."),
    plans: Optional[str] = typer.Option(None),
    configuration: str = typer.Option("3d_fullres", help="Space-separated for cascade."),
    verify: bool = typer.Option(True, help="Verify dataset integrity."),
    np: Optional[int] = typer.Option(
        None, help="Preprocessing worker processes per config. Lower it (e.g. 1) to cut "
                   "peak RAM / concurrent disk writes if preprocessing crashes."
    ),
) -> None:
    """Run nnU-Net planning + preprocessing (ResEnc-L by default)."""
    _prep_env()
    from wood_seg.config import load_settings

    s = load_settings()
    planner = planner or s.train.planner
    plans = plans or s.train.plans
    configs = configuration.split()
    cmd = ["nnUNetv2_plan_and_preprocess", "-d", dataset_id, "-c", *configs,
           "-pl", planner, "-overwrite_plans_name", plans]
    if np is not None:
        # nnU-Net expects one -np value per configuration.
        cmd += ["-np", *([str(np)] * len(configs))]
    if verify:
        cmd.append("--verify_dataset_integrity")
    _run(cmd)


@app.command()
def train(
    fold: str = typer.Option("0"),
    dataset_id: int = typer.Option(config.DATASET_ID),
    configuration: Optional[str] = typer.Option(None),
    plans: Optional[str] = typer.Option(None),
    trainer: str = typer.Option("nnUNetTrainerWoodDefect"),
    device: str = typer.Option("cuda"),
    auto_splits: bool = typer.Option(True, help="Write leave-one-log-out splits if missing."),
    continue_training: bool = typer.Option(False, "--continue", help="Resume from checkpoint."),
    experiment: Optional[str] = typer.Option(
        None, help="Config-override dir under experiments/. Implies a per-experiment trainer name."
    ),
) -> None:
    """Train the wood-defect model."""
    _prep_env()
    from wood_seg.config import load_settings
    from wood_seg.training.register import register_trainer

    if experiment:
        trainer = _apply_experiment(experiment)
    else:
        register_trainer()
    s = load_settings()
    configuration = configuration or s.train.configuration
    plans = plans or s.train.plans

    if auto_splits:
        d = _preprocessed_dataset_dir(dataset_id)
        if d and not (d / "splits_final.json").exists():
            from wood_seg.data.splits import write_leave_one_log_out_splits

            try:
                write_leave_one_log_out_splits(d)
            except Exception as exc:
                typer.echo(f"[train] auto-splits skipped: {exc}")

    cmd = ["nnUNetv2_train", dataset_id, configuration, fold, "-tr", trainer, "-p", plans, "-device", device]
    if continue_training:
        cmd.append("--c")
    _run(cmd)


@app.command()
def predict(
    input: Path = typer.Option(..., help="Raw log: NIfTI or DICOM series/zip."),
    output: Path = typer.Option(..., help="Output directory."),
    fold: str = typer.Option("0"),
    configuration: Optional[str] = typer.Option(None),
    plans: Optional[str] = typer.Option(None),
    trainer: str = typer.Option("nnUNetTrainerWoodDefect"),
    checkpoint: Optional[str] = typer.Option(None),
    postprocess: bool = typer.Option(False, help="Apply rule-based cleanup."),
    slicer: bool = typer.Option(True, help="Export a 3D Slicer .seg.nrrd."),
    experiment: Optional[str] = typer.Option(
        None, help="Predict with the model trained by this experiment (see `wood-seg train`)."
    ),
) -> None:
    """Predict a log and export a 3D Slicer segmentation for correction."""
    _prep_env()
    from wood_seg.inference.predict import predict_log
    from wood_seg.training.register import register_trainer

    if experiment:
        trainer = _apply_experiment(experiment)
    else:
        register_trainer(verbose=False)
    res = predict_log(
        input, output, configuration=configuration, fold=fold, trainer=trainer,
        plans=plans, checkpoint=checkpoint, do_postprocess=postprocess, export_slicer=slicer,
    )
    typer.echo(f"[predict] done: {res}")


@app.command()
def postprocess(
    input: Path = typer.Option(..., help="Prediction .nii.gz or a directory of them."),
    output: Path = typer.Option(...),
) -> None:
    """Apply the rule-based postprocessing."""
    from wood_seg.postprocessing.cli import postprocess_path

    postprocess_path(input, output)


@app.command()
def evaluate(
    pred_dir: Path = typer.Option(...),
    gt_dir: Path = typer.Option(...),
    output: Optional[Path] = typer.Option(None),
    surface: bool = typer.Option(False, help="Also compute HD95 / ASSD."),
) -> None:
    """Compute per-class Dice/IoU (and optional boundary metrics)."""
    from wood_seg.evaluation.metrics import evaluate_folder

    evaluate_folder(pred_dir, gt_dir, output=output, surface=surface)


@app.command("smoke-test")
def smoke_test() -> None:
    """Run a tiny synthetic end-to-end check (prepare -> plan -> train -> predict)."""
    from wood_seg.smoke import run_smoke

    run_smoke()


if __name__ == "__main__":
    app()
