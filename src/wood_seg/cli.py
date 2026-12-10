"""`wood-seg` command-line interface — one entry point for the whole pipeline.

    wood-seg prepare  --images ... --labels ...     # build nnUNet_raw + dataset.json
    wood-seg split-volumes                            # optional longitudinal sub-volumes
    wood-seg plan                                     # ResEnc-L plan + preprocess
    wood-seg gen-splits                               # leave-one-log-out folds
    wood-seg train --fold 0                           # train the wood-defect model
    wood-seg predict --input LOG --output DIR         # predict + 3D Slicer export
    wood-seg pseudo-label / pseudo-label-one          # predict a directory of logs (resumable) / one log
    wood-seg postprocess --input ... --output ...     # rule-based cleanup
    wood-seg evaluate --pred-dir ... --gt-dir ...     # Dice/IoU (+ HD95/ASSD)
    wood-seg bench-eval / bench-table / bench-compare # benchmark scoring against the gold parts
    wood-seg register-trainer                          # install trainer into nnU-Net
    wood-seg smoke-test                                # tiny synthetic end-to-end check
    wood-seg versions [--markdown|--json]             # label releases, gold versions, models (docs/VERSIONS.md)
    wood-seg --version                                 # package version and the code's git describe
    wood-seg annotate ...                              # agent-reviewed annotation (docs/AGENTIC_ANNOTATION.md)
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import List, Optional

import typer

from wood_seg import config
from wood_seg.env import ensure_env, nnunet_dirs

app = typer.Typer(add_completion=False, help="nnU-Net pipeline for wood-defect CT segmentation.")

from wood_seg.annotation.cli import app as _annotate_app  # noqa: E402

app.add_typer(_annotate_app, name="annotate")


def _version_callback(value: bool) -> None:
    if value:
        from wood_seg import versions

        typer.echo(f"wood-defect-seg {versions.package_version()} (code {versions.code_version()})")
        raise typer.Exit()


@app.callback()
def _main(
    version: bool = typer.Option(False, "--version", callback=_version_callback, is_eager=True,
                                 help="Print the package version and the code's git describe, then exit."),
) -> None:
    """nnU-Net pipeline for wood-defect CT segmentation."""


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
    images: List[Path] = typer.Option(
        ..., help="Directory of CT volumes (NIfTI or DICOM series/zip). Repeatable — "
                  "e.g. gold + pseudo-label dirs; on duplicate case ids the first wins."
    ),
    labels: List[Path] = typer.Option(
        ..., help="Directory of label NIfTI or Slicer .seg.nrrd files. Repeatable."
    ),
    dataset_id: Optional[int] = typer.Option(
        None, help="Override the dataset id (default from configs). Use e.g. 11 for a "
                   "combined gold+pseudo self-training dataset, keeping Dataset001 gold-only."
    ),
    dataset_name: Optional[str] = typer.Option(None, help="Override the dataset name."),
) -> None:
    """Build the nnU-Net raw dataset from (image, label) pairs."""
    _prep_env()
    from wood_seg.data.prepare import prepare_dataset

    prepare_dataset(list(images), list(labels), dataset_id=dataset_id, dataset_name=dataset_name)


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
def gen_splits(
    dataset_id: int = typer.Option(config.DATASET_ID),
    benchmark: bool = typer.Option(False, help="Benchmark folds: leave one gold log out (whole logs always train), "
                                               "then the official split (train whole logs, test all gold parts)."),
) -> None:
    """Write a leave-one-log-out ``splits_final.json``."""
    _prep_env()
    from wood_seg.data.splits import write_benchmark_splits, write_leave_one_log_out_splits

    d = _preprocessed_dataset_dir(dataset_id)
    if d is None:
        typer.echo("No preprocessed dataset found — run `wood-seg plan` first.")
        raise typer.Exit(1)
    (write_benchmark_splits if benchmark else write_leave_one_log_out_splits)(d)


@app.command("bench-eval")
def bench_eval(
    pred_dir: Path = typer.Option(..., help="A model's predictions (<case>.nii.gz)."),
    gold_dir: Optional[Path] = typer.Option(None, help="The gold parts (default: the current gold, configs/versions.json)."),
    out: Path = typer.Option(..., help="Where the result JSON goes (e.g. results/bench/<model>.json)."),
    workers: int = typer.Option(1, help="Cases scored in parallel processes (about 5.6 GB each at most)."),
    ignore_dir: Optional[Path] = typer.Option(None, help="Masks <case>.nii.gz left out of every count (non-zero), e.g. "
                                                       "the v1.0 release's convention masks. Label 7 is always left out."),
) -> None:
    """Score predictions against the gold parts: Dice, surface Dice and clDice per class and log, insect
    detection, Bark surface Dice at the inner-bark tolerance, insect split at the cambium / in the wood, bootstrap
    intervals over logs (evaluation/benchmark.py)."""
    from wood_seg.evaluation import benchmark

    from wood_seg import versions

    r = benchmark.evaluate(pred_dir, gold_dir or versions.gold_dir(), workers=workers, ignore_dir=ignore_dir)
    benchmark.save(r, out)
    typer.echo(benchmark.table({out.stem: r}))


@app.command("bench-table")
def bench_table(results: List[Path] = typer.Argument(..., help="bench-eval result JSONs")) -> None:
    """One markdown table over several models' bench-eval results."""
    import json as _json

    from wood_seg.evaluation import benchmark

    typer.echo(benchmark.table({p.stem: _json.loads(p.read_text()) for p in results}))


@app.command("bench-compare")
def bench_compare(
    base: Path = typer.Argument(..., help="The reference model's bench-eval JSON."),
    others: List[Path] = typer.Argument(..., help="bench-eval JSONs scored against the same gold."),
) -> None:
    """Paired differences against a reference model, log by log (each model minus the reference), with a paired
    bootstrap interval over the logs: the test for 'is this arm better', which side-by-side intervals are not."""
    import json as _json

    from wood_seg.evaluation import benchmark

    typer.echo(benchmark.compare_table(base.stem, _json.loads(base.read_text()),
                                       {p.stem: _json.loads(p.read_text()) for p in others}))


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
    plans_from: Optional[int] = typer.Option(
        None, help="Copy the plans from this dataset id instead of re-planning, then "
                   "preprocess. Guarantees an identical architecture, which "
                   "`train --pretrained-weights` requires (self-training / SSL fine-tune)."
    ),
) -> None:
    """Run nnU-Net planning + preprocessing (ResEnc-L by default)."""
    _prep_env()
    from wood_seg.config import load_settings

    s = load_settings()
    planner = planner or s.train.planner
    plans = plans or s.train.plans
    configs = configuration.split()

    if plans_from is not None:
        # Pretraining flow (nnU-Net docs): fingerprint the new dataset, transplant the
        # existing plans onto it, preprocess with those plans. No re-planning, so the
        # architecture matches and checkpoints transfer cleanly.
        _run(["nnUNetv2_extract_fingerprint", "-d", dataset_id])
        _run(["nnUNetv2_move_plans_between_datasets",
              "-s", plans_from, "-t", dataset_id, "-sp", plans, "-tp", plans])

        # The normal nnUNetv2_plan_experiment step (skipped here — we transplant plans
        # instead of re-planning) is what copies dataset.json into nnUNet_preprocessed.
        # Without it, nnUNetv2_preprocess can't find it. Do the copy ourselves.
        import shutil

        dirs = nnunet_dirs()
        raw_matches = sorted(dirs["nnUNet_raw"].glob(f"Dataset{dataset_id:03d}_*"))
        pre_matches = sorted(dirs["nnUNet_preprocessed"].glob(f"Dataset{dataset_id:03d}_*"))
        if raw_matches and pre_matches:
            src = raw_matches[0] / "dataset.json"
            dst = pre_matches[0] / "dataset.json"
            if src.is_file() and not dst.exists():
                shutil.copyfile(src, dst)
                typer.echo(f"[plan] copied dataset.json -> {dst}")

        cmd = ["nnUNetv2_preprocess", "-d", dataset_id, "-plans_name", plans, "-c", *configs]
        if np is not None:
            cmd += ["-np", *([str(np)] * len(configs))]
        _run(cmd)
        return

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
    pretrained_weights: Optional[Path] = typer.Option(
        None, help="Warm-start from an nnU-Net checkpoint (.pth) — self-training or SSL "
                   "pretraining. The checkpoint's plans must match; see `plan --plans-from`."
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
    if pretrained_weights is not None:
        cmd += ["-pretrained_weights", pretrained_weights]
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
    npp: Optional[int] = typer.Option(
        None, help="nnU-Net preprocessing worker processes. Lower (e.g. 1) to cut peak RAM."
    ),
    nps: Optional[int] = typer.Option(
        None, help="nnU-Net segmentation-export worker processes. Lower (e.g. 1) to cut peak "
                   "RAM — the failure mode to watch for is 'Segmentation export worker died... "
                   "insufficient available CPU RAM', worse with multi-fold ensembles."
    ),
    device: str = typer.Option(
        "cuda", help="cuda or cpu. Switch to cpu (on a high-RAM CPU partition/node) for oversized "
                    "volumes whose CPU-side resample/export step OOMs even on a GPU node."
    ),
    dataset_id: Optional[int] = typer.Option(
        None, help="Dataset whose trained model to predict with (default from configs). Must "
                   "match what you passed to `train` — e.g. 11 for a self-training round, "
                   "otherwise the gold-only Dataset001 model is used."
    ),
    split: int = typer.Option(
        1, help="Predict in N longitudinal chunks and stitch the labels back together "
                "— for a volume whose export/resample step OOMs even alone on a GPU "
                "node (independent of fold count or worker concurrency). Try 2 first."
    ),
    overlap: int = typer.Option(20, help="Voxels of overlap between chunks when --split > 1."),
) -> None:
    """Predict a log and export a 3D Slicer segmentation for correction."""
    _prep_env()
    from wood_seg.training.register import register_trainer

    if experiment:
        trainer = _apply_experiment(experiment)
    else:
        register_trainer(verbose=False)
    if split > 1:
        from wood_seg.inference.chunked_predict import predict_log_chunked

        res = predict_log_chunked(
            input, output, n_splits=split, overlap=overlap,
            configuration=configuration, fold=fold, trainer=trainer,
            plans=plans, do_postprocess=postprocess, export_slicer=slicer,
            num_preprocess_workers=npp, num_export_workers=nps, device=device,
            dataset_id=dataset_id,
        )
    else:
        from wood_seg.inference.predict import predict_log

        res = predict_log(
            input, output, configuration=configuration, fold=fold, trainer=trainer,
            plans=plans, checkpoint=checkpoint, do_postprocess=postprocess, export_slicer=slicer,
            num_preprocess_workers=npp, num_export_workers=nps, device=device,
            dataset_id=dataset_id,
        )
    typer.echo(f"[predict] done: {res}")


@app.command("pseudo-label")
def pseudo_label(
    input_dir: Path = typer.Option(..., help="Directory of raw unlabeled logs (NIfTI, DICOM dir, or .zip)."),
    output: Path = typer.Option(Path("data/pseudo"), help="Output root: per-case predictions plus staged images/ + labels/."),
    fold: str = typer.Option("0", help='Fold(s): "0", "0 1 2 3 4" (5-fold ensemble = best labels), or "all".'),
    trainer: str = typer.Option("nnUNetTrainerWoodDefect"),
    configuration: Optional[str] = typer.Option(None),
    plans: Optional[str] = typer.Option(None),
    postprocess: bool = typer.Option(True, help="Apply rule-based cleanup to each prediction."),
    slicer: bool = typer.Option(True, help="Also export a .seg.nrrd per case for Slicer correction."),
    skip_existing: bool = typer.Option(True, help="Resume: skip cases already predicted."),
    experiment: Optional[str] = typer.Option(
        None, help="Predict with the model trained by this experiment (see `wood-seg train`)."
    ),
    npp: Optional[int] = typer.Option(
        None, help="nnU-Net preprocessing worker processes. Lower (e.g. 1) to cut peak RAM."
    ),
    nps: Optional[int] = typer.Option(
        None, help="nnU-Net segmentation-export worker processes. Lower (e.g. 1) to cut peak "
                   "RAM — multi-fold ensembles (e.g. --fold \"0 1 2 3 4 5\") hold every fold's "
                   "probability map in memory at once and can OOM-kill the export worker."
    ),
    device: str = typer.Option(
        "cuda", help="cuda or cpu. Failed cases (per-case errors are now logged and skipped, "
                    "not fatal to the whole batch) can be retried with --device cpu on a "
                    "high-RAM CPU partition for oversized volumes."
    ),
    dataset_id: Optional[int] = typer.Option(
        None, help="Dataset whose trained model to pseudo-label with (default from configs). "
                   "Must match what you passed to `train`."
    ),
) -> None:
    """Auto-label every unlabeled log — for Slicer correction and/or self-training."""
    _prep_env()
    from wood_seg.inference.pseudo_label import pseudo_label_dir
    from wood_seg.training.register import register_trainer

    if experiment:
        trainer = _apply_experiment(experiment)
    else:
        register_trainer(verbose=False)
    results = pseudo_label_dir(
        input_dir, output, fold=fold, trainer=trainer, configuration=configuration,
        plans=plans, do_postprocess=postprocess, export_slicer=slicer,
        skip_existing=skip_existing, num_preprocess_workers=npp, num_export_workers=nps,
        device=device, dataset_id=dataset_id,
    )
    typer.echo(f"[pseudo-label] done: {len(results)} case(s).")
    typer.echo("[pseudo-label] self-training round (see docs/SELF_TRAINING.md):")
    typer.echo(f"  wood-seg prepare --images data/raw/images --images {output}/images \\")
    typer.echo(f"                   --labels data/raw/labels --labels {output}/labels --dataset-id 11")
    typer.echo("  wood-seg plan --dataset-id 11 --plans-from 1")
    typer.echo("  wood-seg train --dataset-id 11 --fold 0")
    typer.echo("  # to predict with THAT student, pass the same id -- prediction otherwise")
    typer.echo("  # defaults to the gold-only dataset from configs:")
    typer.echo("  #   wood-seg predict --input <log> --output <dir> --dataset-id 11")
    typer.echo("  wood-seg train --fold 0 --pretrained-weights <.../Dataset011_.../fold_0/checkpoint_final.pth>")


@app.command("pseudo-label-one")
def pseudo_label_one_cmd(
    input_dir: Path = typer.Option(..., help="Same directory passed to `pseudo-label` — indexes into its sorted case list."),
    index: int = typer.Option(..., help="0-based index into the sorted case list, e.g. $SLURM_ARRAY_TASK_ID."),
    output: Path = typer.Option(Path("data/pseudo")),
    fold: str = typer.Option("0"),
    trainer: str = typer.Option("nnUNetTrainerWoodDefect"),
    configuration: Optional[str] = typer.Option(None),
    plans: Optional[str] = typer.Option(None),
    postprocess: bool = typer.Option(True),
    slicer: bool = typer.Option(True),
    skip_existing: bool = typer.Option(True),
    experiment: Optional[str] = typer.Option(None),
    npp: Optional[int] = typer.Option(None),
    nps: Optional[int] = typer.Option(None),
    device: str = typer.Option("cuda"),
    split: int = typer.Option(
        1, help="Predict in N longitudinal chunks and stitch the labels back together "
                "— for volumes whose export/resample step OOMs even alone on a GPU "
                "node (independent of fold count or worker concurrency). Try 2 first."
    ),
    overlap: int = typer.Option(20, help="Voxels of overlap between chunks when --split > 1."),
    dataset_id: Optional[int] = typer.Option(
        None, help="Dataset whose trained model to predict with (default from configs)."
    ),
) -> None:
    """Predict ONE case by index — the Slurm-array-friendly form of `pseudo-label`.

    Each array task gets its own fresh process, isolating it from whatever memory
    pressure a prior case in a long single-job loop might have left behind, and lets
    cases predict in parallel instead of one at a time (see scripts/submit_pseudo_array.sh).
    """
    _prep_env()
    from wood_seg.inference.pseudo_label import iter_unlabeled, pseudo_label_one
    from wood_seg.training.register import register_trainer

    cases = list(iter_unlabeled(input_dir))
    if not (0 <= index < len(cases)):
        typer.echo(f"[pseudo-label-one] index {index} out of range (0-{len(cases) - 1})")
        raise typer.Exit(1)
    src = cases[index]

    if experiment:
        trainer = _apply_experiment(experiment)
    else:
        register_trainer(verbose=False)

    res = pseudo_label_one(
        src, output, fold=fold, trainer=trainer, configuration=configuration,
        plans=plans, do_postprocess=postprocess, export_slicer=slicer,
        skip_existing=skip_existing, num_preprocess_workers=npp, num_export_workers=nps,
        device=device, n_splits=split, overlap=overlap, dataset_id=dataset_id,
    )
    typer.echo(f"[pseudo-label-one] ({index}) done: {res}")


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


@app.command("versions")
def versions_cmd(
    markdown: bool = typer.Option(False, "--markdown", help="The table of docs/VERSIONS.md."),
    as_json: bool = typer.Option(False, "--json", help="The whole registry as JSON."),
) -> None:
    """Label releases, gold versions and models (configs/versions.json); the code that is running."""
    import json as _json

    from wood_seg import versions

    if as_json:
        typer.echo(_json.dumps(versions.registry(), indent=2, ensure_ascii=False))
        return
    typer.echo(versions.table())
    if not markdown:
        typer.echo(f"\ncode: {versions.code_version()}  package: {versions.package_version()}")


@app.command("smoke-test")
def smoke_test() -> None:
    """Run a tiny synthetic end-to-end check (prepare -> plan -> train -> predict)."""
    from wood_seg.smoke import run_smoke

    run_smoke()


if __name__ == "__main__":
    app()
