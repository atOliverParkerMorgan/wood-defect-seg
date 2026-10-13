"""`wood-seg annotate rot …` commands, registered on the annotation CLI."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

PROBS = Path("data/annotation/rot_probs")


def register(app: typer.Typer) -> None:
    @app.command("rot-probs")
    def rot_probs(
        index: int = typer.Option(..., help="0-9: Dataset002 folds 0-4, then Dataset011 folds 31-35 (Slurm array index)."),
        images: Path = typer.Option(Path("data/raw/images")),
        out: Path = typer.Option(PROBS),
        npp: int = typer.Option(1, help="nnU-Net preprocessing workers."),
        nps: int = typer.Option(1, help="nnU-Net export workers (probabilities of a part take several GB)."),
    ) -> None:
        """GPU: re-predict the annotated parts a fold held out, keeping rot/knot/crack probability maps."""
        from wood_seg.annotation.cli import PAIR
        from wood_seg.annotation.rot import probs

        jobs = probs.fold_jobs(PAIR)
        if not 0 <= index < len(jobs):
            raise typer.BadParameter(f"index {index} outside 0..{len(jobs) - 1}")
        spec, fold = jobs[index]
        done = probs.run_fold(spec, fold, images, out, npp=npp, nps=nps)
        typer.echo(f"[rot-probs] {spec} fold {fold}: {len(done)} parts -> {out}")

    @app.command("rot-stage2")
    def rot_stage2(
        index: int = typer.Option(..., help="0..61: voter-major, logs sorted (Slurm array index)."),
        cases_root: Path = typer.Option(Path("data/annotation/cases")),
        out: Path = typer.Option(Path("data/annotation/rot_stage2")),
    ) -> None:
        """GPU stage 2: re-predict one log with one voter's ensemble, without the rot→crack rule."""
        import json

        from wood_seg.annotation.cli import PAIR
        from wood_seg.annotation.rot import stage2

        jobs = stage2.jobs(cases_root, PAIR)
        if not 0 <= index < len(jobs):
            raise typer.BadParameter(f"index {index} outside 0..{len(jobs) - 1}")
        spec, _, case = jobs[index]
        meta = json.loads((Path(cases_root) / case / "meta.json").read_text())
        typer.echo(f"[rot-stage2] {spec} {case}: {stage2.run(spec, case, Path(meta['ct']), out)}")

    @app.command("rot-stage2-finish")
    def rot_stage2_finish(
        index: Optional[int] = typer.Option(None, help="Only the log at this position (Slurm array index)."),
        only: Optional[str] = typer.Option(None, help="Only this log."),
        cases_root: Path = typer.Option(Path("data/annotation/cases")),
        out: Path = typer.Option(Path("data/annotation/rot_stage2")),
    ) -> None:
        """Check a log's raw labelmaps against its stored voters; if they match, set meta["raw_voters"]."""
        from wood_seg.annotation.bark.commands import _select
        from wood_seg.annotation.cli import PAIR
        from wood_seg.annotation.rot import pipeline, stage2

        for job in _select(pipeline.jobs(cases_root, False, Path("."), Path("."), with_human=False), index, only):
            rep = stage2.finish(Path(job["out"]), PAIR, out)
            short = {k: {a: v[a] for a in ("agree_with_stored", "q3_crack_to_rot_voxels") if a in v}
                     for k, v in rep.get("voters", {}).items()}
            typer.echo(f"[rot-stage2-finish] {rep['case']}: ok {rep['ok']} {short or rep.get('reason')}")

    register_levels(app)


def _rot_dirs(cases_root: Path, gold_root: Path):
    """(case folder, is_gold) for every log or annotated part with rot/objects.json; annotated first."""
    out = [(d, True) for d in sorted(Path(gold_root).iterdir()) if (d / "rot" / "objects.json").exists()] \
        if Path(gold_root).is_dir() else []
    out += [(d, False) for d in sorted(Path(cases_root).iterdir()) if (d / "rot" / "objects.json").exists()]
    return out


def register_levels(app: typer.Typer) -> None:
    from wood_seg.annotation.rot.choose import HUMAN
    from wood_seg.annotation.rot.pipeline import GOLD_ROOT

    @app.command("rot")
    def rot(
        index: Optional[int] = typer.Option(None, help="Only the log at this position (Slurm array index)."),
        only: Optional[str] = typer.Option(None, help="Only this log or part."),
        gold: bool = typer.Option(False, help="The 21 annotated parts (held-out voters, Q3 convention)."),
        cases_root: Path = typer.Option(Path("data/annotation/cases")),
        images: Path = typer.Option(Path("data/raw/images")),
        labels: Path = typer.Option(Path("data/raw/labels")),
        gold_root: Path = typer.Option(GOLD_ROOT),
        probs_root: Path = typer.Option(PROBS),
    ) -> None:
        """Rot levels (core / wide / soft), objects, their kinds and the review images, per log."""
        from wood_seg.annotation.bark.commands import _select
        from wood_seg.annotation.rot import pipeline

        for job in _select(pipeline.jobs(cases_root, gold, images, labels, gold_root, probs_root), index, only):
            meta = pipeline.run_job(job)
            typer.echo(f"[rot] {job['case']}: {meta['n_objects']} objects, proposed {meta['proposed']}, "
                       f"convention {meta['convention']}, soft {meta['has_soft']}"
                       + (f", Dice vs gold {meta['score']}" if "score" in meta else ""))

    @app.command("rot-apply")
    def rot_apply(
        index: Optional[int] = typer.Option(None, help="Only the log at this position (Slurm array index)."),
        only: Optional[str] = typer.Option(None, help="Only this log."),
        cases_root: Path = typer.Option(Path("data/annotation/cases")),
    ) -> None:
        """Rebuild a log's final labels (component decisions, rot levels, bark layer, label 7)."""
        from wood_seg.annotation.bark.commands import _select
        from wood_seg.annotation.cli import _apply_case
        from wood_seg.annotation.rot import pipeline

        for job in _select(pipeline.jobs(cases_root, False, Path("."), Path("."), with_human=False), index, only):
            _apply_case(Path(job["out"]), [], [], 0.7)

    @app.command("rot-gold-fix")
    def rot_gold_fix(
        log: str = typer.Option("dub_37", help="The annotated log whose CVAT rot the rule checks (Q5)."),
        images: Path = typer.Option(Path("data/raw/images")),
        labels: Path = typer.Option(Path("data/raw/labels")),
        write_gold: bool = typer.Option(True, "--write/--dry-run", help="Write the fix into data/raw/labels_bark_v2/."),
    ) -> None:
        """Q5: remove the CVAT rot on surface stubs and on the band under the bark from the gold v2 rot."""
        import numpy as np

        from wood_seg.annotation import volumes
        from wood_seg.annotation.cli import PAIR, _held_out_prediction
        from wood_seg.annotation.rot import gold_fix
        from wood_seg.annotation.rot.pipeline import GOLD_V2
        from wood_seg.postprocessing.rules import postprocess

        for p in sorted(Path(labels).glob(f"{log}_part*.nii.gz")):
            case = p.name[: -len(".nii.gz")]
            voters = [postprocess(volumes.load(_held_out_prediction(s, case), np.uint8).data,
                                  rot_convention="enclosed")[0] for s in PAIR]
            layer = Path("data/annotation/gold_bark") / case / "bark" / "layer.nii.gz"
            doc = gold_fix.run_case(case, voters, p, GOLD_V2 / p.name, layer, write_gold=write_gold)
            typer.echo(f"[rot-gold-fix] {case}: {len(doc['removed'])} components, {doc['removed_mm3']:.0f} of "
                       f"{doc['gold_rot_mm3_before']:.0f} mm3 rot removed")

    @app.command("rot-report")
    def rot_report(
        cases_root: Path = typer.Option(Path("data/annotation/cases")),
        gold_root: Path = typer.Option(GOLD_ROOT),
        human: Path = typer.Option(HUMAN),
        out: Path = typer.Option(Path("data/annotation/rot_review")),
    ) -> None:
        """The review page: per log a level, the log's largest objects, and the spot checks."""
        from wood_seg.annotation.rot import report

        n = report.build(_rot_dirs(cases_root, gold_root), human, out)
        typer.echo(f"[rot-report] {n} logs -> {out / 'index.html'}")

    @app.command("rot-score")
    def rot_score(
        gold_root: Path = typer.Option(GOLD_ROOT),
        human: Path = typer.Option(HUMAN),
        labels: Path = typer.Option(Path("data/raw/labels")),
    ) -> None:
        """Rot Dice of each level, the proposal and your choices on the annotated parts (vs gold v2)."""
        from wood_seg.annotation.rot import report

        typer.echo(report.score(gold_root, human, labels))
