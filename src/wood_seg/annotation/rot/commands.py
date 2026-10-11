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
