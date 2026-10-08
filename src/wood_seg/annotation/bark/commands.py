"""`wood-seg annotate bark …` commands, registered on the annotation CLI."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import typer

GOLD_ROOT = Path("data/annotation/gold_bark")


def jobs(cases_root: Path, gold: bool, images: Path, labels: Path) -> List[dict]:
    """One job per log (or annotated part), sorted by name."""
    from wood_seg.annotation import scan_range

    out = []
    if gold:
        from wood_seg.annotation.cli import PAIR, _held_out_prediction

        for p in sorted(Path(labels).glob("*.nii.gz")):
            case = p.name[: -len(".nii.gz")]
            out.append({"case": case, "ct": str(Path(images) / f"{case}_0000.nii.gz"),
                        "voters": [str(_held_out_prediction(s, case)) for s in PAIR], "out": str(GOLD_ROOT / case),
                        "label": str(p), "range": None, "window": None})
        return out
    for d in sorted(p for p in Path(cases_root).iterdir() if (p / "meta.json").exists()):
        meta = json.loads((d / "meta.json").read_text())
        doc = scan_range.load_doc(d)
        rng = (int(doc["axis"]), *scan_range.effective_range(doc, d.name)) if doc else None
        out.append({"case": d.name, "ct": meta["ct"], "voters": list(meta["voters"]), "out": str(d), "label": None,
                    "range": rng, "window": meta.get("window")})
    return out


def _select(all_jobs: List[dict], index: Optional[int], only: Optional[str]) -> List[dict]:
    if only is not None:
        hit = [j for j in all_jobs if j["case"] == only]
        if not hit:
            raise typer.BadParameter(f"no log named {only}")
        return hit
    if index is not None:
        if not 0 <= index < len(all_jobs):
            raise typer.BadParameter(f"index {index} outside 0..{len(all_jobs) - 1}")
        return [all_jobs[index]]
    return all_jobs


def _pool(root: Path, case: str):
    import numpy as np

    Xs, ys = [], []
    for p in sorted(Path(root).glob("*/bark/examples.npz")):
        if p.parent.parent.name == case:
            continue
        z = np.load(p)
        Xs.append(z["X"])
        ys.append(z["y"])
    return (np.concatenate(Xs), np.concatenate(ys)) if Xs else None


def _bark_job(job: dict, pool_root: Path, qa: bool) -> None:
    import numpy as np

    from wood_seg.annotation import volumes
    from wood_seg.annotation.bark import pipeline, render, score

    case = job["case"]
    ctv = volumes.load(job["ct"])
    voters = [volumes.load(v, np.uint8).data for v in job["voters"]]
    if job["range"]:
        axis, start, end = job["range"]
    else:
        axis, start, end = volumes.infer_log_axis(ctv.data.shape, ctv.zooms), 0, None
    try:
        res, (X, y) = pipeline.run_log(ctv.data, axis, ctv.zooms, voters, start, end, case=case)
    except ValueError as e:
        if f"< {score.MIN_BARK_EXAMPLES}" not in str(e):
            raise
        pool = _pool(pool_root, case)
        if pool is None:
            raise
        res, (X, y) = pipeline.run_log(ctv.data, axis, ctv.zooms, voters, start, end, pool=pool, case=case)
    out = Path(job["out"]) / "bark"
    res.save(out / "boundary.npz")
    np.savez_compressed(out / "examples.npz", X=X, y=y)
    secs = pipeline.sectors(res, case)
    (out / "sectors.json").write_text(json.dumps(secs, indent=1))
    window = job["window"] or np.percentile(ctv.data[::4, ::4, ::4], [1, 99.5]).tolist()
    if qa:
        render.qa_image(ctv.data, res, out / "qa.png", case, window)
    extra = ""
    if job["label"]:
        gold = volumes.load(job["label"], np.uint8).data == 4
        mask = pipeline.bark_mask(ctv.data, res, res.depth["A"], case)
        sel = [slice(None)] * 3
        sel[axis] = res.slices
        a, g = mask[tuple(sel)], gold[tuple(sel)]
        dice = float(2 * (a & g).sum() / max(a.sum() + g.sum(), 1))
        (out / "sanity.json").write_text(json.dumps({"dice_A_vs_cvat": round(dice, 4)}))
        extra = f", Dice A vs CVAT {dice:.3f}"
    disputed = sum(s["disputed"] for s in secs)
    typer.echo(f"[bark] {case}: {len(res.slices)} slices, {len(secs)} sectors, {disputed} disputed"
               f"{', pooled' if res.pooled else ''}{extra}")


def register(app: typer.Typer) -> None:
    @app.command("bark")
    def bark(
        index: Optional[int] = typer.Option(None, help="Process only the log at this position (Slurm array index)."),
        only: Optional[str] = typer.Option(None, help="Process only this log."),
        gold: bool = typer.Option(False, help="The annotated parts (data/raw) instead of the unannotated logs."),
        cases_root: Path = typer.Option(Path("data/annotation/cases")),
        images: Path = typer.Option(Path("data/raw/images")),
        labels: Path = typer.Option(Path("data/raw/labels")),
        pool_root: Optional[Path] = typer.Option(None, help="Where other logs' bark/examples.npz live (default: the same root)."),
        qa: bool = typer.Option(True, "--qa/--no-qa", help="Write bark/qa.png."),
    ) -> None:
        """Candidate bark/wood boundaries per log, the sectors where they disagree, and a QA image."""
        selected = _select(jobs(cases_root, gold, images, labels), index, only)
        root = pool_root or (GOLD_ROOT if gold else cases_root)
        for job in selected:
            _bark_job(job, root, qa)
