"""`wood-seg annotate knot …`: the near-bark knot step per log, its images, and the review page.

docs/superpowers/specs/2026-10-11-knot-near-bark-design.md. Nothing here writes labels: `apply` runs the
step for the logs the user marked "apply" on the page.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import typer

from wood_seg.annotation.knot import review as knot_review
from wood_seg.annotation.bark.commands import GOLD_ROOT, GOLD_V2, _select, jobs

REVIEW = Path("data/annotation/knot_review")


def _knot_dice(a, b) -> float:
    A, B = a == 2, b == 2
    den = int(A.sum()) + int(B.sum())
    return 2 * int((A & B).sum()) / den if den else float("nan")


def _knot_job(job: dict, gold: bool) -> dict:
    import numpy as np

    from wood_seg.annotation import knot, volumes
    from wood_seg.annotation.knot import render as knot_render
    from wood_seg.annotation.bark.layer import BARK, apply_layer
    from wood_seg.annotation.bark.pipeline import BarkResult

    case = job["case"]
    out = Path(job["out"])
    from wood_seg.annotation.bark.refine import layer_path as _layer_path

    layer_path = _layer_path(out / "bark")
    if not layer_path.exists():
        raise typer.BadParameter(f"{case}: no bark/layer.nii.gz; run `annotate bark-apply` first")
    layer = volumes.load(layer_path, np.uint8).data
    protect = None
    if gold:
        from wood_seg import config
        from wood_seg.annotation import consensus

        vs = [volumes.load(p, np.uint8) for p in job["voters"]]
        zooms = vs[0].zooms
        labels, _ = consensus.majority_vote([v.data for v in vs], config.NUM_CLASSES)
        del vs
    else:
        from wood_seg.annotation import apply as apply_mod
        from wood_seg.annotation.cli import _decided

        d = _decided(out, [], [], 0.7)
        labels, zooms = d["labels"], tuple(d["meta"]["zooms"])
        protect = apply_mod.kept_mask(d["voters"], d["records"], d["decisions"], knot.KNOT)
        del d
    axis = volumes.infer_log_axis(labels.shape, zooms)
    new, stub, stats = knot.near_bark(labels, layer, axis, zooms, protect)
    band = (labels == knot.KNOT) & (new != knot.KNOT)
    vox = float(np.prod(zooms))
    n_knot = int((labels == knot.KNOT).sum())
    report = {"case": case, "rev": knot.revision(layer_path), "params": knot.PARAMS, "stats": stats,
              "knot_mm3": n_knot * vox, "band_mm3": stats["band"] * vox, "stub_mm3": stats["stub"] * vox,
              "band_share": stats["band"] / max(n_knot, 1),
              "restored_keeps_mm3": float(int((protect & (layer == BARK)).sum()) * vox) if protect is not None else 0.0}
    if gold:
        ref = volumes.load(job["label"], np.uint8).data
        _, ref_stub, ref_stats = knot.near_bark(ref, layer, axis, zooms)
        g2 = apply_layer(ref, layer, case, keep=ref_stub)
        report["gold"] = {"dice_before": _knot_dice(apply_layer(labels, layer, case), g2),
                          "dice_after": _knot_dice(apply_layer(new, layer, case, keep=stub), g2),
                          "cvat_band_candidates": ref_stats["band_candidates"], "cvat_band": ref_stats["band"],
                          "cvat_in_bark": ref_stats["in_bark"], "cvat_stub": ref_stats["stub"]}
    ctv = volumes.load(job["ct"])
    ct = ctv.data
    window = job.get("window") or np.percentile(ct[::4, ::4, ::4], [1, 99.5]).tolist()
    res = BarkResult.load(out / "bark" / "boundary.npz")
    zs = knot_render.pick_slices(band | stub, axis, [int(z) for z in res.slices])
    kdir = out / "knot"
    knot_render.strips(ct, labels, band, stub, layer, res, zs, kdir / "strips.png", case, window)
    report["strips"] = "strips.png"
    report["spots"] = knot_render.spots(ct, labels, band, stub, layer, axis, zooms, kdir, case, window)
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "report.json").write_text(json.dumps(report, indent=1, default=float))
    typer.echo(f"[knot] {case}: band {report['band_mm3'] / 1e3:.1f} cm3 ({100 * report['band_share']:.1f} % of its knot), "
               f"stubs {report['stub_mm3'] / 1e3:.1f} cm3" + (f", knot Dice {report['gold']['dice_before']:.3f} -> "
                                                              f"{report['gold']['dice_after']:.3f}" if gold else ""))
    return report


def register(app: typer.Typer) -> None:
    @app.command("knot")
    def knot_cmd(
        index: Optional[int] = typer.Option(None, help="Only the log at this position (Slurm array index)."),
        only: Optional[str] = typer.Option(None, help="Only this log."),
        gold: bool = typer.Option(False, help="The annotated parts: held-out models against CVAT."),
        cases_root: Path = typer.Option(Path("data/annotation/cases")),
        images: Path = typer.Option(Path("data/raw/images")),
        labels: Path = typer.Option(Path("data/raw/labels")),
        gold_root: Path = typer.Option(GOLD_ROOT, help="Where the annotated parts' bark/ and knot/ folders are."),
    ) -> None:
        """What the near-bark knot step would do to each log: knot/report.json and images (no labels change)."""
        for job in _select(jobs(cases_root, gold, images, labels, with_voters=gold, gold_root=gold_root), index, only):
            _knot_job(job, gold)

    @app.command("knot-gold")
    def knot_gold(
        index: Optional[int] = typer.Option(None, help="Only the part at this position."),
        only: Optional[str] = typer.Option(None, help="Only this part."),
        labels: Path = typer.Option(Path("data/raw/labels"), help="The CVAT labels (read only)."),
        images: Path = typer.Option(Path("data/raw/images")),
        gold_root: Path = typer.Option(GOLD_ROOT, help="Where the parts' bark/layer.nii.gz are."),
        gold_v2: Path = typer.Option(GOLD_V2, help="Gold v2 labels, patched in place."),
    ) -> None:
        """Give CVAT's knot stubs through the bark back to gold v2, in place.

        Only voxels that are CVAT knot, inside the bark layer, Bark in gold v2 and on a stub change, so
        later edits of gold v2 (the rot fix on dub_37, 2026-10-12) survive. Running it twice changes nothing.
        """
        import numpy as np

        from wood_seg.annotation import knot, volumes
        from wood_seg.annotation.bark.layer import BARK

        for job in _select(jobs(Path("."), True, images, labels, with_voters=False, gold_root=gold_root), index, only):
            case = job["case"]
            raw = volumes.load(job["label"], np.uint8)
            v2_path = Path(gold_v2) / Path(job["label"]).name
            v2 = volumes.load(v2_path, np.uint8)
            layer = volumes.load(Path(job["out"]) / "bark" / "layer.nii.gz", np.uint8).data
            _, stub, _ = knot.near_bark(raw.data, layer, volumes.infer_log_axis(raw.data.shape, raw.zooms), raw.zooms)
            patch = stub & (raw.data == knot.KNOT) & (layer == BARK) & (v2.data == volumes.LABEL_BARK)
            if patch.any():
                out = v2.data.copy()
                out[patch] = knot.KNOT
                volumes.save_labels(v2_path, out, v2.affine)
            typer.echo(f"[knot-gold] {case}: {int(patch.sum())} voxels back to Knot "
                       f"({int(patch.sum()) * float(np.prod(raw.zooms)):.0f} mm3)")

    @app.command("knot-report")
    def knot_report(
        cases_root: Path = typer.Option(Path("data/annotation/cases")),
        human: Path = typer.Option(knot_review.HUMAN, help="Exported knot review files."),
        out: Path = typer.Option(REVIEW),
    ) -> None:
        """The knot review page: per log, apply the near-bark knot step or leave the log as it is."""
        docs = knot_review.read_docs(human)
        logs = []
        for case_dir in sorted(p for p in Path(cases_root).iterdir() if (p / "knot" / "report.json").exists()):
            rep = json.loads((case_dir / "knot" / "report.json").read_text())
            case = rep["case"]
            img = Path(out) / "img"
            img.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(case_dir / "knot" / rep["strips"], img / f"{case}_strips.png")
            spots = []
            for s in rep["spots"]:
                shutil.copyfile(case_dir / "knot" / s["image"], img / f"{case}_{s['image']}")
                spots.append({**s, "image": f"img/{case}_{s['image']}"})
            prev = knot_review.previous(docs, case)
            logs.append({"case": case, "rev": rep["rev"], "proposed": prev or "apply", "previous": prev,
                         "state": knot_review.state(docs, case, rep["rev"]),
                         "knot_cm3": rep["knot_mm3"] / 1e3, "band_cm3": rep["band_mm3"] / 1e3,
                         "band_share": rep["band_share"], "stub_cm3": rep["stub_mm3"] / 1e3,
                         "restored_cm3": rep["restored_keeps_mm3"] / 1e3,
                         "strips": f"img/{case}_strips.png", "spots": spots})
            typer.echo(f"[knot-report] {case}")
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "tasks.js").write_text("window.KNOT = " + json.dumps({"logs": logs}) + ";\n")
        shutil.copyfile(Path(__file__).with_name("knot_page.html"), Path(out) / "index.html")
        typer.echo(f"[knot-report] {len(logs)} logs -> {Path(out) / 'index.html'}")
