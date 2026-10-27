"""`wood-seg annotate crack …` commands, registered on the annotation CLI.

Phase 1 (docs/superpowers/plans/2026-10-11-crack-labels.md): gold v2 crack labels of the 21 annotated
parts, and the held-out measurement that decides whether the 31 logs follow.
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import List, Optional

import typer

GOLD_CRACK = Path("data/annotation/gold_crack")
GOLD_BARK = Path("data/annotation/gold_bark")
BARK_V2 = Path("data/raw/labels_bark_v2")
CRACK_V2 = Path("data/raw/labels_crack_v2")


def _parts(labels_v2: Path) -> List[str]:
    return sorted(p.name[: -len(".nii.gz")] for p in Path(labels_v2).glob("*.nii.gz"))


def _select(names: List[str], index: Optional[int], only: Optional[str]) -> List[str]:
    if only is not None:
        if only not in names:
            raise typer.BadParameter(f"unknown part {only}")
        return [only]
    if index is not None:
        return [names[index]]
    return names


def _layer(gold_bark: Path, case: str):
    import numpy as np

    from wood_seg.annotation import volumes

    from wood_seg.annotation.bark.refine import layer_path

    p = layer_path(Path(gold_bark) / case / "bark")
    return volumes.load(p, np.uint8).data if p.exists() else None


def gold_part(case: str, images: Path, labels_v2: Path, gold_bark: Path, out: Path, v2_out: Path) -> dict:
    import numpy as np

    from wood_seg.annotation import volumes
    from wood_seg.annotation.crack import rules

    ctv = volumes.load(Path(images) / f"{case}_0000.nii.gz")
    lab = volumes.load(Path(labels_v2) / f"{case}.nii.gz", np.uint8)
    axis = volumes.infer_log_axis(ctv.data.shape, ctv.zooms)
    code, stats = rules.crack_case(ctv.data, lab.data, _layer(gold_bark, case), ctv.zooms, axis)
    d = Path(out) / case / "crack"
    volumes.save_labels(d / "codes.nii.gz", code, lab.affine)
    (d / "stats.json").write_text(json.dumps(stats, indent=1))
    volumes.save_labels(Path(v2_out) / f"{case}.nii.gz", rules.apply_codes(lab.data, code), lab.affine)
    return stats


def _crop_png(ct, raw, gold, model, axis, zooms, path: Path, seed: str, title: str) -> None:
    """One cross-section at a random gold-v2 crack voxel: CT with CVAT (blue dashed), gold v2 (red), model v2 (yellow)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    pts = np.argwhere(gold)
    if not len(pts):
        Path(path).unlink(missing_ok=True)       # an older crop would show a crack that is gone
        return
    c = pts[random.Random(seed).randrange(len(pts))]
    inpl = [i for i in range(3) if i != axis]
    h = [int(25 / zooms[i]) for i in inpl]
    idx = [None] * 3
    idx[axis] = int(c[axis])
    idx[inpl[0]] = slice(max(c[inpl[0]] - h[0], 0), c[inpl[0]] + h[0])
    idx[inpl[1]] = slice(max(c[inpl[1]] - h[1], 0), c[inpl[1]] + h[1])
    idx = tuple(idx)
    img = np.asarray(ct[idx], float)
    lo, hi = np.percentile(img, [1, 99.5])
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.2), dpi=90)
    for ax, show in zip(axs, (False, True)):
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        if show:
            for m, col, ls in ((raw, "deepskyblue", "--"), (gold, "red", "-"), (model, "yellow", "-")):
                s = np.asarray(m[idx], float)
                if s.min() != s.max():
                    ax.contour(s, [0.5], colors=col, linewidths=0.8, linestyles=ls)
        ax.axis("off")
    axs[0].set_title("CT, 50 mm", fontsize=9)
    axs[1].set_title("blue dashed CVAT, red gold v2, yellow model v2", fontsize=9)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def eval_part(case: str, images: Path, labels: Path, crack_v2: Path, gold_bark: Path, out: Path) -> dict:
    import numpy as np

    from wood_seg import config
    from wood_seg.annotation import consensus, volumes
    from wood_seg.annotation.cli import PAIR, _held_out_prediction, _log_of
    from wood_seg.annotation.crack import metrics, rules
    from wood_seg.postprocessing.rules import postprocess

    ctv = volumes.load(Path(images) / f"{case}_0000.nii.gz")
    raw = volumes.load(Path(labels) / f"{case}.nii.gz", np.uint8).data
    gold = volumes.load(Path(crack_v2) / f"{case}.nii.gz", np.uint8).data
    zooms = ctv.zooms
    axis = volumes.infer_log_axis(ctv.data.shape, zooms)
    voters = [postprocess(volumes.load(_held_out_prediction(s, case), np.uint8).data)[0] for s in PAIR]
    cons, _ = consensus.majority_vote(voters, config.NUM_CLASSES)
    del voters
    code, stats = rules.crack_case(ctv.data, cons, _layer(gold_bark, case), zooms, axis)
    model = rules.apply_codes(cons, code) == 5
    vox = float(np.prod(zooms))
    res = {"case": case, "log": _log_of(case), "stats": stats,
           "raw": metrics.scores(cons == 5, raw == 5, zooms, axis),
           "v2": metrics.scores(model, gold == 5, zooms, axis),
           "mm3": {"cvat": float((raw == 5).sum() * vox), "gold_v2": float((gold == 5).sum() * vox),
                   "model": float((cons == 5).sum() * vox), "model_v2": float(model.sum() * vox)}}
    d = Path(out) / case / "crack"
    d.mkdir(parents=True, exist_ok=True)
    (d / "eval.json").write_text(json.dumps(res))
    _crop_png(ctv.data, raw == 5, gold == 5, model, axis, zooms, d / "eval_crop.png", case, case)
    return res


def report(out: Path) -> dict:
    import html

    from wood_seg.annotation.crack import metrics

    rows = [json.loads(p.read_text()) for p in sorted(Path(out).glob("*/crack/eval.json"))]
    logs = sorted({r["log"] for r in rows})
    table = {}
    for lg in logs:
        rs = [r for r in rows if r["log"] == lg]
        table[lg] = {"parts": len(rs), "raw": metrics.summarize(r["raw"] for r in rs),
                     "v2": metrics.summarize(r["v2"] for r in rs),
                     "mm3": {k: sum(r["mm3"][k] for r in rs) for k in ("cvat", "gold_v2", "model", "model_v2")}}
    (Path(out) / "report.json").write_text(json.dumps(table, indent=1))
    img = Path(out) / "img"
    img.mkdir(parents=True, exist_ok=True)
    figs = []
    for r in rows:
        src = Path(out) / r["case"] / "crack" / "eval_crop.png"
        if src.exists():
            shutil.copyfile(src, img / f"{r['case']}.png")
            figs.append(f"<figure><img src=\"img/{html.escape(r['case'])}.png\" loading=lazy>"
                        f"<figcaption>{html.escape(r['case'])}</figcaption></figure>")
    head = ("<tr><th>log</th><th>parts</th><th>Dice old</th><th>Dice new</th><th>surface Dice 1 mm old</th>"
            "<th>new</th><th>clDice old</th><th>new</th><th>CVAT cm³</th><th>gold v2 cm³</th><th>model cm³</th>"
            "<th>model v2 cm³</th></tr>")
    body = "".join(
        f"<tr><td>{html.escape(lg)}</td><td>{t['parts']}</td><td>{t['raw']['dice']:.3f}</td><td>{t['v2']['dice']:.3f}</td>"
        f"<td>{t['raw']['nsd1']:.3f}</td><td>{t['v2']['nsd1']:.3f}</td><td>{t['raw']['cldice']:.3f}</td>"
        f"<td>{t['v2']['cldice']:.3f}</td>" + "".join(f"<td>{t['mm3'][k] / 1e3:.1f}</td>"
                                                       for k in ("cvat", "gold_v2", "model", "model_v2")) + "</tr>"
        for lg, t in table.items())
    page = ("<!doctype html><meta charset=utf-8><title>Crack Gold Check</title><style>body{font:15px system-ui;"
            "margin:16px;max-width:1100px}table{border-collapse:collapse}td,th{border-bottom:1px solid #ccc;padding:3px 8px;"
            "text-align:right}figure{margin:12px 0}img{width:100%}</style><h1>Crack labels redrawn: held-out check</h1>"
            "<p>Old: the models' consensus against CVAT. New: both redrawn from the CT (gap plus one voxel).</p>"
            f"<table>{head}{body}</table>" + "".join(figs))
    (Path(out) / "report.html").write_text(page)
    return table


def register(app: typer.Typer) -> None:
    @app.command("crack")
    def crack(
        gold: bool = typer.Option(False, help="The 21 annotated parts: write gold v2 crack labels."),
        index: Optional[int] = typer.Option(None, help="Only the part at this position (Slurm array index)."),
        only: Optional[str] = typer.Option(None, help="Only this part."),
        images: Path = typer.Option(Path("data/raw/images")),
        labels_v2: Path = typer.Option(BARK_V2, help="Labels with the bark layer applied (input)."),
        gold_bark: Path = typer.Option(GOLD_BARK, help="Where the parts' bark/layer.nii.gz live."),
        out: Path = typer.Option(GOLD_CRACK, help="Where each part's crack/ folder goes."),
        v2_out: Path = typer.Option(CRACK_V2, help="Gold v2 crack labels (data/raw/labels is never written)."),
        cases_root: Path = typer.Option(Path("data/annotation/cases"), help="The unannotated logs (without --gold)."),
        human: Path = typer.Option(Path("data/annotation/human"), help="Component review exports (insect relabels)."),
        human_crack: Path = typer.Option(Path("data/annotation/human_crack"), help="Crack review exports."),
        candidates_only: bool = typer.Option(False, "--candidates-only",
                                             help="Logs: recompute only the possible misses; codes and revision stay."),
    ) -> None:
        """Redraw the crack labels from the CT: the gap plus a one-voxel margin, with the rules of the spec.

        Without --gold: per log, from its final labels, into the log's crack/ folder (codes, possible misses, images
        for the review page). The final labels are not touched; `crack-apply` writes them after the review."""
        if not gold:
            from wood_seg.annotation.crack.logs import log_job, refresh_candidates

            names = sorted(d.name for d in Path(cases_root).iterdir() if (d / "meta.json").exists())
            for case in _select(names, index, only):
                if candidates_only:
                    st = refresh_candidates(Path(cases_root) / case)
                    typer.echo(f"[crack] {case}: {st['candidates']} candidates (codes unchanged, rev {st['rev']})")
                    continue
                st = log_job(Path(cases_root) / case, human, human_crack)
                typer.echo(f"[crack] {case}: {st['crack_mm3_before'] / 1e3:.1f} -> {st['crack_mm3_after'] / 1e3:.1f} cm3, "
                           f"{st['candidates']} candidates, {st['reversals']} relabels back to insect, rev {st['rev']}")
            return
        for case in _select(_parts(labels_v2), index, only):
            stats = gold_part(case, images, labels_v2, gold_bark, out, v2_out)
            typer.echo(f"[crack] {case}: {stats['crack_mm3_before'] / 1e3:.1f} -> {stats['crack_mm3_after'] / 1e3:.1f} cm3, "
                       f"pith {stats['pith_vox']}, transverse {stats['transverse_vox']}, under bark {stats['under_bark_vox']}")

    @app.command("crack-eval")
    def crack_eval(
        index: Optional[int] = typer.Option(None, help="Only the part at this position (Slurm array index)."),
        only: Optional[str] = typer.Option(None, help="Only this part."),
        images: Path = typer.Option(Path("data/raw/images")),
        labels: Path = typer.Option(Path("data/raw/labels"), help="The old CVAT labels (read only)."),
        crack_v2: Path = typer.Option(CRACK_V2),
        gold_bark: Path = typer.Option(GOLD_BARK),
        out: Path = typer.Option(GOLD_CRACK),
    ) -> None:
        """Held-out check of one part: the models' consensus, redrawn the same way, against gold v2."""
        for case in _select(_parts(crack_v2), index, only):
            from wood_seg.annotation.crack import metrics

            r = eval_part(case, images, labels, crack_v2, gold_bark, out)
            o, n = metrics.summarize([r["raw"]]), metrics.summarize([r["v2"]])
            typer.echo(f"[crack-eval] {case}: Dice {o['dice']:.3f} -> {n['dice']:.3f}, "
                       f"clDice {o['cldice']:.3f} -> {n['cldice']:.3f}")

    @app.command("crack-eval-report")
    def crack_eval_report(out: Path = typer.Option(GOLD_CRACK)) -> None:
        """Pool the per-part checks per log into report.json and report.html."""
        table = report(out)
        for lg, t in table.items():
            typer.echo(f"{lg}: Dice {t['raw']['dice']:.3f} -> {t['v2']['dice']:.3f}, surface Dice {t['raw']['nsd1']:.3f} -> "
                       f"{t['v2']['nsd1']:.3f}, clDice {t['raw']['cldice']:.3f} -> {t['v2']['cldice']:.3f}")

    @app.command("crack-report")
    def crack_report(
        cases_root: Path = typer.Option(Path("data/annotation/cases")),
        out: Path = typer.Option(Path("data/annotation/crack_review")),
        human_crack: Path = typer.Option(Path("data/annotation/human_crack")),
    ) -> None:
        """The crack review page for every log with a crack/ folder."""
        from wood_seg.annotation.crack.logs import build_page

        logs = build_page(cases_root, out, human_crack)
        n_c = sum(len(l["candidates"]) for l in logs)
        n_r = sum(1 for l in logs if l["reversals"])
        typer.echo(f"[crack-report] {len(logs)} logs, {n_c} candidates, {n_r} logs with relabels back to insect -> "
                   f"{Path(out) / 'index.html'}")

    @app.command("crack-apply")
    def crack_apply(
        index: Optional[int] = typer.Option(None, help="Only the log at this position (Slurm array index)."),
        only: Optional[str] = typer.Option(None, help="Only this log."),
        cases_root: Path = typer.Option(Path("data/annotation/cases")),
        human: Path = typer.Option(Path("data/annotation/human")),
        human_crack: Path = typer.Option(Path("data/annotation/human_crack")),
        rebuild: bool = typer.Option(True, "--rebuild/--no-rebuild",
                                     help="Rebuild the final labels; --no-rebuild only marks the log applied, for one later rebuild."),
    ) -> None:
        """Mark the redrawn cracks applied (approved and unreviewed logs; flagged logs are held) and rebuild."""
        from wood_seg.annotation.crack.logs import apply_log

        names = sorted(d.name for d in Path(cases_root).iterdir() if (d / "meta.json").exists())
        for case in _select(names, index, only):
            typer.echo(f"[crack-apply] {apply_log(Path(cases_root) / case, human, human_crack, rebuild)}")
