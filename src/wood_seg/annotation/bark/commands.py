"""`wood-seg annotate bark …` commands, registered on the annotation CLI."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import typer

GOLD_ROOT = Path("data/annotation/gold_bark")


QUEUE = Path("data/annotation/bark_queue")
HUMAN = Path("data/annotation/human_bark")
GOLD_V2 = Path("data/raw/labels_bark_v2")


def jobs(cases_root: Path, gold: bool, images: Path, labels: Path, with_voters: bool = True,
         gold_root: Path = GOLD_ROOT) -> List[dict]:
    """One job per log (or annotated part), sorted by name."""
    from wood_seg.annotation import scan_range

    out = []
    if gold:
        from wood_seg.annotation.cli import PAIR, _held_out_prediction

        for p in sorted(Path(labels).glob("*.nii.gz")):
            case = p.name[: -len(".nii.gz")]
            out.append({"case": case, "ct": str(Path(images) / f"{case}_0000.nii.gz"),
                        "voters": [str(_held_out_prediction(s, case)) for s in PAIR] if with_voters else [],
                        "out": str(Path(gold_root) / case),
                        "label": str(p), "range": None, "window": None})
        return out
    for d in sorted(p for p in Path(cases_root).iterdir() if (p / "meta.json").exists()):
        meta = json.loads((d / "meta.json").read_text())
        doc = scan_range.load_doc(d)
        rng = (int(doc["axis"]), *scan_range.effective_range(doc, d.name)) if doc else None
        out.append({"case": d.name, "ct": meta["ct"], "voters": list(meta["voters"]), "out": str(d), "label": None,
                    "range": rng, "window": meta.get("window")})
    return out


def presence_gate(job: dict, gold: bool, gold_gate: bool = False):
    """(pooled presence model, veto Bark volume) for the round-6 gate of `bark-refine` (`refine.refine_slice`).

    Logs: the pooled model (not on the stripe logs, where it fails), vetoed by the models' consensus Bark. Gold parts:
    no gate (their layers of round 3), or with *gold_gate* the pooled model vetoed by the hand labels' Bark or by the
    consensus Bark of the job's voters, the held-out predictions of the two models whose consensus vetoes it on the logs
    (each held out on this part's log, and neither is a benchmark arm, so the gold keeps the logs' rule without taking
    bark from a model it scores). Round 7: the round-3 gap step had filled the bare sides of dub_11/dub_37 with bark;
    with the hand veto alone, the pooled model also took thin smooth bark on dub_37 that the annotators had skipped."""
    import numpy as np

    from wood_seg import config
    from wood_seg.annotation import consensus, volumes
    from wood_seg.annotation.bark import refine

    if refine.read_stripe(job["case"]) or (gold and not gold_gate):
        return None, None
    pooled = refine.load_pooled()
    if gold:
        veto = volumes.load(job["label"], np.uint8).data == volumes.LABEL_BARK
        if job.get("voters"):
            cons, _ = consensus.majority_vote([volumes.load(v, np.uint8).data for v in job["voters"]],
                                              config.NUM_CLASSES)
            veto |= cons == volumes.LABEL_BARK
        return pooled, veto
    cons = Path(job["out"]) / "consensus.nii.gz"
    return pooled, (volumes.load(cons, np.uint8).data == volumes.LABEL_BARK if cons.exists() else None)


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

    from wood_seg.annotation.bark.score import MIN_BARK_EXAMPLES

    Xs, ys = [], []
    for p in sorted(Path(root).glob("*/bark/examples.npz")):
        if p.parent.parent.name == case:
            continue
        z = np.load(p)
        if int((z["y"] == 1).sum()) < MIN_BARK_EXAMPLES:      # a pooled log's own few examples
            continue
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
        sel = [slice(None)] * 3
        sel[axis] = res.slices
        g = gold[tuple(sel)]
        dice = {}
        for c in ("D", "A"):
            m = pipeline.bark_mask(ctv.data, res, res.depth[c], case)[tuple(sel)]
            dice[c] = float(2 * (m & g).sum() / max(m.sum() + g.sum(), 1))
        (out / "sanity.json").write_text(json.dumps({f"dice_{c}_vs_cvat": round(v, 4) for c, v in dice.items()}))
        extra = f", Dice vs CVAT D {dice['D']:.3f} A {dice['A']:.3f}"
    disputed = sum(s["disputed"] for s in secs)
    typer.echo(f"[bark] {case}: {len(res.slices)} slices, {len(secs)} sectors, {disputed} disputed, "
               f"proposed line {pipeline.default_line(res)}{', pooled' if res.pooled else ''}{extra}")


def rev_of(bark_dir: Path) -> str:
    """Revision of a log's candidate boundaries: decisions only count for the revision they saw."""
    import hashlib

    return hashlib.sha1((Path(bark_dir) / "boundary.npz").read_bytes()).hexdigest()[:12]


def read_agent_rows(queue: Path, case: str) -> List[dict]:
    p = Path(queue) / "agent_bark.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return [r for r in rows if str(r.get("id", "")).startswith(f"{case}:")]


def read_human_docs(human: Path) -> List[dict]:
    docs = []
    for p in sorted(Path(human).glob("*.json")) if Path(human).is_dir() else []:
        d = json.loads(p.read_text())
        if d.get("kind") == "bark":
            docs.append(d)
    return sorted(docs, key=lambda d: str(d.get("exported_at", "")))


def approved(docs: List[dict], case: str, rev: Optional[str] = None) -> bool:
    """The latest approval state of *case*; an approval given for another revision does not count."""
    state = None
    for d in docs:
        seen = (d.get("revs") or {}).get(case)
        if rev is not None and seen and seen != rev:
            continue
        state = (d.get("logs") or {}).get(case, state)
    return state == "approved"


def _apply_job(job: dict, queue: Path, human: Path, gold_out: Path, rebuild: bool) -> None:
    import numpy as np

    from wood_seg.annotation import volumes
    from wood_seg.annotation.bark import layer
    from wood_seg.annotation.bark.pipeline import BarkResult, default_line

    case = job["case"]
    out = Path(job["out"]) / "bark"
    if not (out / "boundary.npz").exists():
        raise typer.BadParameter(f"{case}: no bark/boundary.npz; run `annotate bark` first")
    res = BarkResult.load(out / "boundary.npz")
    secs = json.loads((out / "sectors.json").read_text())
    docs = read_human_docs(human)
    rev = rev_of(out)
    line = layer.log_default(docs, case, default_line(res), rev=rev)
    choices = layer.choose(secs, read_agent_rows(queue, case), docs, rev=rev, default=line)
    ctv = volumes.load(job["ct"])
    vol = layer.layer_volume(ctv.data, res, layer.chosen_depths(res, secs, choices), case)
    volumes.save_labels(out / "layer.nii.gz", vol, ctv.affine)
    counts = {c: sum(1 for v in choices.values() if v == c) for c in layer.CHOICES}
    status = {"approved": approved(docs, case, rev=rev), "default": line, "choices": counts}
    (out / "status.json").write_text(json.dumps(status))
    if job["label"]:
        dest = layer.write_gold_v2(Path(job["label"]), vol, ctv.affine, gold_out)
        typer.echo(f"[bark-apply] {case}: {counts} -> {dest}")
        return
    if rebuild:
        from wood_seg.annotation.cli import _apply_case

        _apply_case(Path(job["out"]), [], [], 0.7)
    typer.echo(f"[bark-apply] {case}: {counts}{', approved' if status['approved'] else ''}")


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
        gold_root: Path = typer.Option(GOLD_ROOT, help="Where the annotated parts' bark/ folders go."),
    ) -> None:
        """Candidate bark/wood boundaries per log, the sectors where they disagree, and a QA image."""
        selected = _select(jobs(cases_root, gold, images, labels, gold_root=gold_root), index, only)
        root = pool_root or (gold_root if gold else cases_root)
        for job in selected:
            _bark_job(job, root, qa)

    @app.command("bark-apply")
    def bark_apply(
        index: Optional[int] = typer.Option(None, help="Only the log at this position (Slurm array index)."),
        only: Optional[str] = typer.Option(None, help="Only this log."),
        gold: bool = typer.Option(False, help="The annotated parts: writes gold v2 labels."),
        cases_root: Path = typer.Option(Path("data/annotation/cases")),
        images: Path = typer.Option(Path("data/raw/images")),
        labels: Path = typer.Option(Path("data/raw/labels")),
        queue: Path = typer.Option(QUEUE, help="Holds agent_bark.jsonl (agent decisions)."),
        human: Path = typer.Option(HUMAN, help="Exported bark review files."),
        gold_out: Path = typer.Option(GOLD_V2, help="Where gold v2 labels go (data/raw/labels is never written)."),
        rebuild: bool = typer.Option(True, "--rebuild/--no-rebuild", help="Rebuild final labels afterwards."),
    ) -> None:
        """Merge decisions per sector, write bark/layer.nii.gz, and rebuild the labels with it."""
        for job in _select(jobs(cases_root, gold, images, labels, with_voters=False), index, only):
            _apply_job(job, queue, human, gold_out, rebuild)

    @app.command("bark-tasks")
    def bark_tasks(
        cases_root: Path = typer.Option(Path("data/annotation/cases")),
        gold_root: Path = typer.Option(GOLD_ROOT),
        images: Path = typer.Option(Path("data/raw/images")),
        labels: Path = typer.Option(Path("data/raw/labels")),
        out: Path = typer.Option(QUEUE),
    ) -> None:
        """Render every disputed sector as an agent task (out/tasks.json + out/img/)."""
        import numpy as np

        from wood_seg.annotation import volumes
        from wood_seg.annotation.bark import render
        from wood_seg.annotation.bark.pipeline import BarkResult

        all_jobs = jobs(cases_root, False, images, labels)
        if Path(gold_root).is_dir():
            all_jobs += [dict(j, out=str(Path(gold_root) / j["case"]))
                         for j in jobs(cases_root, True, images, labels, with_voters=False)
                         if (Path(gold_root) / j["case"] / "bark" / "sectors.json").exists()]
        tasks = []
        for job in all_jobs:
            bdir = Path(job["out"]) / "bark"
            if not (bdir / "sectors.json").exists():
                continue
            disputed = [s for s in json.loads((bdir / "sectors.json").read_text()) if s["disputed"]]
            if not disputed:
                continue
            res = BarkResult.load(bdir / "boundary.npz")
            rev = rev_of(bdir)
            ct = volumes.load(job["ct"]).data
            window = job["window"] or np.percentile(ct[::4, ::4, ::4], [1, 99.5]).tolist()
            for s in disputed:
                img = f"img/{s['id'].replace(':', '_')}.png"
                render.sector_task(ct, res, s, Path(out) / img, window)
                tasks.append({"id": s["id"], "case": job["case"], "options": s["options"], "image": img,
                              "a": s["a"], "z": s["z"], "rev": rev})
            typer.echo(f"[bark-tasks] {job['case']}: {len(disputed)} disputed sectors")
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "tasks.json").write_text(json.dumps({"set_id": "bark", "tasks": tasks}, indent=1))
        typer.echo(f"[bark-tasks] {len(tasks)} tasks -> {Path(out) / 'tasks.json'}")

    @app.command("bark-refine")
    def bark_refine(
        index: Optional[int] = typer.Option(None, help="Only the log at this position (Slurm array index)."),
        only: Optional[str] = typer.Option(None, help="Only this log."),
        gold: bool = typer.Option(False, help="The annotated parts' layers (gold_root) instead of the logs'."),
        cases_root: Path = typer.Option(Path("data/annotation/cases")),
        images: Path = typer.Option(Path("data/raw/images")),
        labels: Path = typer.Option(Path("data/raw/labels")),
        gold_root: Path = typer.Option(GOLD_ROOT),
        gold_gate: bool = typer.Option(False, help="With --gold: the round-6 bare-wood gate on the annotated parts, "
                                                   "vetoed by the hand labels' bark or the held-out models' consensus "
                                                   "bark (`presence_gate`)."),
    ) -> None:
        """Refine the approved bark layer after the user's pins (`bark.refine`): bright bark over the dark band, gaps
        filled, sawn faces bare, bulges and single-slice spikes flattened, per-log rulings. Writes
        bark/layer_refined.nii.gz and bark/refine.json next to the approved layer, which stays as it is."""
        import time

        import numpy as np

        from wood_seg.annotation import pins, volumes
        from wood_seg.annotation.bark import refine
        from wood_seg.annotation.bark.layer import BARK
        from wood_seg.annotation.bark.surface import air_threshold

        all_jobs = jobs(cases_root, gold, images, labels, with_voters=gold and gold_gate, gold_root=gold_root)
        for job in _select(all_jobs, index, only):
            bdir = Path(job["out"]) / "bark"
            if not (bdir / "layer.nii.gz").exists():
                typer.echo(f"[bark-refine] {job['case']}: no bark/layer.nii.gz, skipped")
                continue
            t0 = time.time()
            ctv = volumes.load(job["ct"])
            lv = volumes.load(bdir / "layer.nii.gz", np.uint8)
            axis = volumes.infer_log_axis(ctv.data.shape, ctv.zooms)
            # the user's drawn bark and wood of the pin page (logs only; the gold parts have no pins)
            hints = {} if gold else pins.layer_hints(job["case"], pins.reach(Path(job["out"]), ctv.data.shape[axis]),
                                                     ctv.data.shape[axis], zooms=ctv.zooms)
            pooled, veto = presence_gate(job, gold, gold_gate)
            new, stats = refine.refine_layer(ctv.data, lv.data, axis, ctv.zooms, float(air_threshold(ctv.data)),
                                             case=job["case"], max_bark_mm=refine.read_ruling(job["case"]),
                                             stripe=refine.read_stripe(job["case"]), hints=hints,
                                             learn=refine.read_learn(job["case"]),
                                             deeper_mm=refine.read_deeper(job["case"]),
                                             pooled=pooled, models_bark=veto)
            del veto
            stats["gate"] = ("off" if pooled is None else "hand + held-out models' bark veto" if gold
                             else "models' bark veto")
            stats["hint_slices"] = len(hints)
            vox = float(np.prod(ctv.zooms)) / 1e3
            stats.update(bark_cm3_before=round(float((lv.data == BARK).sum()) * vox, 1),
                         bark_cm3_after=round(float((new == BARK).sum()) * vox, 1), params=refine.PARAMS,
                         seconds=round(time.time() - t0, 1))
            volumes.save_labels(bdir / refine.REFINED, new, lv.affine)
            for old in ("layer_trim.nii.gz", "trim.json"):           # the ray trim of 2026-10-26, dropped
                (bdir / old).unlink(missing_ok=True)
            (bdir / "refine.json").write_text(json.dumps(stats, indent=1))
            typer.echo(f"[bark-refine] {job['case']}: {stats}")

    @app.command("bark-report")
    def bark_report(
        cases_root: Path = typer.Option(Path("data/annotation/cases")),
        gold_root: Path = typer.Option(GOLD_ROOT),
        images: Path = typer.Option(Path("data/raw/images")),
        labels: Path = typer.Option(Path("data/raw/labels")),
        queue: Path = typer.Option(QUEUE, help="Holds agent_bark.jsonl and the rendered sector images."),
        human: Path = typer.Option(HUMAN),
        out: Path = typer.Option(Path("data/annotation/bark_review")),
        max_sectors: int = typer.Option(6, help="At most this many disputed sectors per log, spread over it "
                                                "(spot checks of the log's line; the rest follow it)."),
    ) -> None:
        """The review page: per log a thickness map, six cross-sections, and the sectors left for you."""
        import shutil

        import numpy as np

        from wood_seg.annotation import volumes
        from wood_seg.annotation.bark import layer, render
        from wood_seg.annotation.bark.pipeline import BarkResult, default_line

        all_jobs = jobs(cases_root, False, images, labels)
        if Path(gold_root).is_dir():
            all_jobs += [dict(j, out=str(Path(gold_root) / j["case"]))
                         for j in jobs(cases_root, True, images, labels, with_voters=False)
                         if (Path(gold_root) / j["case"] / "bark" / "sectors.json").exists()]
        docs = read_human_docs(human)
        qfile = Path(queue) / "tasks.json"
        queued = {t["id"]: t for t in json.loads(qfile.read_text())["tasks"]} if qfile.exists() else {}
        logs = []
        for job in all_jobs:
            case = job["case"]
            bdir = Path(job["out"]) / "bark"
            if not (bdir / "sectors.json").exists():
                continue
            secs = json.loads((bdir / "sectors.json").read_text())
            rev = rev_of(bdir)
            rows = read_agent_rows(queue, case)
            res = BarkResult.load(bdir / "boundary.npz")
            proposed = default_line(res)
            line = layer.log_default(docs, case, proposed, rev=rev)
            choices = layer.choose(secs, rows, docs, rev=rev, default=line)
            ct = volumes.load(job["ct"]).data
            window = job["window"] or np.percentile(ct[::4, ::4, ::4], [1, 99.5]).tolist()
            depth = layer.chosen_depths(res, secs, choices)
            render.thickness_map(res, depth, Path(out) / "img" / f"{case}_map.png", case)
            render.overview(ct, res, depth, Path(out) / "img" / f"{case}_overview.png", case, window)
            render.polar_strips(ct, res, Path(out) / "img" / f"{case}_strips.png", case, window)
            agent = {r["id"]: r for r in rows}
            open_secs = [s for s in secs if s["disputed"]
                         and not (s["id"] in agent and layer.agent_choice(agent[s["id"]], rev=rev) is not None)]
            if len(open_secs) > max_sectors:
                pick = np.unique(np.linspace(0, len(open_secs) - 1, max_sectors).round().astype(int))
                open_secs = [open_secs[i] for i in pick]
            left = []
            for s in open_secs:
                a = agent.get(s["id"])
                img = f"img/{s['id'].replace(':', '_')}.png"
                src = Path(queue) / img
                if src.exists() and queued.get(s["id"], {}).get("rev") == rev:
                    (Path(out) / "img").mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, Path(out) / img)
                else:
                    render.sector_task(ct, res, s, Path(out) / img, window)
                note = None
                if a is not None:
                    note = f"{a.get('choice')} (confidence {a.get('confidence')}, not applied)"
                left.append({"id": s["id"], "options": s["options"], "image": img, "agent": note})
            logs.append({"case": case, "rev": rev, "map": f"img/{case}_map.png",
                         "overview": f"img/{case}_overview.png", "strips": f"img/{case}_strips.png",
                         "proposed": proposed, "default": line,
                         "n_disputed": sum(1 for s in secs if s["disputed"]),
                         "status": "approved" if approved(docs, case, rev=rev) else "open", "sectors": left})
            typer.echo(f"[bark-report] {case}: {len(left)} sectors for you")
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "tasks.js").write_text("window.BARK = " + json.dumps({"logs": logs}) + ";\n")
        shutil.copyfile(Path(__file__).with_name("bark_page.html"), Path(out) / "index.html")
        typer.echo(f"[bark-report] {len(logs)} logs -> {Path(out) / 'index.html'}")
