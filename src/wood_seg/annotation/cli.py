"""`wood-seg annotate`: gold benchmark, filter training, per-log candidates, apply, review queue."""
from __future__ import annotations

import json
import math
import random
import shutil
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import typer

from wood_seg.data.splits import log_of as _log_of
from wood_seg.evaluation.metrics import dice_from_counts as _dice

app = typer.Typer(add_completion=False,
                  help="Model-assisted, agent-reviewed annotation (docs/AGENTIC_ANNOTATION.md).")

TRAINER = "nnUNetTrainerWoodDefect"
PAIR = ["d2:e02_baseline", "d11:e02_baseline"]


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _trainer_dir(dataset_id: int, experiment: str) -> Path:
    from wood_seg.config import load_settings
    from wood_seg.env import nnunet_dirs

    s = load_settings().train
    matches = sorted(Path(nnunet_dirs()["nnUNet_results"]).glob(f"Dataset{dataset_id:03d}_*"))
    if not matches:
        raise RuntimeError(f"no results for Dataset{dataset_id:03d}")
    d = matches[0] / f"{TRAINER}_{experiment}__{s.plans}__{s.configuration}"
    if not d.is_dir():
        raise RuntimeError(f"missing {d}")
    return d


def _held_out_prediction(spec: str, case: str) -> Path:
    ds, exp = spec.split(":", 1)
    d = _trainer_dir(int(ds.lstrip("d")), exp)
    hits = sorted(d.glob(f"fold_*/validation/{case}.nii.gz"))
    if len(hits) != 1:
        raise RuntimeError(f"{spec}: expected one held-out prediction of {case}, found {len(hits)}")
    return hits[0]


def _all_specs() -> List[str]:
    from wood_seg.env import nnunet_dirs

    d2 = sorted(Path(nnunet_dirs()["nnUNet_results"]).glob("Dataset002_*"))[0]
    specs = [f"d2:{d.name[len(TRAINER) + 1:].split('__')[0]}"
             for d in sorted(d2.iterdir()) if d.is_dir() and d.name.startswith(TRAINER + "_")]
    return specs + ["d11:e02_baseline"]


def _clean(obj):
    """NaN -> None, so the output is strict JSON the review page can parse."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj


def _dump(path: Path, obj, indent: Optional[int] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=indent))


# On the annotated logs a perfect reviewer gained 0.37 Dice on insect damage and 0.03 on rot,
# and under 0.015 on every other class; reviewing those others costs far more than it returns.
DEFAULT_REVIEW = "Rot,Insect damage"


def _classes(spec: str) -> Optional[List[int]]:
    """'all', or class names / ids separated by commas."""
    from wood_seg import config

    if spec.strip().lower() == "all":
        return None
    names = {n.lower(): i for i, n in enumerate(config.CLASS_NAMES)}
    names["insect"] = names["insect damage"]
    out = []
    for part in (p.strip() for p in spec.split(",")):
        if part:
            out.append(int(part) if part.isdigit() else names[part.lower()])
    return out


def _queue(review_classes: str, max_per_class: int, audit_rate: float, audit_min: int) -> dict:
    return {"review_classes": _classes(review_classes), "max_per_class": max_per_class,
            "audit_rate": audit_rate, "audit_min": audit_min}


# --------------------------------------------------------------------------------------
# gold benchmark
# --------------------------------------------------------------------------------------
def _gold_case(job: dict) -> dict:
    import numpy as np

    from wood_seg import config
    from wood_seg.annotation import components, consensus, gold, render, tasks, volumes
    from wood_seg.postprocessing.rules import postprocess

    case = job["case"]

    def voters_for(specs):
        out = []
        for s in specs:
            v = volumes.load(_held_out_prediction(s, case), np.uint8).data
            out.append(postprocess(v)[0] if job["postprocess"] else v)
        return out

    ref = volumes.load(job["label"], np.uint8)
    ct = volumes.load(job["image"]).data
    zooms = ref.zooms
    pair = voters_for(job["voters"])
    cons, _ = consensus.majority_vote(pair, config.NUM_CLASSES)
    result = {"case": case, "dice_pair": components.per_class_counts(cons, ref.data, config.NUM_CLASSES)}
    if job["all_voters"]:
        allv = pair + voters_for([s for s in job["all_voters"] if s not in job["voters"]])
        cons_all, _ = consensus.majority_vote(allv, config.NUM_CLASSES)
        result["dice_all"] = components.per_class_counts(cons_all, ref.data, config.NUM_CLASSES)
        result["n_all"] = len(allv)
        del allv, cons_all
    for i, v in enumerate(pair):
        result[f"dice_voter{i}"] = components.per_class_counts(v, ref.data, config.NUM_CLASSES)

    axis = volumes.infer_log_axis(ct.shape, zooms)
    geom = volumes.LogGeometry.from_labels(cons, axis)
    window = volumes.ct_window(ct, cons > 0)
    wood = volumes.wood_stats(ct, cons == volumes.LABEL_WOOD)
    voxel_mm3 = float(np.prod(zooms))
    rng = random.Random(zlib.crc32(case.encode()))
    records, missed, rendered = [], [], []
    for c in volumes.REVIEW_CLASSES:
        recs, lab = components.extract(case, c, pair, cons, ct, zooms, geom, wood)
        missed.append({**gold.match(recs, lab, ref.data, c, voxel_mm3), "case": case})
        records.extend(recs)
        cand = [r for r in recs if not r["is_main"] and r["vol_mm3"] >= job["min_vol_mm3"]]
        pos = [r for r in cand if r["y"] == 1]
        neg = [r for r in cand if r["y"] == 0]
        n = job["render_per_class"]
        for r in rng.sample(pos, min(len(pos), n)) + rng.sample(neg, min(len(neg), n)):
            name = render.image_name(r)
            render.render(ct, cons, lab, r, zooms, axis, window, Path(job["out"]) / "crops" / name)
            t = tasks.make_task(r, math.nan, "?", "gold")
            t["image"] = f"crops/{name}"
            rendered.append(t)
        del lab
    result.update(records=records, missed=missed, tasks=rendered, window=window, wood=wood,
                  axis=axis, zooms=list(zooms))
    return result


def _pooled(results: List[dict], key: str, cases: Optional[set] = None) -> Dict[str, float]:
    from wood_seg import config

    tot = {c: [0, 0, 0] for c in range(config.NUM_CLASSES)}
    for r in results:
        if key not in r or (cases is not None and r["case"] not in cases):
            continue
        for c, (tp, fp, fn) in r[key].items():
            t = tot[int(c)]
            t[0] += tp
            t[1] += fp
            t[2] += fn
    return {config.CLASS_NAMES[c]: _dice(*v) for c, v in tot.items() if c > 0}


def _gold_summary(results: List[dict]) -> dict:
    from wood_seg import config

    logs = sorted({_log_of(r["case"]) for r in results})
    keys = [k for k in ("dice_voter0", "dice_voter1", "dice_pair", "dice_all") if any(k in r for r in results)]
    per_log = {}
    for key in keys:
        per_log[key] = {lg: _pooled(results, key, {r["case"] for r in results if _log_of(r["case"]) == lg})
                        for lg in logs}
    mean_over_logs = {}
    for key in keys:
        mean_over_logs[key] = {}
        for name in config.CLASS_NAMES[1:]:
            vals = [per_log[key][lg][name] for lg in logs if math.isfinite(per_log[key][lg][name])]
            mean_over_logs[key][name] = sum(vals) / len(vals) if vals else math.nan
    missed: Dict[str, dict] = {}
    for m in (x for r in results for x in r["missed"]):
        name = config.CLASS_NAMES[m["cls"]]
        s = missed.setdefault(name, {"gold_components": 0, "missed_components": 0, "gold_mm3": 0.0, "missed_mm3": 0.0})
        for k in s:
            s[k] += m[k]
    comps: Dict[str, dict] = {}
    for rec in (x for r in results for x in r["records"]):
        s = comps.setdefault(rec["cls_name"], {"components": 0, "real": 0, "bark_shell": 0})
        s["components"] += 1
        s["real"] += rec["y"]
        s["bark_shell"] += int(rec["is_main"])
    return {"logs": logs, "voters_pair": PAIR, "n_all": max((r.get("n_all", 0) for r in results), default=0),
            "pooled": {k: _pooled(results, k) for k in keys}, "mean_over_logs": mean_over_logs,
            "per_log": per_log, "missed_by_every_voter": missed, "components": comps}


@app.command("gold-benchmark")
def gold_benchmark(
    voter: List[str] = typer.Option(PAIR, help="<dataset>:<experiment>; each case uses the fold that held it out."),
    compare_all: bool = typer.Option(True, help="Also score the majority vote of every Dataset002 configuration plus the student."),
    images: Path = typer.Option(Path("data/raw/images")),
    labels: Path = typer.Option(Path("data/raw/labels")),
    out: Path = typer.Option(Path("data/annotation/gold_benchmark")),
    postprocess_voters: bool = typer.Option(True, help="Clean each voter with the rule-based postprocessing, as pseudo-labelling does."),
    render_per_class: int = typer.Option(2, help="Rendered components per class and case, for each of real and spurious."),
    min_vol_mm3: float = typer.Option(1.0),
    jobs: int = typer.Option(4),
) -> None:
    """Run the pipeline on the annotated logs, using only predictions of held-out folds."""
    out.mkdir(parents=True, exist_ok=True)
    cases = sorted(p.name[: -len(".nii.gz")] for p in labels.glob("*.nii.gz"))
    all_specs = _all_specs() if compare_all else []
    job_list = [dict(case=c, label=str(labels / f"{c}.nii.gz"), image=str(images / f"{c}_0000.nii.gz"),
                     voters=list(voter), all_voters=all_specs, postprocess=postprocess_voters,
                     render_per_class=render_per_class, min_vol_mm3=min_vol_mm3, out=str(out))
                for c in cases]
    results = []
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for r in ex.map(_gold_case, job_list):
            typer.echo(f"[gold] {r['case']}: {len(r['records'])} components, {len(r['tasks'])} rendered")
            results.append(r)
    summary = _gold_summary(results)
    _dump(out / "components.json", [x for r in results for x in r["records"]])
    _dump(out / "tasks.json", {"set_id": "gold", "tasks": [x for r in results for x in r["tasks"]]}, indent=1)
    _dump(out / "summary.json", summary, indent=1)
    typer.echo(json.dumps(_clean({"mean_over_logs": summary["mean_over_logs"],
                                  "missed_by_every_voter": summary["missed_by_every_voter"],
                                  "components": summary["components"]}), indent=1))


@app.command("train-filter")
def train_filter(
    gold_dir: Path = typer.Option(Path("data/annotation/gold_benchmark")),
    out: Path = typer.Option(Path("data/annotation/filter")),
    min_vol_mm3: float = typer.Option(1.0),
    lo: float = typer.Option(0.15, help="At or below: delete without review."),
    hi: float = typer.Option(0.85, help="At or above: keep without review."),
) -> None:
    """Train the real-vs-spurious filter; report leave-one-log-out accuracy against the majority vote."""
    from wood_seg.annotation import classifier

    records = json.loads((gold_dir / "components.json").read_text())
    bundle, report, oof = classifier.train(records, min_vol_mm3=min_vol_mm3, lo=lo, hi=hi)
    classifier.save(bundle, out / "filter.joblib")
    _dump(out / "report.json", report, indent=1)
    _dump(out / "oof.json", oof)
    tasks_path = gold_dir / "tasks.json"
    if tasks_path.exists():
        doc = json.loads(tasks_path.read_text())
        for t in doc["tasks"]:
            p = oof.get(t["id"])
            t["p_keep"] = p
            t["default"] = "?" if p is None else ("keep" if p >= 0.5 else "delete")
        _dump(tasks_path, doc, indent=1)
    typer.echo(json.dumps(_clean(report), indent=1))


def _oracle(records: List[dict], ids: set) -> Dict[str, dict]:
    out = {}
    for r in records:
        t = r.get("target")
        if r["id"] not in ids or t is None:
            continue
        if t.startswith("relabel:"):
            out[r["id"]] = {"decision": "relabel", "cls": int(t.split(":")[1]), "source": "oracle"}
        else:
            out[r["id"]] = {"decision": t, "source": "oracle"}
    return out


def _gold_final_case(job: dict) -> dict:
    import numpy as np

    from wood_seg import config
    from wood_seg.annotation import apply as apply_mod
    from wood_seg.annotation import components, consensus, render, tasks, volumes
    from wood_seg.postprocessing.rules import postprocess

    case = job["case"]
    ref = volumes.load(job["label"], np.uint8)
    voters = []
    for s in job["voters"]:
        v = volumes.load(_held_out_prediction(s, case), np.uint8).data
        voters.append(postprocess(v)[0] if job["postprocess"] else v)
    cons, _ = consensus.majority_vote(voters, config.NUM_CLASSES)
    records = job["records"]
    probs = {r["id"]: job["oof"][r["id"]] for r in records if r["id"] in job["oof"]}
    task_list, defaults, _ = tasks.select(
        records, probs, lo=job["lo"], hi=job["hi"], min_vol_mm3=job["min_vol_mm3"],
        policy=job["policy"], **job["queue"])
    queued = {t["id"] for t in task_list}
    reviewable = {r["id"] for r in records if not r["is_main"] and r["vol_mm3"] >= job["min_vol_mm3"]}

    def score(decisions):
        final, _ = apply_mod.build(voters, cons, records, decisions)
        return components.per_class_counts(final, ref.data, config.NUM_CLASSES)

    out = {"case": case, "queued": len(queued), "reviewable": len(reviewable),
           "consensus": components.per_class_counts(cons, ref.data, config.NUM_CLASSES),
           "pipeline": score(defaults)}
    if job["agent_rows"]:
        merged = apply_mod.merge(defaults, job["agent_rows"], {}, job["min_agent_conf"], job["lo"], job["hi"])
        out["pipeline+agent"] = score(merged)
        out["agent_applied"] = sum(1 for d in merged.values() if str(d.get("source", "")).startswith("agent"))
    out["perfect_review_of_queue"] = score({**defaults, **_oracle(records, queued)})
    out["perfect_review_of_all"] = score({**defaults, **_oracle(records, reviewable)})

    if job["render_dir"]:
        ct = volumes.load(job["image"]).data
        zooms = ref.zooms
        axis = volumes.infer_log_axis(ct.shape, zooms)
        window = volumes.ct_window(ct, cons > 0)
        by_id = {r["id"]: r for r in records}
        for c in volumes.REVIEW_CLASSES:
            todo = [t for t in task_list if t["cls"] == c]
            if not todo:
                continue
            _, lab, _ = components.label_class(voters, c)
            for t in todo:
                name = render.image_name(t)
                render.render(ct, cons, lab, by_id[t["id"]], zooms, axis, window, Path(job["render_dir"]) / name)
                t["image"] = f"{Path(job['render_dir']).name}/{name}"
            del lab
        out["tasks"] = task_list
    return out


@app.command("gold-final")
def gold_final(
    gold_dir: Path = typer.Option(Path("data/annotation/gold_benchmark")),
    filter_dir: Path = typer.Option(Path("data/annotation/filter")),
    agent: List[Path] = typer.Option([], help="Agent decisions on the gold components."),
    voter: List[str] = typer.Option(PAIR),
    images: Path = typer.Option(Path("data/raw/images")),
    labels: Path = typer.Option(Path("data/raw/labels")),
    postprocess_voters: bool = typer.Option(True),
    review_classes: str = typer.Option(DEFAULT_REVIEW, help="Classes queued for review, or 'all'."),
    max_per_class: int = typer.Option(80),
    audit_rate: float = typer.Option(0.0),
    audit_min: int = typer.Option(1),
    min_agent_conf: float = typer.Option(0.7),
    render_queue: bool = typer.Option(False, help="Render the deployed review queue, for an agent run on it."),
    jobs: int = typer.Option(4),
) -> None:
    """End-to-end score on the annotated logs: consensus, pipeline defaults, with agent decisions,
    and two ceilings (perfect review of the queue, perfect review of every component)."""
    from wood_seg import config
    from wood_seg.annotation import classifier

    bundle = classifier.load(filter_dir / "filter.joblib")
    oof = json.loads((filter_dir / "oof.json").read_text())
    records = json.loads((gold_dir / "components.json").read_text())
    agent_rows = _read_jsonl(list(agent))
    by_case: Dict[str, List[dict]] = {}
    for r in records:
        by_case.setdefault(r["case"], []).append(r)
    render_dir = gold_dir / "queue_crops" if render_queue else None
    job_list = [dict(case=c, label=str(labels / f"{c}.nii.gz"), image=str(images / f"{c}_0000.nii.gz"),
                     voters=list(voter), postprocess=postprocess_voters, records=recs, oof=oof,
                     lo=bundle["lo"], hi=bundle["hi"], min_vol_mm3=bundle["min_vol_mm3"],
                     policy=bundle.get("use_filter"),
                     queue=_queue(review_classes, max_per_class, audit_rate, audit_min),
                     agent_rows=agent_rows, min_agent_conf=min_agent_conf,
                     render_dir=str(render_dir) if render_dir else None)
                for c, recs in sorted(by_case.items())]
    results = []
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for r in ex.map(_gold_final_case, job_list):
            typer.echo(f"[gold-final] {r['case']}: {r['queued']}/{r['reviewable']} queued")
            results.append(r)

    variants = [v for v in ("consensus", "pipeline", "pipeline+agent", "perfect_review_of_queue",
                            "perfect_review_of_all") if any(v in r for r in results)]
    logs = sorted({_log_of(r["case"]) for r in results})
    table = {}
    for v in variants:
        per_log = [_pooled(results, v, {r["case"] for r in results if _log_of(r["case"]) == lg}) for lg in logs]
        table[v] = {}
        for name in config.CLASS_NAMES[1:]:
            vals = [d[name] for d in per_log if math.isfinite(d[name])]
            table[v][name] = sum(vals) / len(vals) if vals else math.nan
    queued = sum(r["queued"] for r in results)
    reviewable = sum(r["reviewable"] for r in results)
    doc = {"mean_over_logs": table, "queued": queued, "reviewable": reviewable,
           "agent_applied": sum(r.get("agent_applied", 0) for r in results),
           "use_filter": {config.CLASS_NAMES[c]: v for c, v in (bundle.get("use_filter") or {}).items()}}
    _dump(gold_dir / "final.json", doc, indent=1)
    if render_queue:
        _dump(gold_dir / "queue_tasks.json",
              {"set_id": "gold-queue", "tasks": [t for r in results for t in r.get("tasks", [])]}, indent=1)
    names = config.CLASS_NAMES[1:]
    typer.echo("variant".ljust(26) + "".join(n[:8].rjust(10) for n in names) + "   mean")
    for v in variants:
        vals = [table[v][n] for n in names]
        finite = [x for x in vals if math.isfinite(x)]
        typer.echo(v.ljust(26) + "".join(f"{x:10.3f}" for x in vals) + f"  {sum(finite) / len(finite):.3f}")
    typer.echo(f"queued for review: {queued} of {reviewable} reviewable components")


# --------------------------------------------------------------------------------------
# unannotated logs
# --------------------------------------------------------------------------------------
def _write_final(case_dir: Path, case: str, final, affine, provenance, zooms) -> dict:
    import numpy as np

    from wood_seg import config
    from wood_seg.annotation import scan_range, volumes
    from wood_seg.inference.slicer import to_slicer

    rng = scan_range.load_doc(case_dir)
    if rng is not None:
        scan_range.check_shape(rng, final.shape, case)
        final = scan_range.apply_ignore(final, rng["axis"], *scan_range.effective_range(rng, case))
    path = volumes.save_labels(case_dir / "final" / f"{case}.nii.gz", final, affine)
    to_slicer(path, case_dir / "final" / f"{case}.seg.nrrd")
    voxel_mm3 = float(np.prod(zooms))
    counts = np.bincount(final.ravel(), minlength=config.IGNORE_LABEL + 1)
    volumes_mm3 = {config.CLASS_NAMES[c]: float(counts[c] * voxel_mm3) for c in range(config.NUM_CLASSES)}
    volumes_mm3[config.IGNORE_NAME] = float(counts[config.IGNORE_LABEL] * voxel_mm3)
    doc = {"case": case, "class_volume_mm3": volumes_mm3, "decisions": provenance}
    _dump(case_dir / "final" / "provenance.json", doc, indent=1)
    return doc


def _run_case(case: str, voter_paths: List[Path], ct_path: Path, filter_path: Optional[Path], out_root: Path,
              min_vol_mm3: float, queue: dict, render_tasks: bool) -> dict:
    import numpy as np

    from wood_seg import config
    from wood_seg.annotation import apply as apply_mod
    from wood_seg.annotation import classifier, components, consensus, render, tasks, volumes

    voters = [volumes.load(p, np.uint8).data for p in voter_paths]
    ctv = volumes.load(ct_path)
    ct, zooms, affine = ctv.data, ctv.zooms, ctv.affine
    for p, v in zip(voter_paths, voters):
        if v.shape != ct.shape:
            raise RuntimeError(f"{p} has shape {v.shape}, CT has {ct.shape}")
    case_dir = out_root / case
    cons, agree = consensus.majority_vote(voters, config.NUM_CLASSES)
    volumes.save_labels(case_dir / "consensus.nii.gz", cons, affine)
    volumes.save_labels(case_dir / "agreement.nii.gz", agree, affine)

    axis = volumes.infer_log_axis(ct.shape, zooms)
    geom = volumes.LogGeometry.from_labels(cons, axis)
    window = volumes.ct_window(ct, cons > 0)
    wood = volumes.wood_stats(ct, cons == volumes.LABEL_WOOD)
    records = []
    for c in volumes.REVIEW_CLASSES:
        recs, _ = components.extract(case, c, voters, cons, ct, zooms, geom, wood)
        records.extend(recs)

    bundle = classifier.load(filter_path) if filter_path and filter_path.exists() else None
    probs = classifier.predict(bundle, records, n_voters=len(voters)) if bundle else None
    lo, hi = (bundle["lo"], bundle["hi"]) if bundle else (0.15, 0.85)
    task_list, defaults, summary = tasks.select(records, probs, lo=lo, hi=hi, min_vol_mm3=min_vol_mm3,
                                                policy=bundle.get("use_filter") if bundle else None, **queue)
    by_id = {r["id"]: r for r in records}
    if render_tasks:
        for c in volumes.REVIEW_CLASSES:
            todo = [t for t in task_list if t["cls"] == c]
            if not todo:
                continue
            _, lab, _ = components.label_class(voters, c)
            for t in todo:
                name = render.image_name(t)
                render.render(ct, cons, lab, by_id[t["id"]], zooms, axis, window, case_dir / "crops" / name)
                t["image"] = f"crops/{name}"
            del lab

    _dump(case_dir / "components.json", records)
    _dump(case_dir / "defaults.json", defaults)
    _dump(case_dir / "tasks.json", {"set_id": case, "tasks": task_list}, indent=1)
    meta = {"case": case, "voters": [str(p) for p in voter_paths], "ct": str(ct_path), "zooms": list(zooms),
            "axis": axis, "window": window, "wood": wood, "n_voters": len(voters),
            "filter": str(filter_path) if bundle else None, "lo": lo, "hi": hi,
            "min_vol_mm3": min_vol_mm3, "summary": summary}
    _dump(case_dir / "meta.json", meta, indent=1)
    final, prov = apply_mod.build(voters, cons, records, defaults)
    _write_final(case_dir, case, final, affine, prov, zooms)
    return meta


@app.command("case")
def case_cmd(
    case: str = typer.Option(...),
    voter: List[Path] = typer.Option(..., help="Labelmaps of the same log from different models."),
    ct: Path = typer.Option(...),
    filter_path: Path = typer.Option(Path("data/annotation/filter/filter.joblib"), "--filter"),
    out: Path = typer.Option(Path("data/annotation/cases")),
    min_vol_mm3: float = typer.Option(1.0),
    review_classes: str = typer.Option(DEFAULT_REVIEW, help="Classes queued for review, or 'all'."),
    max_per_class: int = typer.Option(80),
    audit_rate: float = typer.Option(0.0),
    audit_min: int = typer.Option(1),
    render_tasks: bool = typer.Option(True, "--render/--no-render"),
) -> None:
    """Consensus, components, filter, review tasks and a first final labelmap for one log."""
    meta = _run_case(case, voter, ct, filter_path, out, min_vol_mm3,
                     _queue(review_classes, max_per_class, audit_rate, audit_min), render_tasks)
    typer.echo(json.dumps(_clean(meta["summary"]), indent=1))


def _pairs(student: Path, teacher: Path) -> List[str]:
    return sorted(d.name for d in student.iterdir()
                  if (d / f"{d.name}.nii.gz").exists() and (teacher / d.name / f"{d.name}.nii.gz").exists())


@app.command("cases")
def cases_cmd(
    index: Optional[int] = typer.Option(None, help="Process only the index-th log, e.g. $SLURM_ARRAY_TASK_ID."),
    only: Optional[str] = typer.Option(None, help="Process only this log."),
    list_only: bool = typer.Option(False, "--list", help="Print the logs and their indices."),
    student: Path = typer.Option(Path("predictions/round2_student")),
    teacher: Path = typer.Option(Path("data/pseudo")),
    filter_path: Path = typer.Option(Path("data/annotation/filter/filter.joblib"), "--filter"),
    out: Path = typer.Option(Path("data/annotation/cases")),
    min_vol_mm3: float = typer.Option(1.0),
    review_classes: str = typer.Option(DEFAULT_REVIEW, help="Classes queued for review, or 'all'."),
    max_per_class: int = typer.Option(80),
    audit_rate: float = typer.Option(0.0),
    audit_min: int = typer.Option(1),
) -> None:
    """`case` over every log predicted by both the teacher and the student."""
    names = _pairs(student, teacher)
    if list_only:
        for i, n in enumerate(names):
            typer.echo(f"{i} {n}")
        return
    if only is not None:
        names = [only]
    elif index is not None:
        names = [names[index]]
    for n in names:
        voters = [teacher / n / f"{n}.nii.gz", student / n / f"{n}.nii.gz"]
        meta = _run_case(n, voters, student / n / "_input" / f"{n}_0000.nii.gz", filter_path, out,
                         min_vol_mm3, _queue(review_classes, max_per_class, audit_rate, audit_min), True)
        typer.echo(f"[cases] {n}: {json.dumps(_clean(meta['summary']['per_class']))}")


def _read_jsonl(paths: List[Path]) -> List[dict]:
    """Agent decisions from all files, oldest first, so a later second opinion wins."""
    rows = []
    for p in paths:
        rows.extend(json.loads(line) for line in p.read_text().splitlines() if line.strip())
    return sorted(rows, key=lambda r: r.get("at", ""))


@app.command("apply")
def apply_cmd(
    case_dir: Path = typer.Argument(...),
    agent: List[Path] = typer.Option([], help="Agent decision JSONL files; the latest decision per component wins."),
    human: List[Path] = typer.Option([], help="Decision files exported from the review page."),
    min_agent_conf: float = typer.Option(0.7),
    knot_human: Path = typer.Option(Path("data/annotation/human_knot"),
                                    help="Knot review exports; a log not marked 'leave' gets the near-bark knot step."),
) -> None:
    """Rebuild the final labelmap of one log from defaults plus agent and human decisions.

    Without --agent it uses the log folder's agent_*.jsonl. Human decisions always include every
    file in data/annotation/human/ (review-page exports cover many logs; ids of other logs are
    ignored), plus any --human files.
    """
    _apply_case(case_dir, agent, human, min_agent_conf, knot_human)


@app.command("apply-all")
def apply_all(
    cases_root: Path = typer.Option(Path("data/annotation/cases")),
    min_agent_conf: float = typer.Option(0.7),
) -> None:
    """`apply` for every log folder."""
    for case_dir in sorted(p for p in cases_root.iterdir() if (p / "meta.json").exists()):
        _apply_case(case_dir, [], [], min_agent_conf)


HUMAN_ROOT = Path("data/annotation/human")


def _human_files(extra: List[Path], case_dir: Optional[Path] = None) -> List[Path]:
    """Exported review files, oldest export first, so a later decision on the same item wins.

    A case's own ``human_decisions.json`` comes after the shared exports, explicit files last.
    """
    files = list(HUMAN_ROOT.glob("*.json")) if HUMAN_ROOT.is_dir() else []

    def exported(p: Path) -> str:
        try:
            return json.loads(p.read_text()).get("exported_at", "")
        except (OSError, json.JSONDecodeError):
            return ""

    local = [case_dir / "human_decisions.json"] if case_dir is not None else []
    return sorted(files, key=exported) + [p for p in local if p.exists()] + list(extra)


def _background_step(case_dir: Path, meta: dict, labels, before, layer, spare_insect=None, spare_crack=None):
    """Background and healthy wood from the CT (`annotation.background`), after every other class; then the log's
    healthy-wood grey in meta.json from the result (inside the valid range), the old value kept as wood_consensus."""
    import numpy as np

    from wood_seg.annotation import background, scan_range, volumes

    from wood_seg.annotation import voids

    ct = volumes.load(meta["ct"]).data
    rulings = voids.load_rulings(voids.RULINGS).get(meta["case"], [])
    gap = None
    cdir = case_dir / "crack"
    if (cdir / "codes.nii.gz").exists() and (cdir / "status.json").exists() and \
            json.loads((cdir / "status.json").read_text()).get("applied"):
        gap = volumes.load(cdir / "codes.nii.gz", np.uint8).data == 1      # the redrawn crack (rules.CODE_CRACK)
    mouths = np.zeros(labels.shape, bool)
    pockets = np.zeros(labels.shape, bool)
    gallery_crack = np.zeros(labels.shape, bool)
    # round 10: the voxels the round's rules took from Healthy wood (closed air made Insect, air at the rot's edge made
    # Rot); the pins read them as the wood the author saw when drawing
    seen_wood = np.zeros(labels.shape, bool)
    from wood_seg.annotation.bark import refine as bark_refine

    # round 7: where a ruling moves the bark line deeper by the inner bark, the cambium galleries lie that much above
    # the wood
    gal_wood = voids.GAL_WOOD_MM + bark_refine.read_deeper(meta["case"])
    out, stats = background.apply(labels, ct, int(meta["axis"]), meta["zooms"], before=before, layer=layer,
                                  rulings=rulings, gap=gap, mouths=mouths, pockets=pockets,
                                  gallery_crack=gallery_crack, spare_insect=spare_insect, spare_crack=spare_crack,
                                  gallery_wood_mm=gal_wood, seen_wood=seen_wood)
    del gap
    from wood_seg.annotation import rot_zone, seam

    if rot_zone.ruled(meta["case"]):
        # round 7: fissure networks in decayed heartwood are rot on this log (the author's DUB_36 #125); round 10:
        # the air pockets at the edge of the rot too (#140-#144), read by the pins as the wood the author saw
        rz_air = voids.air_level(ct, out != background.BACKGROUND)
        out, stats["rot_zone"] = rot_zone.apply(out, meta["zooms"], int(meta["axis"]), ct=ct,
                                                thr=float(background.air_threshold(ct)), air=rz_air, mark=seen_wood)
    seam_cls = seam.read_ruling(meta["case"])
    if seam_cls is not None:
        # round 7: the thin seam between attached bark and the wood, as the author draws it on this log
        out, stats["seam"] = seam.apply(out, meta["zooms"], int(meta["axis"]), seam_cls)
    from wood_seg.annotation import bark_split

    if bark_split.ruled(meta["case"]):
        # 2026-11-30: Bark along an internal split is not the bark layer (DUB_18); before the pins, so they still win
        from wood_seg.annotation import scan_range as _sr

        _rng = _sr.load_doc(case_dir)
        _s, _e = _sr.effective_range(_rng, meta["case"]) if _rng is not None else (0, out.shape[int(meta["axis"])])
        out, stats["bark_split"] = bark_split.apply(out, ct, meta["zooms"], int(meta["axis"]), _s, _e)
    from wood_seg.annotation import pins as pins_mod

    pins = pins_mod.load(meta["case"])
    if pins:
        # the user's pins as local corrections, last (review 2, 2026-10-27); a pin reaches half the page's frame
        # spacing along the log (36 frames over the scanned range)
        axis = int(meta["axis"])
        log = background.log_masks(ct, axis, meta["zooms"])[0]
        half = pins_mod.reach(case_dir, ct.shape[axis])
        air = voids.air_level(ct, log)
        w = np.asarray(ct)[out == volumes.LABEL_WOOD]
        wood = float(np.median(w[:: max(w.size // 1_000_000, 1)])) if w.size else air
        del w
        held = int((mouths & (out == volumes.LABEL_CRACK)).sum())
        before_pins = out.copy()
        out, recs = pins_mod.apply(out, ct, log, pins, meta["zooms"], axis, half, air, wood,
                                   float(background.air_threshold(ct)), layer=layer, mouths=mouths,
                                   pockets=pockets, gallery_crack=gallery_crack, seen_wood=seen_wood)
        pinned = out != before_pins
        del log, before_pins
        stats["pins"] = {"n": len(recs), "ok": sum(r["ok"] for r in recs), "half_slices": half,
                         "crack_mouth_drawn_over": held - int((mouths & (out == volumes.LABEL_CRACK)).sum())}
        _dump(case_dir / "pins.json", {"params": pins_mod.PARAMS, "half_slices": half, "pins": recs}, indent=1)
    else:
        pinned = None
    del mouths, pockets, gallery_crack, seen_wood
    from wood_seg.annotation import edits as edits_mod

    ed = edits_mod.load(meta["case"])
    if ed and int(meta["axis"]) != 2:
        # the edits' coordinates are the pin page's (the log along axis 2), as for the pins
        stats["edits"] = {"n": len(ed), "voxels": 0, "skipped": [e.get("id") for e in ed], "why": "log not along axis 2"}
        ed = []
    if ed:
        # round 9 (2026-12-01): Claude's manual edits from the review of every log, exact and one reason each
        # (configs/edits.json); after the pins on the labels the release has, never on a voxel a pin set, so the
        # author's drawings still win and a dry run on the release is what the rebuild does (run before the pins, the
        # DUB_35 pocket joined 35 cm3 instead of 10.6 and its cap skipped it)
        out, erecs = edits_mod.apply(out, ct, ed, meta["zooms"], keep=pinned)
        stats["edits"] = {"n": len(erecs), "voxels": sum(r["voxels"] for r in erecs),
                          "skipped": [r["id"] for r in erecs if r["skipped"]]}
        _dump(case_dir / "edits.json", {"edits": erecs}, indent=1)
    else:
        (case_dir / "edits.json").unlink(missing_ok=True)       # no stale record of edits since removed
    if pinned is not None and rot_zone.ruled(meta["case"]):
        # round 10: the air at the edge of the rot the author's pins painted (the pocket step ran before the pins;
        # DUB_36 #142's ring shake), never a voxel a pin set
        out, stats["rot_zone_after_pins"] = rot_zone.pockets_after_pins(
            out, meta["zooms"], int(meta["axis"]), ct, float(background.air_threshold(ct)), rz_air, pinned)
    from wood_seg.annotation import reconcile as reconcile_mod

    # round 11 (2026-12-13): crack pieces confined to a few millimetres along the log are galleries cut across (the
    # README's convention), never a pinned voxel nor one of the author's crack decisions
    out, stats["cut_across"] = reconcile_mod.galleries_cut_across(out, meta["zooms"], int(meta["axis"]), keep=pinned,
                                                                  spare=spare_crack, ct=ct,
                                                                  thr=float(background.air_threshold(ct)))
    # round 9: what the pins left behind (crack remnants beside a pinned gallery, knot fragments), never a pinned voxel
    out, stats["after_pins"] = reconcile_mod.after_pins(out, ct, meta["zooms"], float(background.air_threshold(ct)),
                                                        keep=pinned)
    del pinned
    fin = edits_mod.load(meta["case"], stage="final") if int(meta["axis"]) == 2 else []
    if fin:
        # round 12 (2026-12-17): Claude's edits the author asked for after drawing their pins (DUB_36: "the middle part
        # should be basically all rot not crack"), after every rule and the clean-up, so nothing re-decides them; may
        # change a pinned voxel (the edit's "asked" quotes the request); the author's Slicer edits still come after
        out, frecs = edits_mod.apply(out, ct, fin, meta["zooms"], keep=None)
        stats["edits_final"] = {"n": len(frecs), "voxels": sum(r["voxels"] for r in frecs),
                                "stale": sum(r.get("stale", 0) for r in frecs),
                                "skipped": [r["id"] for r in frecs if r["skipped"]]}
        _dump(case_dir / "edits_final.json", {"edits": frecs}, indent=1)
    else:
        (case_dir / "edits_final.json").unlink(missing_ok=True)
    from wood_seg.annotation import slicer_edits

    hand = slicer_edits.load(meta["case"])
    if hand is not None:
        # 2026-12-12: the author's own edits in 3D Slicer (scripts/slicer_edit.sh), exact voxels in the release's
        # x, y, z; last, so no rule changes them (label 7, set after this step, still wins on the scan ends)
        out, stats["slicer_edits"] = slicer_edits.apply(out, hand)
    wood = out == volumes.LABEL_WOOD
    rng = scan_range.load_doc(case_dir)
    if rng is not None:
        start, end = scan_range.effective_range(rng, meta["case"])
        view = np.moveaxis(wood, int(meta["axis"]), 0)
        view[:start] = False
        view[end:] = False
    stats_wood = [round(x, 1) for x in volumes.wood_stats(ct, wood)]
    del ct, wood
    _dump(case_dir / "background.json", {"params": background.PARAMS, "stats": stats, "wood": stats_wood}, indent=1)
    path = case_dir / "meta.json"
    doc = json.loads(path.read_text())
    if doc.get("wood") != stats_wood:
        doc.setdefault("wood_consensus", doc.get("wood"))
        doc["wood"] = stats_wood
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=1))
        tmp.replace(path)
    typer.echo(f"[apply] {meta['case']}: background/wood {stats}, wood grey {stats_wood}")
    return out


def _decided(case_dir: Path, agent: List[Path], human: List[Path], min_agent_conf: float, crack: bool = True) -> dict:
    """A log's labels from its component decisions (human > agent > default), with the rot levels (step 1b) and the
    redrawn cracks (once `crack-apply` marked them; not with *crack* off), before the knot step and the bark layer."""
    import numpy as np

    from wood_seg.annotation import apply as apply_mod
    from wood_seg.annotation import volumes

    agent = list(agent) or sorted(case_dir.glob("agent_*.jsonl"))
    human = _human_files(human, case_dir)
    meta = json.loads((case_dir / "meta.json").read_text())
    voters = [volumes.load(p, np.uint8).data for p in meta["voters"]]
    cons = volumes.load(case_dir / "consensus.nii.gz", np.uint8)
    records = json.loads((case_dir / "components.json").read_text())
    defaults = json.loads((case_dir / "defaults.json").read_text())
    human_d: Dict[str, dict] = {}
    for p in human:
        human_d.update(json.loads(p.read_text()).get("decisions", {}))
    decisions = apply_mod.merge(defaults, _read_jsonl(agent), human_d, min_agent_conf,
                                meta["lo"], meta["hi"])
    final, prov = apply_mod.build(voters, cons.data, records, decisions)
    if (case_dir / "rot" / "objects.json").exists():          # step 1b: the chosen rot level per object
        from wood_seg.annotation.rot.pipeline import apply_case_levels

        final, prov = apply_case_levels(case_dir, meta["case"], final, voters, human_d, prov)
    from wood_seg.annotation.crack.logs import apply_if_ready

    if crack:
        final = apply_if_ready(case_dir, final)      # redrawn cracks, once their review is applied (crack-apply)
    return {"meta": meta, "voters": voters, "affine": cons.affine, "records": records, "decisions": decisions,
            "labels": final, "provenance": prov}


def _apply_case(case_dir: Path, agent: List[Path], human: List[Path], min_agent_conf: float,
                knot_human: Path = Path("data/annotation/human_knot")) -> None:
    import numpy as np

    from wood_seg.annotation import apply as apply_mod
    from wood_seg.annotation import volumes

    d = _decided(case_dir, agent, human, min_agent_conf)
    meta, voters, records, decisions, final = d["meta"], d["voters"], d["records"], d["decisions"], d["labels"]
    from wood_seg.annotation.bark.refine import layer_path as _layer_path

    layer_path = _layer_path(case_dir / "bark")          # the refined layer once `bark-refine` wrote it
    layer, before_layer = None, final
    if layer_path.exists():
        from wood_seg.annotation import knot
        from wood_seg.annotation.knot import review as knot_review
        from wood_seg.annotation.bark.layer import apply_layer

        layer = volumes.load(layer_path, np.uint8).data
        keep = None
        rev = knot.revision(layer_path)
        if knot_review.effective(knot_review.read_docs(knot_human), meta["case"], rev,
                                 knot_review.read_rulings(knot_review.RULINGS)) == "apply":
            # after the component decisions, before the bark layer (docs/superpowers/specs/2026-10-11-knot-near-bark-design.md)
            protect = apply_mod.kept_mask(voters, records, decisions, knot.KNOT)
            kp = knot_review.ruling_params(meta["case"])
            final, keep, stats = knot.near_bark(final, layer, int(meta["axis"]), meta["zooms"], protect, params=kp)
            _dump(case_dir / "knot" / "applied.json", {"rev": rev, "params": kp, "stats": stats}, indent=1)
            typer.echo(f"[apply] {meta['case']}: knot near the bark {stats}")
        else:
            (case_dir / "knot" / "applied.json").unlink(missing_ok=True)
            # the user's knot keeps stay Knot inside the bark layer on these logs too, as they do where the step
            # applies (the review of 2026-10-19: 3 keeps on DUB_17/22/40 had become Bark)
            from wood_seg.annotation.bark.layer import BARK as LAYER_BARK

            protect = apply_mod.kept_mask(voters, records, decisions, knot.KNOT)
            if protect.any():
                keep = protect & (final == knot.KNOT) & (layer == LAYER_BARK)
        before_layer = final
        final = apply_layer(final, layer, meta["case"], keep=keep)
    # the author's insect keeps and crack relabels outrank the insect/crack rule (round 6 audit)
    spare_i = apply_mod.written_as(voters, records, decisions, 6)
    spare_c = apply_mod.written_as(voters, records, decisions, 5)
    final = _background_step(case_dir, meta, final, before_layer, layer, spare_i, spare_c)
    del spare_i, spare_c
    _dump(case_dir / "decisions.json", decisions)
    doc = _write_final(case_dir, meta["case"], final, d["affine"], d["provenance"], meta["zooms"])
    conflicts = sum(1 for d in decisions.values() if "conflict" in d)
    typer.echo(f"[apply] {meta['case']}: {len(decisions)} components, {conflicts} agent/filter conflicts")
    typer.echo(json.dumps(_clean(doc["class_volume_mm3"]), indent=1))


# --------------------------------------------------------------------------------------
# partially scanned log ends
# --------------------------------------------------------------------------------------
def _scan_range_case(case_dir: Path, t: float, margin_mm: float, rebuild: bool) -> dict:
    from wood_seg.annotation import scan_range, volumes

    meta = json.loads((case_dir / "meta.json").read_text())
    ctv = volumes.load(meta["ct"])
    axis = volumes.infer_log_axis(ctv.data.shape, ctv.zooms)
    areas = scan_range.cross_section_areas(ctv.data, axis)
    doc = scan_range.range_doc(areas, ctv.zooms[axis], axis, t, margin_mm)
    scan_range.save_doc(case_dir, doc)
    doc = scan_range.load_doc(case_dir)
    scan_range.render_qa(ctv.data, doc, meta["window"], case_dir / "qa" / "scan_range.png", case_dir.name)
    if rebuild:
        _apply_case(case_dir, [], [], 0.7)
    start, end = scan_range.effective_range(doc, case_dir.name)
    typer.echo(f"[scan-range] {case_dir.name}: keep [{start}, {end}) of {doc['n_slices']}"
               f"{' (override)' if doc.get('override') else ''}{'  CHECK ' + ','.join(doc['warn']) if doc['warn'] else ''}")
    return doc


@app.command("scan-range")
def scan_range_cmd(
    index: Optional[int] = typer.Option(None, help="Process only the index-th log, e.g. $SLURM_ARRAY_TASK_ID."),
    only: Optional[str] = typer.Option(None, help="Process only this log."),
    cases_root: Path = typer.Option(Path("data/annotation/cases")),
    t: float = typer.Option(0.8, help="Minimum cross-section, as a fraction of the end's reference."),
    margin_mm: float = typer.Option(5.0, help="Extra cut at an end that had partial slices."),
    rebuild: bool = typer.Option(True, "--rebuild/--no-rebuild", help="Rebuild the final labels afterwards."),
) -> None:
    """Find each log's fully scanned slices, mark the ends 'ignore' and write a QA image."""
    names = sorted(d.name for d in cases_root.iterdir() if (d / "meta.json").exists())
    if only is not None:
        names = [only]
    elif index is not None:
        names = [names[index]]
    for name in names:
        _scan_range_case(cases_root / name, t, margin_mm, rebuild)


@app.command("scan-range-report")
def scan_range_report(
    cases_root: Path = typer.Option(Path("data/annotation/cases")),
    out: Path = typer.Option(Path("data/annotation/scan_ranges")),
) -> None:
    """One page with every log's cut, to check by scrolling once."""
    import html

    from wood_seg.annotation import scan_range

    rows = []
    (out / "img").mkdir(parents=True, exist_ok=True)
    for case_dir in sorted(p for p in cases_root.iterdir() if (p / "valid_range.json").exists()):
        doc = scan_range.load_doc(case_dir)
        start, end = scan_range.effective_range(doc, case_dir.name)
        png = case_dir / "qa" / "scan_range.png"
        if png.exists():
            shutil.copyfile(png, out / "img" / f"{case_dir.name}.png")
        mm = doc.get("slice_mm", 0.0)
        note = "manual override" if doc.get("override") else ("CHECK " + ", ".join(doc["warn"]) if doc.get("warn") else "")
        rows.append(f"<section><h2>{html.escape(case_dir.name)}</h2><p>cut {start} slices ({start * mm:.0f} mm) "
                    f"at the start, {doc['n_slices'] - end} ({(doc['n_slices'] - end) * mm:.0f} mm) at the end "
                    f"of {doc['n_slices']} <b>{html.escape(note)}</b></p>"
                    f"<img src=\"img/{html.escape(case_dir.name)}.png\" loading=\"lazy\"></section>")
    page = ("<!doctype html><meta charset=utf-8><title>Scan Range Check</title><style>"
            "body{font:15px system-ui;margin:16px;max-width:1100px}img{width:100%;border:1px solid #ccc}"
            "h2{margin:24px 0 4px}</style><h1>Partially scanned ends</h1><p>Grey in each plot is marked "
            "ignore. If a cut looks wrong, set <code>\"override\": {\"start\": s, \"end\": e}</code> in that "
            "log's <code>valid_range.json</code> and run <code>wood-seg annotate apply</code> on it.</p>"
            + "".join(rows))
    (out / "index.html").write_text(page)
    typer.echo(f"[scan-range-report] {len(rows)} logs -> {out / 'index.html'}")


# --------------------------------------------------------------------------------------
# human review queue
# --------------------------------------------------------------------------------------
def _latest_agent(case_dir: Path, pattern: str) -> Dict[str, dict]:
    latest: Dict[str, dict] = {}
    for row in _read_jsonl(sorted(case_dir.glob(pattern))):
        latest[row["id"]] = row
    return latest


def _queue_reason(t: dict, a: Optional[dict], min_conf: float) -> Optional[str]:
    if a is None:
        return "no agent decision"
    if a.get("verdict") not in ("keep", "delete", "relabel") or float(a.get("confidence", 0)) < min_conf:
        return "agent unsure"
    if a["verdict"] != t["default"]:
        return "agent and filter disagree"
    if t["why"] == "audit":
        return "random audit"
    return None


def _outside_range(case_dir: Path) -> set:
    """Ids of components lying mostly in the ignored (partially scanned) ends of the log."""
    from wood_seg.annotation import scan_range

    rng = scan_range.load_doc(case_dir)
    comps = case_dir / "components.json"
    if rng is None or not comps.exists():
        return set()
    start, end = scan_range.effective_range(rng, case_dir.name)
    return {r["id"] for r in json.loads(comps.read_text())
            if scan_range.outside_fraction(r["bbox"], rng["axis"], start, end) > 0.5}


@app.command("review-queue")
def review_queue(
    cases_root: Path = typer.Option(Path("data/annotation/cases")),
    out: Path = typer.Option(Path("data/annotation/review")),
    agent_glob: str = typer.Option("agent_*.jsonl"),
    min_agent_conf: float = typer.Option(0.7),
    set_id: Optional[str] = typer.Option(None),
    classes: str = typer.Option("all", help="Classes to include, e.g. 'Insect damage'; audit items are always kept."),
) -> None:
    """Collect what still needs a human into one self-contained review page."""
    wanted = _classes(classes)
    queue = []
    for case_dir in sorted(p for p in cases_root.iterdir() if (p / "tasks.json").exists()):
        agent = _latest_agent(case_dir, agent_glob)
        outside = _outside_range(case_dir)
        for t in json.loads((case_dir / "tasks.json").read_text())["tasks"]:
            if t["id"] in outside:
                continue
            a = agent.get(t["id"])
            reason = _queue_reason(t, a, min_agent_conf)
            if reason is None or "image" not in t:
                continue
            if wanted is not None and t["cls"] not in wanted and t["why"] != "audit":
                continue
            dst = out / "crops" / case_dir.name / Path(t["image"]).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(case_dir / t["image"], dst)
            queue.append({**t, "image": str(dst.relative_to(out)), "agent": a, "queued": reason})
    sid = set_id or f"review-{len(queue)}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tasks.js").write_text("window.REVIEW = " + json.dumps(_clean({"set_id": sid, "tasks": queue})) + ";\n")
    shutil.copyfile(Path(__file__).with_name("review_page.html"), out / "index.html")
    reasons: Dict[str, int] = {}
    for q in queue:
        reasons[q["queued"]] = reasons.get(q["queued"], 0) + 1
    typer.echo(f"[review] {len(queue)} items -> {out / 'index.html'}  {reasons}")


from wood_seg.annotation.bark import commands as _bark  # noqa: E402
from wood_seg.annotation.crack import commands as _crack  # noqa: E402
from wood_seg.annotation.rot import commands as _rot  # noqa: E402

_bark.register(app)
_rot.register(app)
_crack.register(app)

from wood_seg.annotation.knot import commands as _knot  # noqa: E402

_knot.register(app)

from wood_seg.annotation import final_gold as _final  # noqa: E402

_final.register(app)
