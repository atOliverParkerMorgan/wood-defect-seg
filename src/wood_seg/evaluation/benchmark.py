"""Benchmark scoring of a model's predictions against the gold parts.

Per case and class: pooled Dice counts, surface Dice at 1 mm and centreline Dice (`annotation.crack.metrics.scores`,
which works for any binary mask); for insect damage also detection counts over 26-connected components. Per log
(parts pooled), then the mean over logs, with:

- ``mean_present``: the mean over the logs whose gold has the class (dub_11 and dub_5 have no insect damage, so any
  insect predicted there scores Dice 0 in the plain mean) and the voxels predicted on the others (``absent_fp``);
- a percentile bootstrap over logs (n = 5: wide by construction; report it next to every mean);
- insect detection: recall over gold components, precision over predicted components, F1, pooled per log.

    wood-seg bench-eval --pred-dir PRED --gold-dir data/raw/labels_final_v2 --out results/bench/<model>.json
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from scipy import ndimage as ndi

from wood_seg.data.splits import log_of
from wood_seg.evaluation.metrics import dice_from_counts as _dice

CLASSES = {1: "Healthy wood", 2: "Knot", 3: "Rot", 4: "Bark", 5: "Crack", 6: "Insect damage"}
THIN = (5, 6)                         # classes where centreline Dice means something
DETECT = 6                            # insect galleries are scored as objects too
MIN_COMPONENT_VOX = 5
S26 = np.ones((3, 3, 3), bool)


def detection_counts(pred: np.ndarray, gold: np.ndarray, min_vox: int = MIN_COMPONENT_VOX) -> Dict[str, int]:
    """Components of gold found by pred (any overlap) and predicted components that touch gold."""
    g, ng = ndi.label(gold, S26)
    p, npred = ndi.label(pred, S26)
    gs = np.bincount(g.ravel(), minlength=ng + 1)
    ps = np.bincount(p.ravel(), minlength=npred + 1)
    g_ids = [i for i in range(1, ng + 1) if gs[i] >= min_vox]
    p_ids = [i for i in range(1, npred + 1) if ps[i] >= min_vox]
    hit_g = set(np.unique(g[pred & (g > 0)]).tolist())
    hit_p = set(np.unique(p[gold & (p > 0)]).tolist())
    return {"gold": len(g_ids), "found": sum(1 for i in g_ids if i in hit_g),
            "pred": len(p_ids), "true": sum(1 for i in p_ids if i in hit_p)}


def score_case(pred: np.ndarray, gold: np.ndarray, zooms: Sequence[float], axis: int) -> dict:
    from wood_seg.annotation.crack.metrics import scores

    if pred.shape != gold.shape:
        raise ValueError(f"prediction {pred.shape} and gold {gold.shape} differ")
    out = {}
    for c in CLASSES:
        s = scores(pred == c, gold == c, zooms, axis)
        if c not in THIN:
            s["cl"] = [0, 0, 0, 0]          # skip the per-slice skeletons where they mean nothing (cost)
        out[str(c)] = s
    out["detect"] = detection_counts(pred == DETECT, gold == DETECT)
    return out


def _cldice(cl: Sequence[int]) -> float:
    tprec = cl[0] / cl[1] if cl[1] else math.nan
    tsens = cl[2] / cl[3] if cl[3] else math.nan
    if not (math.isfinite(tprec) and math.isfinite(tsens)) or tprec + tsens == 0:
        return math.nan
    return 2 * tprec * tsens / (tprec + tsens)


def _add(a: List[int], b: List[int]) -> List[int]:
    return [x + y for x, y in zip(a, b)]


def per_log(cases: Dict[str, dict]) -> Dict[str, dict]:
    logs: Dict[str, dict] = {}
    for case, s in cases.items():
        lg = logs.setdefault(log_of(case), {str(c): {"dice": [0, 0, 0], "nsd1": [0, 0], "cl": [0, 0, 0, 0]}
                                            for c in CLASSES} | {"detect": {"gold": 0, "found": 0, "pred": 0, "true": 0}})
        for c in CLASSES:
            for k in ("dice", "nsd1", "cl"):
                lg[str(c)][k] = _add(lg[str(c)][k], s[str(c)][k])
        for k in lg["detect"]:
            lg["detect"][k] += s["detect"][k]
    out = {}
    for name, lg in logs.items():
        row = {}
        for c, cname in CLASSES.items():
            t = lg[str(c)]
            present = t["dice"][0] + t["dice"][2] > 0
            row[cname] = {"dice": _dice(*t["dice"]), "nsd1": t["nsd1"][0] / t["nsd1"][1] if t["nsd1"][1] else math.nan,
                          "cldice": _cldice(t["cl"]) if c in THIN else math.nan, "present": present,
                          "fp_vox": t["dice"][1]}
        d = lg["detect"]
        rec = d["found"] / d["gold"] if d["gold"] else math.nan
        prec = d["true"] / d["pred"] if d["pred"] else math.nan
        f1 = 2 * rec * prec / (rec + prec) if math.isfinite(rec) and math.isfinite(prec) and rec + prec else math.nan
        row["insect_detection"] = {**d, "recall": rec, "precision": prec, "f1": f1}
        out[name] = row
    return out


def _mean(xs: Iterable[float]) -> float:
    v = [x for x in xs if isinstance(x, float) and math.isfinite(x)]
    return sum(v) / len(v) if v else math.nan


def bootstrap(values: Sequence[float], n: int = 2000, seed: int = 0) -> List[float]:
    """Percentile 95 % interval of the mean over resampled logs."""
    v = [x for x in values if math.isfinite(x)]
    if len(v) < 2:
        return [math.nan, math.nan]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(v) for _ in v) / len(v) for _ in range(n))
    return [means[int(0.025 * n)], means[int(0.975 * n) - 1]]


def summarize(cases: Dict[str, dict]) -> dict:
    logs = per_log(cases)
    names = sorted(logs)
    summary = {"logs": names, "per_log": logs, "mean": {}, "mean_present": {}, "ci95": {}, "absent_fp_vox": {}}
    for cname in CLASSES.values():
        for metric in ("dice", "nsd1", "cldice"):
            vals = [logs[lg][cname][metric] for lg in names]
            summary["mean"].setdefault(cname, {})[metric] = _mean(vals)
            pres = [logs[lg][cname][metric] for lg in names if logs[lg][cname]["present"]]
            summary["mean_present"].setdefault(cname, {})[metric] = _mean(pres)
        summary["ci95"][cname] = bootstrap([logs[lg][cname]["dice"] for lg in names if logs[lg][cname]["present"]])
        summary["absent_fp_vox"][cname] = {lg: logs[lg][cname]["fp_vox"] for lg in names if not logs[lg][cname]["present"]}
    per_log_mean = [_mean([logs[lg][c]["dice"] for c in CLASSES.values() if logs[lg][c]["present"]]) for lg in names]
    summary["mean_dice_1_6_present"] = _mean([summary["mean_present"][c]["dice"] for c in CLASSES.values()])
    summary["mean_dice_1_6"] = _mean([summary["mean"][c]["dice"] for c in CLASSES.values()])
    summary["ci95_mean_dice_1_6"] = bootstrap(per_log_mean)
    det = {k: sum(logs[lg]["insect_detection"][k] for lg in names) for k in ("gold", "found", "pred", "true")}
    rec = det["found"] / det["gold"] if det["gold"] else math.nan
    prec = det["true"] / det["pred"] if det["pred"] else math.nan
    summary["insect_detection_pooled"] = {**det, "recall": rec, "precision": prec,
                                          "f1": 2 * rec * prec / (rec + prec) if math.isfinite(rec) and math.isfinite(prec) and rec + prec else math.nan}
    return summary


def _score_file(job) -> tuple:
    import nibabel as nib

    from wood_seg.annotation.volumes import infer_log_axis

    c, pred_dir, gold_dir = job
    g = nib.load(str(gold_dir / f"{c}.nii.gz"))
    gold = np.asarray(g.dataobj, np.uint8)
    pred = np.asarray(nib.load(str(pred_dir / f"{c}.nii.gz")).dataobj, np.uint8)
    zooms = tuple(float(z) for z in g.header.get_zooms()[:3])
    return c, score_case(pred, gold, zooms, infer_log_axis(gold.shape, zooms))


def evaluate(pred_dir: Path, gold_dir: Path, cases: Optional[Sequence[str]] = None, workers: int = 1) -> dict:
    """Score every prediction that has a gold part. ``workers`` > 1 scores cases in parallel processes (a whole gold
    part peaks at about 5.6 GB, so 6 workers fit a 60 GB node); the result is the same."""
    pred_dir, gold_dir = Path(pred_dir), Path(gold_dir)
    names = cases or sorted(p.name[: -len(".nii.gz")] for p in pred_dir.glob("*.nii.gz")
                            if (gold_dir / p.name).exists())
    jobs = [(c, pred_dir, gold_dir) for c in names]
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
            per_case = dict(ex.map(_score_file, jobs))
    else:
        per_case = dict(map(_score_file, jobs))
    return {"pred_dir": str(pred_dir), "gold_dir": str(gold_dir), "cases": per_case, "summary": summarize(per_case)}


def table(results: Dict[str, dict]) -> str:
    """A markdown table of several models' summaries: Dice per class (over the logs that have it), mean, its
    bootstrap interval, crack surface Dice and clDice, insect detection F1."""
    head = ["model"] + [c.replace(" damage", "") for c in CLASSES.values()] + ["mean", "95 % CI", "crack NSD", "crack clDice", "insect F1"]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    f = lambda x: "–" if not (isinstance(x, float) and math.isfinite(x)) else f"{x:.3f}"  # noqa: E731
    for name, r in results.items():
        s = r["summary"]
        ci = s["ci95_mean_dice_1_6"]
        rows.append("| " + " | ".join([name] + [f(s["mean_present"][c]["dice"]) for c in CLASSES.values()] +
                                      [f(s["mean_dice_1_6_present"]), f"{f(ci[0])}-{f(ci[1])}",
                                       f(s["mean"]["Crack"]["nsd1"]), f(s["mean"]["Crack"]["cldice"]),
                                       f(s["insect_detection_pooled"]["f1"])]) + " |")
    return "\n".join(rows)


def _signed(diffs: Dict[str, float], n: int, seed: int) -> dict:
    v = {lg: d for lg, d in diffs.items() if isinstance(d, float) and math.isfinite(d)}
    return {"diff": v, "mean": _mean(v.values()), "ci95": bootstrap(list(v.values()), n, seed),
            "better": sum(d > 0 for d in v.values()), "worse": sum(d < 0 for d in v.values())}


def paired(base: dict, other: dict, n: int = 2000, seed: int = 0) -> dict:
    """``other`` minus ``base``, log by log, on the logs both were scored on: per class over the logs whose gold has
    it, and for the per-log mean over those classes. The bootstrap resamples the logs' differences, so the shared
    difficulty of a log cancels; two intervals that overlap side by side can still give a paired difference that
    excludes 0."""
    if base.get("gold_dir") != other.get("gold_dir"):
        raise ValueError(f"scored against different golds: {base.get('gold_dir')} and {other.get('gold_dir')}")
    a, b = base["summary"]["per_log"], other["summary"]["per_log"]
    logs = sorted(set(a) & set(b))
    out = {"logs": logs, "classes": {}}
    for c in CLASSES.values():
        out["classes"][c] = _signed({lg: b[lg][c]["dice"] - a[lg][c]["dice"] for lg in logs
                                     if a[lg][c]["present"] and b[lg][c]["present"]}, n, seed)
    log_mean = lambda r, lg: _mean([r[lg][c]["dice"] for c in CLASSES.values() if r[lg][c]["present"]])  # noqa: E731
    out["mean_1_6"] = _signed({lg: log_mean(b, lg) - log_mean(a, lg) for lg in logs}, n, seed)
    return out


def compare_table(base_name: str, base: dict, others: Dict[str, dict]) -> str:
    """A markdown table of paired differences (other - base): per class and for the mean, the mean difference over
    logs, its paired bootstrap interval and the logs better/worse."""
    head = ["comparison"] + [c.replace(" damage", "") for c in CLASSES.values()] + ["mean"]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    f = lambda x: "–" if not (isinstance(x, float) and math.isfinite(x)) else f"{x:+.3f}"  # noqa: E731
    cell = lambda s: f"{f(s['mean'])} [{f(s['ci95'][0])}, {f(s['ci95'][1])}] {s['better']}/{s['worse']}"  # noqa: E731
    for name, r in others.items():
        p = paired(base, r)
        rows.append("| " + " | ".join([f"{name} - {base_name}"] + [cell(p["classes"][c]) for c in CLASSES.values()]
                                      + [cell(p["mean_1_6"])]) + " |")
    return "\n".join(rows) + "\n\neach cell: mean difference over logs [paired 95 % bootstrap interval] logs better/worse"


def save(result: dict, out: Path) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1, default=lambda x: None))
