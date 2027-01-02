#!/usr/bin/env python3
"""Official evaluation script of the oak-log CT defect dataset (v1.0). Needs only numpy, scipy and nibabel.

    python benchmark/evaluate.py --pred PRED --ref test --split benchmark/splits.json --set test [--out results.json]
    python benchmark/evaluate.py --pred PRED --ref train --split benchmark/splits.json --set cv_stems --fold 0 --ignore-dir train
    ... --ref-name labels_hand (test) or labels_benchmark (train) scores against another label file of the package

PRED holds one <case>.nii.gz per case (e.g. log_33_part0.nii.gz, log_06.nii.gz), labels 0-6, on the grid of the case's CT.
--ref is the package's test/ or train/ folder (<case>/labels.nii.gz) or a flat folder of <case>.nii.gz; label 7 in a
reference is not scored. With --split, every case of the set must have a prediction (--allow-missing scores only those
present and says which are missing).
Scores per case and class, pooled over the cases of one log (a log's parts are one sample), then averaged over logs:

  Dice              per class 1-6 over the logs whose reference has the class
  NSD@1mm           normalised surface Dice at 1 mm (Bark also at 4.5 mm, the largest per-log inner-bark offset)
  insect detection  recall / precision / F1 over 26-connected components of at least 5 voxels (any overlap)
  insect split      Dice of label 6 within 5 mm of the reference's bark or the log's outside ("cambium") and deeper
  95 % CI           percentile bootstrap over logs (2,000 resamples), recomputing the same statistic per resample

--ignore-dir: the package's train/ folder (<case>/convention_mask.nii.gz) or a flat folder of <case>.nii.gz masks;
non-zero voxels are left out of every count (voxels decided by a per-log rule, tables/conventions.csv). The scores
match the code repository's `wood-seg bench-eval` except for clDice, which needs scikit-image.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

CLASSES = {1: "Healthy wood", 2: "Knot", 3: "Rot", 4: "Bark", 5: "Crack", 6: "Insect galleries"}
S26 = np.ones((3, 3, 3), bool)
NSD_MM, BARK_TOL_MM, CAMBIUM_MM, MIN_VOX = 1.0, 4.5, 5.0, 5


def volume(folder: Path, case: str, name: str):
    """<folder>/<case>.nii.gz (flat) or <folder>/<case>/<name>.nii.gz (the package's layout), else None."""
    for p in (folder / f"{case}.nii.gz", folder / case / f"{name}.nii.gz"):
        if p.exists():
            return p
    return None


def log_of(case: str) -> str:
    return re.sub(r"_part\d+$", "", case)


def _box(mask, margin):
    idx = np.argwhere(mask)
    if not len(idx):
        return None
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + 1 + margin, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def nsd(p, g, zooms, tol):
    sl = _box(p | g, np.array([int(math.ceil(tol / z)) + 1 for z in zooms]))
    if sl is None:
        return [0, 0]
    P, G = p[sl], g[sl]
    bP, bG = P & ~ndi.binary_erosion(P, S26), G & ~ndi.binary_erosion(G, S26)
    if not (bP.any() and bG.any()):
        return [0, int(bP.sum() + bG.sum())]
    ok = int((ndi.distance_transform_edt(~bP, sampling=zooms)[bG] <= tol).sum())
    ok += int((ndi.distance_transform_edt(~bG, sampling=zooms)[bP] <= tol).sum())
    return [ok, int(bP.sum() + bG.sum())]


def components(a):
    lab, n = ndi.label(a, S26)
    size = np.bincount(lab.ravel(), minlength=n + 1)
    return lab, [i for i in range(1, n + 1) if size[i] >= MIN_VOX]


def detect(p, g, zone=None, which=None):
    out = {"gold": 0, "found": 0, "pred": 0, "true": 0}
    for arr, other, nk, hk in ((g, p, "gold", "found"), (p, g, "pred", "true")):
        lab, ids = components(arr)
        if not ids:
            continue
        hit = set(np.unique(lab[other & (lab > 0)]).tolist())
        if zone is not None:
            size = np.bincount(lab.ravel())
            inz = np.bincount(lab.ravel(), weights=zone.ravel().astype(float), minlength=len(size))
        for i in ids:
            if zone is not None and ((inz[i] * 2 >= size[i]) != (which == "c")):
                continue
            out[nk] += 1
            out[hk] += int(i in hit)
    return out


def cambium(g, near, zooms):
    z = np.zeros(g.shape, bool)
    sl = _box(near, np.array([int(math.ceil(CAMBIUM_MM / q)) + 1 for q in zooms]))
    if sl is None:
        return z
    G = g[sl]
    edge = (G == 4) | ~ndi.binary_fill_holes(G != 0)
    if edge.any():
        z[sl] = ndi.distance_transform_edt(~edge, sampling=zooms) <= CAMBIUM_MM
    return z


def score_case(pred, ref, zooms, ignore=None):
    ign = ref == 7
    if ignore is not None:
        ign |= ignore
    if ign.any():
        pred, ref = pred.copy(), ref.copy()
        pred[ign] = 0
        ref[ign] = 0
    s = {}
    for c in CLASSES:
        p, g = pred == c, ref == c
        s[c] = {"dice": [int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())], "nsd": nsd(p, g, zooms, NSD_MM)}
    s[4]["nsd_tol"] = nsd(pred == 4, ref == 4, zooms, BARK_TOL_MM)
    p6, g6 = pred == 6, ref == 6
    zone = cambium(ref, p6 | g6, zooms)
    s["detect"] = detect(p6, g6)
    for k, z in (("c", zone), ("w", ~zone)):
        s["6" + k] = [int((p6 & g6 & z).sum()), int((p6 & ~g6 & z).sum()), int((~p6 & g6 & z).sum())]
        s["detect_" + k] = detect(p6, g6, zone, k)
    return s


def dice(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else math.nan


def rates(d):
    r = d["found"] / d["gold"] if d["gold"] else math.nan
    p = d["true"] / d["pred"] if d["pred"] else math.nan
    return {**d, "recall": r, "precision": p, "f1": 2 * r * p / (r + p) if r + p > 0 else math.nan}


def mean(v):
    v = [x for x in v if isinstance(x, float) and math.isfinite(x)]
    return sum(v) / len(v) if v else math.nan


def bootstrap(v, n=2000, seed=0):
    v = [x for x in v if math.isfinite(x)]
    if len(v) < 2:
        return [math.nan, math.nan]
    rng = random.Random(seed)
    m = sorted(sum(rng.choice(v) for _ in v) / len(v) for _ in range(n))
    return [m[int(0.025 * n)], m[int(0.975 * n) - 1]]


def bootstrap_stat(names, stat, n=2000, seed=0):
    """Percentile interval of stat(resampled names): the statistic is recomputed on every resample, so the interval
    belongs to the reported estimate (a resample without a class leaves that class out of its mean)."""
    if len(names) < 2:
        return [math.nan, math.nan]
    rng = random.Random(seed)
    m = sorted(v for v in (stat([rng.choice(names) for _ in names]) for _ in range(n)) if math.isfinite(v))
    if not m:
        return [math.nan, math.nan]
    return [m[int(0.025 * (len(m) - 1))], m[int(0.975 * (len(m) - 1))]]


def class_mean(per_log, names):
    """Mean over classes 1-6 of each class's mean over the logs (of names) whose reference has it."""
    return mean([mean([per_log[lg][c]["dice"] for lg in names if per_log[lg][c]["present"]]) for c in CLASSES.values()])


def summarize(cases):
    logs = {}
    for case, s in cases.items():
        lg = logs.setdefault(log_of(case), None)
        if lg is None:
            lg = logs[log_of(case)] = copy.deepcopy(s)
            continue
        for c in CLASSES:
            for k in ("dice", "nsd"):
                lg[c][k] = [a + b for a, b in zip(lg[c][k], s[c][k])]
        lg[4]["nsd_tol"] = [a + b for a, b in zip(lg[4]["nsd_tol"], s[4]["nsd_tol"])]
        for k in ("detect", "detect_c", "detect_w"):
            lg[k] = {q: lg[k][q] + s[k][q] for q in lg[k]}
        for k in ("6c", "6w"):
            lg[k] = [a + b for a, b in zip(lg[k], s[k])]
    per_log = {}
    for name, lg in logs.items():
        row = {}
        for c, cname in CLASSES.items():
            t = lg[c]
            row[cname] = {"dice": dice(*t["dice"]), "nsd1": t["nsd"][0] / t["nsd"][1] if t["nsd"][1] else math.nan,
                          "present": t["dice"][0] + t["dice"][2] > 0}
        row["Bark"]["nsd_tol"] = lg[4]["nsd_tol"][0] / lg[4]["nsd_tol"][1] if lg[4]["nsd_tol"][1] else math.nan
        row["insect_detection"] = rates(lg["detect"])
        row["Insect (cambium)"] = {"dice": dice(*lg["6c"]), "present": lg["6c"][0] + lg["6c"][2] > 0, "detection": rates(lg["detect_c"])}
        row["Insect (wood)"] = {"dice": dice(*lg["6w"]), "present": lg["6w"][0] + lg["6w"][2] > 0, "detection": rates(lg["detect_w"])}
        per_log[name] = row
    names = sorted(per_log)
    out = {"logs": names, "per_log": per_log, "classes": {}}
    for cname in list(CLASSES.values()) + ["Insect (cambium)", "Insect (wood)"]:
        pres = [per_log[lg][cname]["dice"] for lg in names if per_log[lg][cname]["present"]]
        out["classes"][cname] = {"dice": mean(pres), "logs": len(pres), "ci95": bootstrap(pres)}
        if cname in CLASSES.values():
            out["classes"][cname]["nsd1"] = mean([per_log[lg][cname]["nsd1"] for lg in names if per_log[lg][cname]["present"]])
    out["classes"]["Bark"]["nsd_4.5mm"] = mean([per_log[lg]["Bark"]["nsd_tol"] for lg in names])
    out["mean_dice"] = class_mean(per_log, names)
    out["mean_dice_ci95"] = bootstrap_stat(names, lambda ns: class_mean(per_log, ns))
    pooled = {k: sum(per_log[lg]["insect_detection"][k] for lg in names) for k in ("gold", "found", "pred", "true")}
    out["insect_detection"] = rates(pooled)
    return out


def split_cases(split: dict, name: str, fold):
    """The cases (or logs) of one set of splits.json: "test"/"train", or a fold of a fold list."""
    if name not in split:
        raise SystemExit(f"splits.json has no set {name!r}: {', '.join(k for k in split if not k.startswith('_'))}")
    v = split[name]
    if v and isinstance(v[0], dict):
        if fold is None:
            raise SystemExit(f"{name} is a list of folds: give --fold 0..{len(v) - 1}")
        return set(v[fold]["test"])
    return set(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True, help="the package's test/ or train/, or a flat folder")
    ap.add_argument("--ref-name", default="labels", help="the label file in each case folder: labels, labels_hand (test) "
                    "or labels_benchmark (logs)")
    ap.add_argument("--split", type=Path, help="splits.json; with --set (and --fold), score exactly those cases")
    ap.add_argument("--set", default="test")
    ap.add_argument("--fold", type=int, help="the fold of a fold list (lolo_test, cv_stems, cv_logs)")
    ap.add_argument("--allow-missing", action="store_true", help="score the cases present when predictions are missing")
    ap.add_argument("--ignore-dir", type=Path, help="the package's train/ (convention masks) or a flat folder")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.split:
        want = split_cases(json.loads(a.split.read_text()), a.set, a.fold)
        refs = sorted({p.name[:-7] if p.is_file() else p.name for p in a.ref.iterdir()
                       if p.name.endswith(".nii.gz") or (p / f"{a.ref_name}.nii.gz").exists()})
        cases = [c for c in refs if c in want or log_of(c) in want]
        missing = [c for c in cases if volume(a.pred, c, "labels") is None]
        if missing:
            msg = f"{len(missing)} of {len(cases)} cases have no prediction in {a.pred}: {', '.join(missing)}"
            if not a.allow_missing:
                raise SystemExit(msg + " (--allow-missing scores the others)")
            print("WARNING: " + msg, flush=True)
            cases = [c for c in cases if c not in missing]
    else:
        cases = sorted(p.name[:-7] for p in a.pred.glob("*.nii.gz") if volume(a.ref, p.name[:-7], a.ref_name))
    if not cases:
        raise SystemExit(f"no case has both a prediction in {a.pred} and a reference in {a.ref}")
    scored = {}
    for c in cases:
        r = nib.load(str(volume(a.ref, c, a.ref_name)))
        ref = np.asarray(r.dataobj, np.uint8)
        pred = np.asarray(nib.load(str(volume(a.pred, c, "labels"))).dataobj, np.uint8)
        if pred.shape != ref.shape:
            raise SystemExit(f"{c}: prediction {pred.shape} and reference {ref.shape} differ")
        ign = None
        m = volume(a.ignore_dir, c, "convention_mask") if a.ignore_dir else None
        if m is not None:
            ign = np.asarray(nib.load(str(m)).dataobj) != 0
        scored[c] = score_case(pred, ref, tuple(float(z) for z in r.header.get_zooms()[:3]), ign)
        print(f"scored {c}", flush=True)
    res = summarize(scored)
    f = lambda x: "  -  " if not math.isfinite(x) else f"{x:.3f}"  # noqa: E731
    for c, v in res["classes"].items():
        print(f"{c:18s} Dice {f(v['dice'])} over {v['logs']} logs [{f(v['ci95'][0])}, {f(v['ci95'][1])}]")
    print(f"mean Dice {f(res['mean_dice'])} [{f(res['mean_dice_ci95'][0])}, {f(res['mean_dice_ci95'][1])}], "
          f"insect detection F1 {f(res['insect_detection']['f1'])}")
    if a.out:
        a.out.write_text(json.dumps({"cases": {k: {str(q): w for q, w in v.items()} for k, v in scored.items()},
                                     "summary": res}, indent=1, default=lambda x: None))


if __name__ == "__main__":
    main()
