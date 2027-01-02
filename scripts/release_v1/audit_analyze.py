"""Dataset v1.0, item 1: what the blind point audit says about the labels (docs/NEXT_PHASE.md, 0.2).

    python audit_analyze.py KEY.json ANSWERS OUT_PREFIX

ANSWERS: the page's `answers` collection, exported with ArtifactData `list` (a folder of <doc>.json files, or one JSON
file holding a list or a {id: doc} map). Each doc: {point, round, answer (0-6 or "unsure"), note, ms, at}.

Writes OUT_PREFIX.json and OUT_PREFIX.md:
- per labelled class on the 31 logs: how often the author named the label's class ("precision" of the label, the
  remote-sensing "user's accuracy"), with a Wilson 95 % interval; unsure answers reported apart, and counted both ways;
- the stratified estimates over all labelled voxels (strata = the labelled class, weights = its voxel count,
  Olofsson et al. 2014): overall accuracy and per-class recall ("producer's accuracy"), with a bootstrap interval
  that resamples points within each stratum;
- the gold controls: agreement with gold v9 and with the CVAT hand labels (and Cohen's kappa);
- the repeat round: the author's agreement with their own round-1 answers (intra-rater).
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

NAMES = {0: "Air", 1: "Healthy wood", 2: "Knot", 3: "Rot", 4: "Bark", 5: "Crack", 6: "Insect galleries", "unsure": "Unsure"}
CLS = [1, 2, 3, 4, 5, 6]
B = 2000


def load_answers(path: Path) -> dict:
    path = Path(path)
    docs = []
    if path.is_dir():
        for f in sorted(path.rglob("*.json")):
            d = json.loads(f.read_text())
            docs += d if isinstance(d, list) else [d.get("data", d)]
    else:
        d = json.loads(path.read_text())
        docs = d if isinstance(d, list) else list(d.values()) if isinstance(d, dict) and "point" not in d else [d]
    out = {}
    for d in docs:
        d = d.get("data", d) if isinstance(d, dict) else d
        if not isinstance(d, dict) or "point" not in d:
            continue
        out[(d["point"], int(d.get("round", 1)))] = d
    return out


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if not n:
        return [math.nan, math.nan]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 4), round(c + h, 4)]


def kappa(pairs: list) -> float:
    """Cohen's kappa of a list of (a, b) answers."""
    n = len(pairs)
    if not n:
        return math.nan
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else math.nan


def stratified(rows: list, weights: dict, sure_only: bool) -> dict:
    """Olofsson-style estimates from (stratum class, answer) rows: overall accuracy and per-class recall."""
    by = {h: [a for s, a in rows if s == h and (a != "unsure" or not sure_only)] for h in weights}

    def est(sample):
        p = {}                                   # estimated area proportion p[(label h, answer j)]
        for h, ans in sample.items():
            if not ans:
                continue
            for a in ans:
                p[(h, a)] = p.get((h, a), 0.0) + weights[h] / len(ans)
        oa = sum(v for (h, a), v in p.items() if h == a)
        rec = {}
        for j in CLS:
            col = sum(v for (h, a), v in p.items() if a == j)
            rec[j] = p.get((j, j), 0.0) / col if col else math.nan
        return oa, rec

    oa, rec = est(by)
    rng = random.Random(0)
    boots_oa, boots_rec = [], {j: [] for j in CLS}
    for _ in range(B):
        s = {h: [rng.choice(a) for _ in a] if a else [] for h, a in by.items()}
        o, r = est(s)
        boots_oa.append(o)
        for j in CLS:
            if not math.isnan(r[j]):
                boots_rec[j].append(r[j])
    ci = lambda v: [round(sorted(v)[int(0.025 * len(v))], 4), round(sorted(v)[int(0.975 * len(v)) - 1], 4)] if v else [math.nan] * 2  # noqa: E731
    return {"overall_accuracy": round(oa, 4), "overall_ci95": ci(boots_oa),
            "recall": {NAMES[j]: {"value": round(rec[j], 4) if not math.isnan(rec[j]) else None, "ci95": ci(boots_rec[j])}
                       for j in CLS}}


def analyze(key: dict, answers: dict) -> dict:
    pts = key["points"]
    weights_raw = {int(s.split(":")[1]): v["N_vox"] for s, v in key["strata"].items() if s.startswith("log:")}
    tot = sum(weights_raw.values())
    weights = {h: n / tot for h, n in weights_raw.items() if n}
    r1 = {pid: answers[(pid, 1)] for pid in pts if (pid, 1) in answers}
    out = {"answered_round1": len(r1), "points": len(pts),
           "median_seconds": round(sorted(a["ms"] for a in r1.values())[len(r1) // 2] / 1000, 1) if r1 else None}
    # logs: precision per labelled class
    rows = [(pts[pid]["label"], a["answer"]) for pid, a in r1.items() if pts[pid]["kind"] == "log"]
    prec, conf = {}, {}
    for h in CLS:
        ans = [a for s, a in rows if s == h]
        sure = [a for a in ans if a != "unsure"]
        k = sum(a == h for a in sure)
        prec[NAMES[h]] = {"n": len(ans), "unsure": len(ans) - len(sure), "agree": k,
                          "precision_sure": round(k / len(sure), 4) if sure else None, "ci95_sure": wilson(k, len(sure)),
                          "precision_all": round(k / len(ans), 4) if ans else None, "ci95_all": wilson(k, len(ans))}
        conf[NAMES[h]] = {NAMES[a]: n for a, n in Counter(ans).most_common()}
    out["logs"] = {"precision": prec, "confusion": conf, "weights": {NAMES[h]: round(w, 6) for h, w in weights.items()},
                   "stratified_sure": stratified(rows, weights, True) if rows else None,
                   "stratified_unsure_as_wrong": stratified(rows, weights, False) if rows else None}
    # gold controls
    g = [(pts[pid], a["answer"]) for pid, a in r1.items() if pts[pid]["kind"] == "gold"]
    gs = [(p, a) for p, a in g if a != "unsure"]
    out["gold"] = {"n": len(g), "unsure": len(g) - len(gs),
                   "agree_v9": sum(a == p["label"] for p, a in gs), "agree_hand": sum(a == p["hand"] for p, a in gs if p["hand"] is not None),
                   "kappa_v9": kappa([(p["label"], a) for p, a in gs]),
                   "kappa_hand": kappa([(p["hand"], a) for p, a in gs if p["hand"] is not None]),
                   "kappa_v9_vs_hand": kappa([(p["label"], p["hand"]) for p, _ in g if p["hand"] is not None]),
                   "per_class_v9": {NAMES[h]: {"n": sum(p["label"] == h for p, _ in gs),
                                               "agree": sum(p["label"] == h and a == h for p, a in gs)} for h in CLS}}
    out["gold"]["agree_v9_rate"] = round(out["gold"]["agree_v9"] / len(gs), 4) if gs else None
    out["gold"]["agree_hand_rate"] = round(out["gold"]["agree_hand"] / max(1, sum(p["hand"] is not None for p, _ in gs)), 4) if gs else None
    # repeat round
    rep = [(answers[(pid, 1)]["answer"], answers[(pid, 2)]["answer"]) for pid in pts
           if (pid, 1) in answers and (pid, 2) in answers]
    out["repeat"] = {"n": len(rep), "same": sum(a == b for a, b in rep),
                     "same_rate": round(sum(a == b for a, b in rep) / len(rep), 4) if rep else None,
                     "kappa": kappa(rep), "ci95": wilson(sum(a == b for a, b in rep), len(rep))}
    return out


def markdown(r: dict) -> str:
    f = lambda x: "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"  # noqa: E731
    L = [f"# Point audit\n\n{r['answered_round1']} of {r['points']} points answered (median {r['median_seconds']} s per point).\n",
         "## The 31 logs: how often the label's class is what the author sees\n",
         "| labelled class | points | unsure | precision (sure answers) | 95 % CI | precision (unsure = wrong) |", "|---|---:|---:|---:|---|---:|"]
    for c, v in r["logs"]["precision"].items():
        L.append(f"| {c} | {v['n']} | {v['unsure']} | {f(v['precision_sure'])} | {f(v['ci95_sure'][0])}-{f(v['ci95_sure'][1])} | {f(v['precision_all'])} |")
    s = r["logs"]["stratified_sure"]
    if s:
        L += ["", f"Overall accuracy over all labelled voxels (stratified, sure answers): **{f(s['overall_accuracy'])}** "
                  f"[{f(s['overall_ci95'][0])}-{f(s['overall_ci95'][1])}]", "",
              "| class | recall (stratified) | 95 % CI |", "|---|---:|---|"]
        for c, v in s["recall"].items():
            L.append(f"| {c} | {f(v['value'])} | {f(v['ci95'][0])}-{f(v['ci95'][1])} |")
    g = r["gold"]
    L += ["", "## Control points on the test parts", "",
          f"{g['n']} points ({g['unsure']} unsure). Agreement with the test labels of that date: {f(g['agree_v9_rate'])} (kappa {f(g['kappa_v9'])}); "
          f"with the CVAT hand labels: {f(g['agree_hand_rate'])} (kappa {f(g['kappa_hand'])}); test labels vs hand labels at the same points: kappa {f(g['kappa_v9_vs_hand'])}."]
    rp = r["repeat"]
    L += ["", "## Repeat round", "", f"{rp['n']} points answered twice; same answer {f(rp['same_rate'])} "
                                      f"[{f(rp['ci95'][0])}-{f(rp['ci95'][1])}], kappa {f(rp['kappa'])}." if rp["n"] else "Not done yet."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    key = json.loads(Path(sys.argv[1]).read_text())
    res = analyze(key, load_answers(Path(sys.argv[2])))
    Path(sys.argv[3] + ".json").write_text(json.dumps(res, indent=1, default=str))
    Path(sys.argv[3] + ".md").write_text(markdown(res))
    print(markdown(res))
