"""The paper's benchmark tables and numbers, generated from the bench-eval result files (docs/paper/v1/generated/).

    PYTHONPATH=src python scripts/paper/make_tables.py RESULTS_BENCH_DIR [--out docs/paper/v1/generated]

RESULTS_BENCH_DIR is a copy of the cluster's results/bench/ (v10/, hand_v1/, phase1/ and, once the final runs are
scored, phase1/Dataset016_WoodFinal_2026-12-02/). Every summary is recomputed from the per-case counts with the
current scoring code (`benchmark.summarize`), so the intervals are those of the statistic printed next to them (the
interval changed on 2026-12-11). A result that does not exist yet prints as \\pending, so the paper always compiles
and shows what is missing. RESULTS_BENCH_DIR/knot_match/{b01,fin}/ hold the per-part files of
scripts/value/knot_match.py (the cluster's ~/val/saw/knot_match_b01 and knot_match_v1).

Writes:
  numbers.tex      \\newcommand macros for every number the text quotes (\\FinOffTestMean ...)
  tab_bench.tex    rows of the official-split table (arms on the 2026-11-18 labels, the final model on 2026-12-02)
  tab_paired.tex   rows of the paired comparisons
  tab_scaling.tex  rows of the scaling / label-quality table
  tab_perlog.tex   the final model log by log, against both references
  tab_confusion.tex  its row-normalized voxel confusion against the test labels (scripts/paper/confusion.py -> confusion/fin.json)
  tab_cv.tex       rows of the cross-validation table (stem-grouped folds on 2026-12-02; the earlier random folds)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from wood_seg.evaluation import benchmark as bm

CLS = list(bm.CLASSES.values())          # Healthy wood, Knot, Rot, Bark, Crack, Insect damage
FINAL = "phase1/Dataset016_WoodFinal_2026-12-02"
PEND = r"\pending"

# official-split models: key -> (label, gold file, hand file)
ARMS = [
    ("teacher", "Teacher (test logs only)", "v10/d2_e02_baseline.json", "hand_v1/d2_e02_baseline.json"),
    ("student", "Student (2026-09 pseudo-labels)", "v10/d11_e02_baseline.json", "hand_v1/d11_e02_baseline.json"),
    ("b01", "b01 ResEnc-L, thesis recipe", "v10/d12_b01_resenc_wood_official.json", "hand_v1/d12_b01_resenc_wood_official.json"),
    ("b02", "b02 ResEnc-L, default recipe", "v10/d12_b02_resenc_vanilla_official.json", "hand_v1/d12_b02_resenc_vanilla_official.json"),
    ("b05", "b05 nnFoundationCNN fine-tune", "v10/d12_b05_pretrained_official.json", "hand_v1/d12_b05_pretrained_official.json"),
    ("b05c", "b05c same network, from scratch", "v10/d12_b05c_scratch_official.json", "hand_v1/d12_b05c_scratch_official.json"),
    ("fin", r"\textbf{Baseline: b05 recipe, labels 2026-12-02}", f"{FINAL}/official_gold.json", f"{FINAL}/official_hand.json"),
    ("finns", r"Baseline, without DUB\_10 and DUB\_19", f"{FINAL}/official_nostem_gold.json", f"{FINAL}/official_nostem_hand.json"),
]
# (base, other, question): other - base
PAIRS = [
    ("b05c", "b05", r"Pretraining (b05 $-$ b05c)"),
    ("b02", "b05c", r"$192^3$ patch, z-score vs $224{\times}128{\times}224$, CT norm.\ (b05c $-$ b02)"),
    ("b02", "b01", r"Thesis recipe (b01 $-$ b02)"),
    ("teacher", "b02", r"31 training logs vs 4 test logs (b02 $-$ teacher)"),
    ("student", "b05", r"New labels + pretraining vs student (b05 $-$ student)"),
    ("abl", "b05", r"Review rounds 1--6: labels 2026-11-18 vs 2026-10-13 (b05 $-$ ablation)"),
    ("b05", "fin", r"Review rounds 7--10: labels 2026-12-02 vs 2026-11-18 (baseline $-$ b05)"),
    ("fin", "finns", r"Baseline without DUB\_10 and 19 (same stem as dub\_1) vs baseline"),
]
SCALE_OLD = [("4 (seed 0)", "scale_4s0"), ("4 (seed 1)", "scale_4s1"), ("8 (seed 0)", "scale_8s0"),
             ("8 (seed 1)", "scale_8s1"), ("16 (seed 0)", "scale_16s0")]


def load(root: Path, rel: str):
    p = root / rel
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    d["summary"] = bm.summarize(d["cases"])
    d["gold_dir"] = Path(str(d.get("gold_dir", ""))).name      # compare by folder name, not by path spelling
    return d


def f3(x) -> str:
    return f"{x:.3f}" if isinstance(x, (int, float)) and math.isfinite(x) else "--"


def sgn(x) -> str:
    if not math.isfinite(x):
        return "--"
    return f"{round(x, 3) + 0.0:+.3f}".replace("+", "$+$").replace("-", "$-$")     # + 0.0: no "-0.000"


def cls(r, c, key="dice") -> float:
    return r["summary"]["mean_present"][c][key] if r else math.nan


def mean(r) -> float:
    return r["summary"]["mean_dice_1_6_present"] if r else math.nan


def ci(r) -> str:
    a, b = r["summary"]["ci95_mean_dice_1_6"]
    return f"{f3(a)}--{f3(b)}"


def f1(r) -> float:
    return r["summary"]["insect_detection_pooled"]["f1"]


def row(label, r, n_extra=0) -> str:
    if r is None:
        return " & ".join([label] + [PEND] * (8 + n_extra)) + r" \\"
    return " & ".join([label] + [f3(cls(r, c)) for c in CLS] + [f3(mean(r)), ci(r)]) + r" \\"


def claim(p) -> bool:
    m = p["mean_1_6"]
    same = m["better"] if m["mean"] > 0 else m["worse"]
    return abs(m["mean"]) >= 0.01 and same >= min(4, len(p["logs"]))


def paired_cell(a, b) -> str:
    if a is None or b is None:
        return f"{PEND} & {PEND}"
    p = bm.paired(a, b)
    m = p["mean_1_6"]
    star = r"$^\ast$" if claim(p) else ""
    return f"{sgn(m['mean'])} [{sgn(m['ci95'][0])}, {sgn(m['ci95'][1])}]{star} & {m['better']}/{m['worse']}"


class Numbers:
    def __init__(self):
        self.lines = []

    def __call__(self, name, value, fmt=f3):
        self.lines.append(rf"\newcommand{{\{name}}}{{{fmt(value) if value is not None else PEND}}}")

    def text(self):
        return "% generated by scripts/paper/make_tables.py: do not edit\n" + "\n".join(self.lines) + "\n"


LOGTAG = {"dub_1": "One", "dub_3": "Three", "dub_5": "Five", "dub_11": "Eleven", "dub_37": "ThirtySeven"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/paper/v1/generated"))
    a = ap.parse_args()
    if (a.out / "numbers.tex").exists() and not any(a.results.glob("*/*.json")) and not any(a.results.glob("*/*/*.json")):
        raise SystemExit(f"no result files under {a.results}: the existing tables are kept")
    R = a.results
    a.out.mkdir(parents=True, exist_ok=True)
    gold = {k: load(R, g) for k, _, g, _ in ARMS}
    hand = {k: load(R, h) for k, _, _, h in ARMS}
    gold["abl"], hand["abl"] = load(R, "phase1/labels1013_v10.json"), load(R, "phase1/labels1013_hand.json")
    N = Numbers()

    # --- official split table
    out = [r"\multicolumn{9}{@{}l}{\emph{Against the test labels}} \\"]
    out += [row(lab, gold[k]) for k, lab, _, _ in ARMS]
    out += [r"\midrule", r"\multicolumn{9}{@{}l}{\emph{Against the hand labels}} \\"]
    out += [row(lab, hand[k]) for k, lab, _, _ in ARMS]
    (a.out / "tab_bench.tex").write_text("\n".join(out) + "\n")

    # --- paired comparisons
    out = []
    for base, other, q in PAIRS:
        out.append(f"{q} & {paired_cell(gold[base], gold[other])} & {paired_cell(hand[base], hand[other])}" + r" \\")
    (a.out / "tab_paired.tex").write_text("\n".join(out) + "\n")
    for base, other, name in [("b05", "fin", "Rounds"), ("fin", "finns", "Stem"), ("abl", "b05", "Review"),
                              ("teacher", "b02", "Logs")]:
        for ref, res in (("Test", gold), ("Hand", hand)):
            if res[base] and res[other]:
                p = bm.paired(res[base], res[other])
                N(f"Pair{name}{ref}", p["mean_1_6"]["mean"], sgn)
                N(f"Pair{name}{ref}Logs", f"{p['mean_1_6']['better']}/{p['mean_1_6']['worse']}", str)
                for c, short in zip(CLS, ["Wood", "Knot", "Rot", "Bark", "Crack", "Insect"]):
                    N(f"Pair{name}{ref}{short}", p["classes"][c]["mean"], sgn)
            else:
                N(f"Pair{name}{ref}", None)
                N(f"Pair{name}{ref}Logs", None)
                for short in ("Wood", "Knot", "Rot", "Bark", "Crack", "Insect"):
                    N(f"Pair{name}{ref}{short}", None)
    if gold["fin"] and gold["finns"]:
        pl = bm.paired(gold["fin"], gold["finns"])["mean_1_6"]
        N("StemDubOneTest", pl["diff"].get("dub_1", math.nan), sgn)
    else:
        N("StemDubOneTest", None)

    # --- numbers for the text: arms and final
    for k in ("b01", "b02", "b05", "b05c", "fin", "finns", "teacher", "student"):
        tag = {"fin": "Fin", "finns": "FinNs", "teacher": "Teacher", "student": "Student", "b01": "BOne",
               "b02": "BTwo", "b05": "BFive", "b05c": "BFiveC"}[k]
        for ref, res in (("Test", gold), ("Hand", hand)):
            r = res[k]
            N(f"{tag}{ref}Mean", mean(r) if r else None)
            N(f"{tag}{ref}CI", ci(r) if r else None, str)
            for c, short in zip(CLS, ["Wood", "Knot", "Rot", "Bark", "Crack", "Insect"]):
                N(f"{tag}{ref}{short}", cls(r, c) if r else None)
            N(f"{tag}{ref}InsectFone", f1(r) if r else None)
            N(f"{tag}{ref}CrackNSD", cls(r, "Crack", "nsd1") if r else None)
            N(f"{tag}{ref}CrackCl", cls(r, "Crack", "cldice") if r else None)
            N(f"{tag}{ref}BarkNSD", r["summary"]["bark_nsd_tol"] if r else None)

    # --- scaling and label-quality ablation (old runs: Dataset015, labels 2026-11-18; new: Dataset017, 2026-12-02)
    def srow(label, g, h):
        if g is None:
            return " & ".join([label] + [PEND] * 10) + r" \\"
        return " & ".join([label, f3(mean(g)), ci(g)] + [f3(cls(g, c)) for c in ("Knot", "Rot", "Crack", "Insect damage")]
                          + ([f3(mean(h))] + [f3(cls(h, c)) for c in ("Knot", "Rot", "Insect damage")] if h else [PEND] * 4)) + r" \\"
    out = [r"\multicolumn{11}{@{}l}{\emph{Benchmark labels (release 2026-12-02), subsets drawn one stem at a time}} \\"]
    for lab, n in SCALE_OLD:
        out.append(srow(lab, load(R, f"{FINAL}/{n}_gold.json"), load(R, f"{FINAL}/{n}_hand.json")))
    out.append(srow("31 (baseline)", gold["fin"], hand["fin"]))
    out += [r"\midrule", r"\multicolumn{11}{@{}l}{\emph{Labels of 2026-11-18, random subsets}} \\"]
    for lab, n in SCALE_OLD:
        out.append(srow(lab, load(R, f"phase1/{n}_v10.json"), load(R, f"phase1/{n}_hand.json")))
    out.append(srow("31 (b05)", gold["b05"], hand["b05"]))
    out.append(srow("31, labels of 2026-10-13", gold["abl"], hand["abl"]))
    (a.out / "tab_scaling.tex").write_text("\n".join(out) + "\n")
    for lab, n in SCALE_OLD:
        g = load(R, f"{FINAL}/{n}_gold.json")
        N("Scale" + n.split("_")[1].replace("4", "Four").replace("8", "Eight").replace("16", "Sixteen")
          .replace("s0", "A").replace("s1", "B"), mean(g) if g else None)

    # --- cross-validation over the 31 logs
    def cvrow(label, r):
        if r is None:
            return " & ".join([label] + [PEND] * 9) + r" \\"
        return " & ".join([label] + [f3(cls(r, c)) for c in CLS] + [f3(mean(r)), ci(r), f3(f1(r))]) + r" \\"
    cvs = load(R, f"{FINAL}/cv_stems_labels.json")
    cvl = load(R, "phase1/cv_logs.json")
    (a.out / "tab_cv.tex").write_text("\n".join([
        cvrow(r"Folds grouped by stem, labels 2026-12-02", cvs),
        cvrow(r"Random folds (16 of 31 logs have a section of their stem in training), labels 2026-11-18", cvl)]) + "\n")
    N("CvStemsMean", mean(cvs) if cvs else None)
    N("CvStemsCI", ci(cvs) if cvs else None, str)
    N("CvLogsMean", mean(cvl) if cvl else None)
    if cvs:
        # the logs that have a stem-mate (configs/stems.json) against those that have none
        stems = json.loads((Path(__file__).resolve().parents[2] / "configs/stems.json").read_text())["stems"]
        mates = {c for cs in stems.values() for c in cs}
        pl = cvs["summary"]["per_log"]
        lm = {lg: bm._mean([pl[lg][c]["dice"] for c in CLS if pl[lg][c]["present"]]) for lg in pl}
        N("CvStemsInStem", bm._mean([v for k, v in lm.items() if k in mates]))
        N("CvStemsSingle", bm._mean([v for k, v in lm.items() if k not in mates]))
    else:
        N("CvStemsInStem", None)
        N("CvStemsSingle", None)

    # --- architectures and ensembles (scripts/release_v2 of branch dub36-fix): on 2026-12-02 against the final model, on the
    # labels of 2026-12-18 (Dataset018) against the first run of the same recipe; the second run is the repeat
    def arow(lab, labels, r, rb, base, bb):
        if r is None or base is None:
            return " & ".join([lab, labels] + [PEND] * 7) + r" \\"
        return " & ".join([lab, labels, f3(mean(r)), ci(r), paired_cell(base, r), f3(mean(rb)), paired_cell(bb, rb)]) + r" \\"
    V2 = "phase1/Dataset018_WoodR12_2026-12-18"
    arch = {k: (load(R, f"{p}/official_gold.json"), load(R, f"{p}/official_hand.json")) for k, p in [
        ("pm16", f"{FINAL}_primusM"), ("e16", f"{FINAL}_ensF1T1"), ("c18", V2), ("c18b", f"{V2}_F1rep"),
        ("pm18", f"{V2}_primusM"), ("pv18", f"{V2}_primusV3S"), ("ecc18", f"{V2}_ensF1F1rep"),
        ("ecp18", f"{V2}_ensF1T1"), ("e3", f"{V2}_ensF1T1T2"),
        ("pv18b", f"{V2}_primusV3S_rep"), ("epv18", f"{V2}_ensT2T2rep")]}
    ARCH = [("pm16", "Primus-M, OpenMind MAE pretrained", "2026-12-02", "fin"),
            ("e16", "Ensemble: baseline + Primus-M", "2026-12-02", "fin"),
            ("c18b", "ResEnc-L recipe, second run", "2026-12-18", "c18"),
            ("pm18", "Primus-M, OpenMind MAE pretrained", "2026-12-18", "c18"),
            ("pv18", "Primus-V3-S, from scratch", "2026-12-18", "c18"),
            ("pv18b", "Primus-V3-S, from scratch, second run", "2026-12-18", "c18"),
            ("ecc18", "Ensemble: both ResEnc-L runs", "2026-12-18", "c18"),
            ("ecp18", "Ensemble: ResEnc-L + Primus-M", "2026-12-18", "c18"),
            ("epv18", "Ensemble: both Primus-V3-S runs", "2026-12-18", "c18"),
            ("e3", "Ensemble: ResEnc-L, Primus-M, Primus-V3-S", "2026-12-18", "c18")]
    ref = {"fin": (gold["fin"], hand["fin"]), **arch}

    def refrow(lab, labels, g, h):          # the reference of its block: no paired cells
        if g is None or h is None:
            return " & ".join([lab, labels] + [PEND] * 7) + r" \\"
        return " & ".join([lab, labels, f3(mean(g)), ci(g), "--- & ---", f3(mean(h)), "--- & ---"]) + r" \\"
    out = [refrow(r"\textbf{Baseline}: ResEnc-L, nnFoundationCNN", "2026-12-02", gold["fin"], hand["fin"])]
    for k, lab, labels, b in ARCH[:2]:
        out.append(arow(lab, labels, *arch[k], *ref[b]))
    out += [r"\midrule", refrow("ResEnc-L recipe, first run (reference)", "2026-12-18", *arch["c18"])]
    for k, lab, labels, b in ARCH[2:]:
        out.append(arow(lab, labels, *arch[k], *ref[b]))
    (a.out / "tab_arch.tex").write_text("\n".join(out) + "\n")
    for k, tag in [("pm16", "PrimusMSixteen"), ("c18", "CnnA"), ("c18b", "CnnB"), ("pm18", "PrimusM"),
                   ("pv18", "PrimusV"), ("pv18b", "PrimusVB"), ("epv18", "EnsPrimusV"), ("ecc18", "EnsCnn"), ("ecp18", "EnsCnnPm"), ("e3", "EnsThree")]:
        g, h = arch[k]
        N(f"Arch{tag}Test", mean(g) if g else None)
        N(f"Arch{tag}Hand", mean(h) if h else None)
        b = ref[dict((x[0], x[3]) for x in ARCH).get(k, "fin")]
        for ref_name, r, rb in (("Test", g, b[0]), ("Hand", h, b[1])):
            if r and rb and k != "c18":
                p = bm.paired(rb, r)
                N(f"Arch{tag}Pair{ref_name}", p["mean_1_6"]["mean"], sgn)
                N(f"Arch{tag}Pair{ref_name}Logs", f"{p['mean_1_6']['better']}/{p['mean_1_6']['worse']}", str)
                for c, short in zip(CLS, ["Wood", "Knot", "Rot", "Bark", "Crack", "Insect"]):
                    N(f"Arch{tag}Pair{ref_name}{short}", p["classes"][c]["mean"], sgn)
            elif k != "c18":
                N(f"Arch{tag}Pair{ref_name}", None)
                N(f"Arch{tag}Pair{ref_name}Logs", None)
                for short in ("Wood", "Knot", "Rot", "Bark", "Crack", "Insect"):
                    N(f"Arch{tag}Pair{ref_name}{short}", None)

    # --- the final model log by log, and its voxel confusion
    out = []
    for ref, res in (("the test labels", gold["fin"]), ("the hand labels", hand["fin"])):
        out += ([r"\midrule"] if out else []) + [rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{Against {ref}}}}} \\"]
        pl = res["summary"]["per_log"] if res else {}
        if not pl:                          # not scored yet: the macros the text uses still have to exist
            side = "Test" if ref == "the test labels" else "Hand"
            for tag in LOGTAG.values():
                N(f"Log{tag}{side}", None)
            N(f"LogThirtySevenBark{side}", None)
        for lg in sorted(pl, key=lambda x: int(x.split("_")[1])):
            v = [pl[lg][c]["dice"] if pl[lg][c]["present"] else math.nan for c in CLS]
            m = bm._mean([x for x in v if math.isfinite(x)])
            out.append(" & ".join([lg.replace("_", r"\_")] + [f3(x) for x in v] + [f3(m)]) + r" \\")
            tag = LOGTAG[lg]
            N(f"Log{tag}{'Test' if ref == 'the test labels' else 'Hand'}", m)
            if lg == "dub_37":
                N(f"LogThirtySevenBark{'Test' if ref == 'the test labels' else 'Hand'}", v[3])
    (a.out / "tab_perlog.tex").write_text("\n".join(out) + "\n")
    conf = confusion(R / "confusion" / "fin.json")
    names = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect"]
    pct = lambda x: f"{100 * x:.1f}"
    out = []
    for i, n in enumerate(names):
        cells = [PEND] * 7 if conf is None else [rf"\textbf{{{pct(x)}}}" if i == j else pct(x) for j, x in enumerate(conf["gold"][i])]
        out.append(" & ".join([n] + cells) + r" \\")
    (a.out / "tab_confusion.tex").write_text("\n".join(out) + "\n")
    short = ["Bg", "Wood", "Knot", "Rot", "Bark", "Crack", "Insect"]
    for i, r in enumerate(short):
        for j, c in enumerate(short):
            if i:
                N(f"Conf{r}To{c}", conf and conf["gold"][i][j], pct)

    # --- knots one by one (scripts/value/knot_match.py on the test parts): knots of >= 10 mm found, diameter error
    for tag, sub in (("BOne", "b01"), ("Fin", "fin")):
        k = knot_match(R / "knot_match" / sub)
        N(f"KnotFound{tag}", k and k["found"], lambda x: f"{100 * x:.0f}")
        N(f"KnotRef{tag}", k and k["ref"], str)
        N(f"KnotMae{tag}", k and k["mae"], lambda x: f"{x:.1f}")
    (a.out / "numbers.tex").write_text(N.text())
    print("wrote", ", ".join(sorted(p.name for p in a.out.iterdir())))


def confusion(p: Path):
    """Row-normalized confusion pooled over the test parts (classes 0-6), per reference. None when absent."""
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    out = {}
    for ref, parts in d.items():
        m = [[sum(v[i][j] for v in parts.values()) for j in range(7)] for i in range(7)]
        out[ref] = [[x / max(sum(r), 1) for x in r] for r in m]
    return out


def knot_match(d: Path, key: str = "knot_ge10"):
    """Pooled over the 21 test parts: the share of reference knots overlapped by a predicted knot instance and the mean
    absolute error of the diameter across the knot's axis (d_max_mm), weighted by matched knots. None when absent."""
    km = [json.loads(p.read_text())[key] for p in sorted(d.glob("dub_*.json"))] if d.is_dir() else []
    if len(km) != 21:
        return None
    ref, mat = sum(v["ref"] for v in km), sum(v["matched"] for v in km)
    err = [(v["errors"]["d_max_mm"]["mae"], v["matched"]) for v in km if v["errors"]["d_max_mm"].get("mae") is not None]
    return {"ref": ref, "found": mat / max(ref, 1), "mae": sum(e * n for e, n in err) / max(mat, 1)}


if __name__ == "__main__":
    main()
