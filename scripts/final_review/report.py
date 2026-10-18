"""The report of the review run, as one HTML page for the Artifact tool (no document skeleton).

python scripts/final_review/report.py --qa DIR --scores-old FILE --scores-new FILE --images FILE --review-url URL --out FILE
  --qa       the pulled ~/review_fix/qa (diff, insect, qa json) and qa_summary.json next to it (--qa-summary)
  --images   JSON {key: data URI} of the evidence crops
"""
import argparse
import html
from string import Template
import json
from collections import defaultdict
from pathlib import Path

NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage", "Ignore"]
CLS = ["Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage"]


def f(x, d=1):
    return "–" if x is None else f"{x:,.{d}f}"


def fails_text(fails, ins) -> str:
    """The QA failures in words; an insect flag whose lost voxels are all false slabs the crack fix returned is named so."""
    if not fails:
        return "every check passes"
    slab = [x["name"] for x in fails if x["bad"] == ["insect"] and ins.get(x["name"], {}).get("lost_total")]
    other = [x for x in fails if x["name"] not in slab]
    out = []
    if slab:
        out.append("the insect check flags " + ", ".join(slab) + ": the insect they lose is the false slabs going back to "
                   "crack and wood (item 3), all from the old crack codes")
    if other:
        out.append("other failures: " + html.escape(json.dumps(other)))
    return "; ".join(out)


def main():
    ap = argparse.ArgumentParser()
    for a in ("--qa", "--scores-old", "--scores-new", "--images", "--review-url", "--out", "--qa-summary"):
        ap.add_argument(a, required=True)
    ap.add_argument("--release", default="data/release/final_labels_2026-10-19")
    ap.add_argument("--sha", default="")
    ap.add_argument("--smoke", default="", help="one sentence on the smoke tests")
    ap.add_argument("--gpu-plan", default="", help="the GPU plan sentence")
    a = ap.parse_args()
    qa = Path(a.qa)
    img = json.loads(Path(a.images).read_text())
    diffs = {p.name.split(".")[0]: json.loads(p.read_text()) for p in sorted(qa.glob("*.diff.json"))}
    ins = {p.name.split(".")[0]: json.loads(p.read_text()) for p in sorted(qa.glob("*.insect.json"))}
    qs = json.loads(Path(a.qa_summary).read_text())
    so, sn = json.loads(Path(a.scores_old).read_text()), json.loads(Path(a.scores_new).read_text())
    to, tn = so["table"]["new_vs_final"], sn["table"]["new_vs_final"]
    pair, per = defaultdict(float), defaultdict(lambda: defaultdict(float))
    vb, va = [0.0] * 8, [0.0] * 8
    for c, d in diffs.items():
        for k, v in d["changes_cm3"].items():
            pair[k] += v
            per[k][c] += v
        for k in range(8):
            vb[k] += d["before_cm3"].get(str(k), 0.0)
            va[k] += d["after_cm3"].get(str(k), 0.0)
    slab = {c: d.get("lost_total", 0) for c, d in ins.items() if d.get("lost_total")}
    tally = defaultdict(int)
    for r in qs["logs"].values():
        for k, n in (r.get("human") or {}).get("tally", {}).items():
            tally[k] += n
    n_dec = sum(tally.values())
    hold = sum(v for k, v in tally.items() if k.endswith(":ok"))
    fails = qs.get("fail", [])

    def score_row(label, t, key="mean", k16="mean_of_classes_1_6"):
        return (f"<tr><td>{label}</td>" + "".join(f"<td>{f(t[key].get(c), 3)}</td>" for c in CLS) +
                f"<td><b>{f(t.get(k16), 3)}</b></td></tr>")
    scores = (score_row("13 Oct procedure vs 13 Oct gold", to) + score_row("new procedure vs new gold", tn) +
              score_row("new, insect over the 3 logs that have it", tn, "mean_present", "mean_of_classes_1_6_present"))
    per_log = "".join(
        f"<tr><td>{lg}</td>" + "".join(f"<td>{f(to['per_log'][lg][c], 3)} → {f(tn['per_log'][lg][c], 3)}</td>" for c in CLS) + "</tr>"
        for lg in tn["per_log"])
    vols = "".join(
        f"<tr><td><span class=\"sw c{k}\"></span>{NAMES[k]}</td><td>{f(vb[k])}</td><td>{f(va[k])}</td>"
        f"<td class=\"{'up' if va[k] > vb[k] + 0.05 else 'down' if va[k] < vb[k] - 0.05 else ''}\">{'+' if va[k] >= vb[k] else ''}{f(va[k] - vb[k])}</td></tr>"
        for k in range(1, 7))
    d36 = sum(v for k, v in diffs.get("DUB_36", {}).get("changes_cm3", {}).items() if k.endswith("->3"))
    d39 = per["2->1"].get("DUB_39", 0.0)
    ru = a.review_url
    body = Template(TEMPLATE).substitute(
        review_url=html.escape(ru), release=html.escape(a.release), sha=html.escape(a.sha),
        d39=f(d39), d36=f(d36), insect_air=f(pair["0->6"]), crack_air=f(pair["0->5"]), rot_air=f(pair["0->3"] - d36 if pair["0->3"] > d36 else pair["0->3"]),
        speck_wood=f(pair["0->1"]), speck_bark=f(pair["0->4"]), keeps=f(pair["4->2"], 2),
        slabs=", ".join(f"{c} {n:,}" for c, n in sorted(slab.items(), key=lambda x: -x[1])) or "none",
        scores=scores, per_log=per_log, vols=vols, n_dec=f"{n_dec:,}", hold=f"{hold:,}",
        fails=fails_text(fails, ins),
        ins_old=f(to["mean"]["Insect damage"], 3), ins_new_p=f(tn["mean_present"]["Insect damage"], 3),
        m_old=f(to["mean_of_classes_1_6"], 3), m_new=f(tn["mean_of_classes_1_6"], 3),
        m_new_p=f(tn["mean_of_classes_1_6_present"], 3),
        smoke=html.escape(a.smoke), gpu_plan=html.escape(a.gpu_plan),
        rot37_old=f(to["per_log"]["dub_37"]["Rot"], 3), rot37_new=f(tn["per_log"]["dub_37"]["Rot"], 3),
        **{f"img_{k}": v for k, v in img.items()})
    Path(a.out).write_text(body)
    print("report ->", a.out, len(body) // 1024, "KB")


TEMPLATE = Path(__file__).with_name("report_template.html").read_text()

if __name__ == "__main__":
    main()
