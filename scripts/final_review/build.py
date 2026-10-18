"""Assemble the final-label review page from the cluster outputs.

python scripts/final_review/build.py --page DIR --qa DIR --gold-build DIR --scores-old FILE --scores-new FILE [--out DIR]

  --page        the pulled ~/review_fix/page (img/, cases/)
  --qa          the pulled ~/review_fix/qa (<log>.diff.json from rv_apply.py)
  --gold-build  the pulled data/annotation/final_gold_v2 (<part>.build.json)
  --scores-old  final_gold/summary.json of the 2026-10-13 run;  --scores-new  final_gold_v2/summary.json
Writes OUT/index.html (a page that opens from disk), OUT/artifact.html (the same page for the Artifact tool, which adds
the document skeleton), OUT/review_index.js; img/ and cases/ are copied next to them.
"""
import argparse
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REL = REPO / "data/release/final_labels_2026-10-13"
NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage", "Ignore"]
FAMILY = {**{c: "bright bark over dried sapwood" for c in ("DUB_14", "DUB_16", "DUB_18", "DUB_22", "DUB_40")},
          **{c: "dried sapwood band" for c in ("DUB_17", "DUB_23", "DUB_36")},
          **{c: "bright stripe under the bark" for c in ("DUB_2", "DUB_29", "DUB_35", "DUB_39")}}
WHY = {("Background", "Insect damage"): "Air in an insect gallery whose ends were already Insect: the gallery's open middle.",
       ("Background", "Crack"): "The open air of a crack, between its margins (crack = gap + one voxel).",
       ("Background", "Rot"): "Air enclosed in rot or in a hollow knot centre of 3 mm or more (your rot Q3/Q4).",
       ("Background", "Healthy wood"): "Speckle: voxels below the air threshold but surrounded by tissue (partial volume), not air.",
       ("Background", "Bark"): "Speckle in the bark layer: partial-volume tissue, not air.",
       ("Background", "Knot"): "A void under 3 mm inside a knot (your rot Q4: smaller than 3 mm stays knot).",
       ("Knot", "Healthy wood"): "The knot step: a knot band under the bark (the bright stripe you ruled wood) becomes wood.",
       ("Healthy wood", "Rot"): "Decayed walls between voids, inside the decayed region (ruling).",
       ("Knot", "Bark"): "The knot step on this log: knot inside the bark layer that is not a stub becomes bark.",
       ("Bark", "Knot"): "A knot stub through the bark keeps Knot (the knot step, or your keep decision)."}


def load(p):
    return json.loads(Path(p).read_text())


def dominant(d):
    return max(d, key=d.get) if d else None


def main():
    ap = argparse.ArgumentParser()
    for a in ("--page", "--qa", "--gold-build", "--scores-old", "--scores-new"):
        ap.add_argument(a, required=True)
    ap.add_argument("--out", default=str(REPO / "data/annotation/final_review"))
    ap.add_argument("--release", default="2026-10-19")
    ap.add_argument("--audit", default=None, help="the pulled ~/review_fix/audit (cards/<log>.json)")
    args = ap.parse_args()
    page, qa, gb, out = Path(args.page), Path(args.qa), Path(args.gold_build), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rel_qa = load(REL / "qa.json")
    void_rulings = load(REPO / "configs/rulings/voids.json")["rulings"]
    knot_rulings = load(REPO / "configs/rulings/knot.json")["logs"]
    cases, tot_b, tot_a = [], [0.0] * 8, [0.0] * 8
    for js in sorted((page / "cases").glob("*.js")):
        name = js.stem
        d = json.loads(js.read_text()[js.read_text().index(",") + 1: js.read_text().rindex(")")])
        # attach a reason to each change, by its main from -> to
        for ch in d.get("changes", []):
            key = (dominant(ch["from"]), dominant(ch["to"]))
            ch["why"] = WHY.get(key, "")
            near = sorted(void_rulings.get(name, []), key=lambda r: sum((a - b) ** 2 for a, b in zip(ch["point"], r["point"])))
            if near and key[1] == "Rot" and ch["cm3"] >= 5 and \
                    sum((a - b) ** 2 for a, b in zip(ch["point"], near[0]["point"])) <= 200 ** 2:
                ch["why"] = "Ruling: " + near[0]["why"]
        js.write_text(f"window.REVIEW_CASE({json.dumps(name)}, {json.dumps(d)});\n")
        m = {"case": name, "kind": d["kind"], "changed_cm3": d.get("changed_cm3", 0.0)}
        if d["kind"] == "log":
            diff = load(qa / f"{name}.diff.json")
            m["before"] = {int(k): v for k, v in diff["before_cm3"].items()}
            m["after"] = {int(k): v for k, v in diff["after_cm3"].items()}
            for k in range(8):
                tot_b[k] += m["before"].get(k, 0.0)
                tot_a[k] += m["after"].get(k, 0.0)
            prov = REL / "provenance" / name
            bark = load(prov / "bark_status.json") if (prov / "bark_status.json").exists() else {}
            ch = bark.get("choices", {})
            m["bark"] = f"{dominant(ch)} ({ch.get(dominant(ch), 0)}/{sum(ch.values())} sectors)" if ch else None
            q = rel_qa.get(name, {})
            m["knot"] = "apply" if diff.get("knot_applied") else "leave"
            m["knot_ruling"] = name in knot_rulings
            rs = load(prov / "rot_status.json").get("choices", {}) if (prov / "rot_status.json").exists() else {}
            m["rot"] = ", ".join(f"{v} {k}" for k, v in sorted(rs.items(), key=lambda x: -x[1])) if rs else None
            h = q.get("human", {})
            if h:
                hold = sum(v for k, v in h.get("tally", {}).items() if k.endswith(":ok"))
                m["human"] = {"n": h.get("n", 0), "hold": hold}
            m["family"] = FAMILY.get(name)
            v = diff.get("voids", {})
            parts = [f"{NAMES[k]} {abs(m['after'].get(k, 0) - m['before'].get(k, 0)):.1f} cm³ {'more' if m['after'].get(k, 0) > m['before'].get(k, 0) else 'less'}"
                     for k in (1, 2, 3, 4, 5, 6) if abs(m["after"].get(k, 0) - m["before"].get(k, 0)) >= 0.5]
            m["summary"] = ("Changed: " + "; ".join(parts) + ".") if parts else "Changes under 0.5 cm³ per class."
        else:
            b = load(gb / f"{name}.build.json")
            vox = 1.0
            m["log"] = name.split("_part")[0]
            m["before"], m["after"] = {}, {}
            # gold: the cases/<part>.js carry no volumes; take them from the release volumes and the build counts
            relv = {r.split(",")[0]: r.split(",")[2:] for r in (REL / "volumes.csv").read_text().splitlines()[1:]}
            if name in relv:
                m["before"] = {k: float(x) for k, x in enumerate(relv[name]) if x}
            zo = d["zooms"]
            vox = zo[0] * zo[1] * zo[2] / 1e3
            m["after"] = {int(k): v * vox for k, v in b.get("final", {}).items()}
            m["summary"] = "Gold part: the 13 October gold is CVAT + bark layer + knot stubs + crack redraw + background/wood; the new one adds the void step."
        rul = []
        for r in void_rulings.get(name, []):
            rul.append({"title": f"{r['to']} for the void at {r['point']} ({r['region']})", "why": r["why"]})
        if name in knot_rulings:
            rul.append({"title": f"knot step {knot_rulings[name]['state']}", "why": knot_rulings[name]["why"]})
        m["rulings"] = rul
        cases.append(m)
    order = lambda c: (c["kind"] != "log", int("".join(ch for ch in c["case"].split("_")[1] if ch.isdigit()) or 0), c["case"])
    cases.sort(key=order)
    vols = [{"cls": k, "before": round(tot_b[k], 1), "after": round(tot_a[k], 1)} for k in range(1, 8)]
    so, sn = load(args.scores_old), load(args.scores_new)
    cls = ["Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage"]

    def row(label, t, key="mean", k16="mean_of_classes_1_6"):
        return {"label": label, "mean": {c: t[key].get(c) for c in cls}, "mean16": t.get(k16)}
    rows = [row("13 Oct procedure vs 13 Oct gold", so["table"]["new_vs_final"]),
            row("new procedure vs new gold", sn["table"]["new_vs_final"])]
    if "mean_present" in sn["table"]["new_vs_final"]:
        rows.append(row("new, insect only over logs that have it", sn["table"]["new_vs_final"], "mean_present",
                        "mean_of_classes_1_6_present"))
    data = {"release": args.release, "subtitle": "31 logs and 21 gold parts, 13 October release against the review fixes",
            "intro": INTRO, "cases": cases, "volumes": vols, "findings": FINDINGS,
            "scores": {"note": SCORE_NOTE, "rows": rows}}
    (out / "review_index.js").write_text("window.REVIEW = " + json.dumps(data) + ";\n")
    if args.audit and (Path(args.audit) / "cards").is_dir():
        items, sprites = [], {}
        for f in sorted((Path(args.audit) / "cards").glob("*.json")):
            its = json.loads(f.read_text())
            if its:
                sprites[f.stem] = len(its)
            for o in its:
                items.append({"id": o["id"], "case": o["case"], "cls_name": NAMES[o["cls"]], "mm3": o["mm3"],
                              "card": o["card"], "n": o["n"]})
        audit = {"items": items, "sprites": sprites, "classes": ["Knot", "Rot", "Crack", "Insect damage"],
                 "previous": {"Knot": 77, "Rot": 84, "Crack": 68, "Insect damage": 94}, "intro": AUDIT_INTRO}
        (out / "audit_index.js").write_text("window.AUDIT = " + json.dumps(audit) + ";\n")
    for sub in ("img", "cases"):
        if (page / sub).resolve() != (out / sub).resolve():
            shutil.copytree(page / sub, out / sub, dirs_exist_ok=True)
    body = (Path(__file__).parent / "page.html").read_text()
    (out / "artifact.html").write_text(body)
    (out / "index.html").write_text("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
                                     "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1,viewport-fit=cover\">"
                                     "</head><body>\n" + body + "\n</body></html>\n")
    print(f"{len(cases)} cases -> {out}")


INTRO = ("Skim each log and part: step through its cross-sections and the two planes along the log, compare with the "
         "13 October labels (B), and look at the biggest changes, each with a keep or revert choice. Mark each case "
         "Looks right, Needs work or Not sure and say what is wrong in the note; nothing changes in the labels until "
         "a rebuild reads your decisions.")
SCORE_NOTE = ("Each step that builds the logs' labels, run without any human decision on held-out predictions of the 21 "
              "annotated parts, scored against the gold built with the same conventions (Dice, mean over the 5 logs). "
              "Bark, crack and now void labels in the gold come from the same procedures as the prediction, so for "
              "those classes the score partly measures consistency. The insect mean of the first two rows counts Dice "
              "0 on dub_11 and dub_5, whose gold has no insect damage; the last row leaves them out.")
AUDIT_INTRO = ("120 objects drawn at random from the new labels of the 31 logs, 30 per class (seed 20261019), shown in "
               "a shuffled order. Say whether each is what its label says, as in your random audit of 7 October "
               "(knot 77 %, rot 84 %, crack 68 % kept; insect 94 % kept over all 880 you reviewed), and how good its "
               "outline is. The result is the precision of the release on logs nobody annotated. Keys: 1 yes, 2 not a "
               "defect, 3 another class, arrows to move.")
FINDINGS = []   # filled by findings.json next to this script if present


if __name__ == "__main__":
    fj = Path(__file__).parent / "findings.json"
    if fj.exists():
        FINDINGS.extend(json.loads(fj.read_text()))
    main()
