"""Assemble the pin review page from the cluster renders (scripts/review2/render.py).

python scripts/review2/build.py --page DIR [--scores-old FILE --scores-new FILE] [--release 2026-10-2x] [--out DIR]

  --page        the pulled render output (img/<case>_ct.jpg, img/<case>_radial.jpg, cases/<case>.js)
  --scores-old  final_gold summary.json of the 19 Oct procedure;  --scores-new  the same for the new one (optional)
Reads notes.json (the user's notes of 2026-10-25) and fixes.json (what changed per noted case) next to this script.
Writes OUT/index.html (opens from disk), OUT/artifact.html (the same page for the Artifact tool, which adds the
document skeleton) and OUT/review_index.js; copies the case scripts and the two images per case the page shows.
"""
import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FAMILY = {**{c: "bright bark over dried sapwood" for c in ("DUB_14", "DUB_16", "DUB_18", "DUB_22", "DUB_40")},
          **{c: "dried sapwood band" for c in ("DUB_17", "DUB_23", "DUB_36")},
          **{c: "bright stripe under the bark" for c in ("DUB_2", "DUB_29", "DUB_35", "DUB_39")}}
CLS = ["Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage"]
INTRO = ("The labels of all 31 logs and 21 gold parts after round 4: your 117 drawings of 6-8 November (111 on DUB_4, "
         "6 on DUB_2), read as an idea, not only where you drew. DUB_4's bark is now learned from your bark and wood "
         "drawings for the whole log: bare where the rays run up to the surface, the loose plates down to the gap under "
         "them, also on the 16 frames you did not draw. The open mouth of a crack at the surface is Crack on every log. "
         "Your earlier pins are on each log: green where they hold now, red where they do not (for a drawn area: the "
         "share of what it asked for, read with the CT). Compare with the {before} labels, and wherever a label is "
         "still wrong, pick its class (keys 0-6) and click, drag a line, or drag a loop back to its start to fill an "
         "area; further drags add to the same pin until Enter, and H hides a pin's dialog. Note (C) asks for a comment "
         "with each pin. Pins are saved for Claude as you make them. You need not draw every frame: a pattern drawn on a "
         "few frames is taken to the rest of the log where the CT shows the same thing (say so in a comment, or tick "
         "\"same problem elsewhere in this log\"). Under the cross-section is a plane along the log through its axis (16 "
         "of them, [ ] to turn, Alt+click on the cross-section for the one through that point): a stroke along the log "
         "there fixes a whole stretch at once, 3 mm to each side of the plane. Your notes of 25 October are under Your "
         "notes.")


def pin_ok(d) -> dict:
    """Per pin, how many of its records (points of a line, areas) hold in the labels shown: {id: [ok, n]}."""
    out = {}
    for f in sorted(Path(d).glob("*.json")) if d else []:
        for r in load(f).get("pins", []):
            k = r.get("fill_of") or r.get("stroke_of") or r["id"]
            o = out.setdefault(k, [0, 0])
            o[0] += bool(r.get("ok"))
            o[1] += 1
    return out


def load(p):
    return json.loads(Path(p).read_text())


def case_doc(js: Path) -> dict:
    t = js.read_text()
    return json.loads(t[t.index(",") + 1: t.rindex(")")])


def order(c):
    num = "".join(ch for ch in c["case"].split("_")[1] if ch.isdigit()) or "0"
    return (c["kind"] != "log", int(num), c["case"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", required=True)
    ap.add_argument("--scores-old")
    ap.add_argument("--scores-new")
    ap.add_argument("--release", default="new")
    ap.add_argument("--before-release", default="19 Oct")
    ap.add_argument("--out", default=str(REPO / "data/annotation/review2"))
    ap.add_argument("--pins-dir", help="the cases' pins.json (<case>.json): whether each earlier pin holds")
    args = ap.parse_args()
    page, out = Path(args.page), Path(args.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    notes = load(HERE / "notes.json")["notes"]
    fixes = load(HERE / "fixes.json")["fixes"] if (HERE / "fixes.json").exists() else {}
    cases, tot_b, tot_a, have_vol = [], [0.0] * 8, [0.0] * 8, False
    for js in sorted((page / "cases").glob("*.js")):
        d = case_doc(js)
        name = d["case"]
        m = {"case": name, "kind": d["kind"], "changed_cm3": d.get("changed_cm3")}
        if d["kind"] != "log":
            m["log"] = name.split("_part")[0]
        vol = d.get("vol")
        if vol:
            m["before"] = {int(k): v for k, v in vol["before"].items()}
            m["after"] = {int(k): v for k, v in vol["after"].items()}
            if d["kind"] == "log":
                have_vol = True
                for k in range(8):
                    tot_b[k] += m["before"].get(k, 0.0)
                    tot_a[k] += m["after"].get(k, 0.0)
        for k in ("bark", "knot", "bark_learned"):
            if d.get(k):
                m[k] = d[k]
        m["family"] = FAMILY.get(name)
        if name in notes:
            m["note"] = notes[name]["note"]
            m["fixes"] = fixes.get(name, [])
        cases.append(m)
        shutil.copyfile(js, out / "cases" / js.name)
        for kind in ("ct", "radial"):
            src = page / "img" / f"{name}_{kind}.jpg"
            if src.exists():
                shutil.copyfile(src, out / "img" / src.name)
    cases.sort(key=order)
    known = {c["case"] for c in cases}
    note_list = [{"case": c, "note": n["note"], "frames": n.get("frames", []), "examples": n.get("examples", []),
                  "fixes": fixes.get(c, [])} for c, n in notes.items() if c in known]
    note_list.sort(key=lambda n: order({"case": n["case"], "kind": "log"}))
    scores = None
    if args.scores_old and args.scores_new:
        def row(label, t, key="mean", k16="mean_of_classes_1_6"):
            return {"label": label, "mean": {c: t[key].get(c) for c in CLS}, "mean16": t.get(k16)}
        so, sn = load(args.scores_old)["table"]["new_vs_final"], load(args.scores_new)["table"]["new_vs_final"]
        scores = {"note": "Each step that builds the logs' labels, run without any human decision on held-out "
                          "predictions of the 21 annotated parts, scored against the gold built with the same "
                          "conventions (Dice, mean over the 5 logs).",
                  "rows": [row(f"{args.before_release} procedure vs its gold", so), row("new procedure vs new gold", sn)]}
        if "mean_present" in sn:
            scores["rows"].append(row("new, insect only over logs that have it", sn, "mean_present",
                                      "mean_of_classes_1_6_present"))
    # the class each earlier pin asks for, with Claude's reading of comment-only pins (scripts/review2/pin_targets.py)
    targets = {}
    for f in sorted((REPO / "data/annotation/human_review2").glob("pins_*.json")):
        for p in json.loads(f.read_text()).get("pins", []):
            if p.get("target"):
                targets[p["id"]] = {"target": p["target"], "from": p.get("target_from") or ""}
    data = {"release": args.release, "before_release": args.before_release,
            "subtitle": f"31 logs and 21 gold parts, new labels against {args.before_release}",
            "intro": INTRO.format(before=args.before_release), "cases": cases, "notes": note_list, "scores": scores,
            "volumes": [{"cls": k, "before": round(tot_b[k], 1), "after": round(tot_a[k], 1)} for k in range(1, 8)]
            if have_vol else [], "targets": targets, "pin_ok": pin_ok(args.pins_dir)}
    (out / "review_index.js").write_text("window.REVIEW = " + json.dumps(data) + ";\n")
    body = (HERE / "page.html").read_text()
    (out / "artifact.html").write_text(body)
    (out / "index.html").write_text("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
                                     "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1,viewport-fit=cover\">"
                                     "</head><body>\n" + body + "\n</body></html>\n")
    print(f"{len(cases)} cases, {len(note_list)} notes -> {out}")


if __name__ == "__main__":
    main()
