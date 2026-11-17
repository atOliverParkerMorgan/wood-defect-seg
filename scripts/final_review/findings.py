"""The overview cards of the review page, with numbers from the run's outputs.

python scripts/final_review/findings.py --qa DIR --scores-old FILE --scores-new FILE [--goldcrack DIR]
  --qa          the pulled ~/review_fix/qa (<log>.diff.json, <log>.insect.json, <part>.goldcrack.json)
-> scripts/final_review/findings.json (read by build.py)
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage", "Ignore"]


def f1(x):
    return f"{x:,.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", required=True)
    ap.add_argument("--scores-old", required=True)
    ap.add_argument("--scores-new", required=True)
    a = ap.parse_args()
    qa = Path(a.qa)
    diffs = {p.name.split(".")[0]: json.loads(p.read_text()) for p in sorted(qa.glob("*.diff.json"))}
    ins = {p.name.split(".")[0]: json.loads(p.read_text()) for p in sorted(qa.glob("*.insect.json"))}
    gc = {p.name.split(".")[0]: json.loads(p.read_text()) for p in sorted(qa.glob("*.goldcrack.json"))}
    pair = defaultdict(float)
    per = defaultdict(lambda: defaultdict(float))
    for c, d in diffs.items():
        for k, v in d["changes_cm3"].items():
            pair[k] += v
            per[k][c] += v

    def top(k, n=4):
        return [c for c, _ in sorted(per[k].items(), key=lambda x: -x[1])[:n] if per[k][c] >= 0.5]

    fixed = {c: d["lost_to_crack_fix"] for c, d in ins.items() if d.get("lost_to_crack_fix")}
    so, sn = json.loads(Path(a.scores_old).read_text()), json.loads(Path(a.scores_new).read_text())
    t_old, t_new = so["table"]["new_vs_final"], sn["table"]["new_vs_final"]
    ins_p = t_new.get("mean_present", {}).get("Insect damage")
    g37 = gc.get("dub_37_part4", {}).get("codes_old_new", {}).get("2", [0, 0])
    cards = [
        {"title": "DUB_39: the stripe under the bark was still Knot",
         "html": f"You ruled the bright stripe under the bark of DUB_2/29/35/39 wood on 13 October, after your 'leave' "
                 f"on DUB_39's knot step (12 October, made on images fixed later). The other three logs had it removed. A "
                 f"ruling applies the step to DUB_39: {f1(per['2->1'].get('DUB_39', 0))} cm³ of knot band became wood. "
                 f"The other five 'leave' logs keep your choice (bands of 1-10 cm³).",
         "cases": ["DUB_39", "DUB_2"]},
        {"title": "DUB_36: a hollow knot and a block of cubical rot",
         "html": f"Two rulings: a 300 cm³ cavity inside a ring of knot running out along the branch (a rotted-out branch; "
                 f"your Q4: a hollow knot centre is rot) and a 6 x 6 x 18 cm block of cube-shaped voids near the pith (wood "
                 f"broken into cubes; your Q1/Q3) became Rot: {f1(sum(v for k, v in diffs.get('DUB_36', {}).get('changes_cm3', {}).items() if k.endswith('->3')))} cm³ "
                 f"on a log that had 32 cm³ of rot. Revert either on the case's cards if you read it differently.",
         "cases": ["DUB_36"]},
        {"title": "Radial checks had become insect slabs",
         "html": f"The crack step called thin pieces of real radial checks 'networks confined to one cross-section' and "
                 f"made them Insect (your crack Q4 is about galleries). The fixed rule keeps a piece as crack when the "
                 f"crack runs on past it along the log. Insect that went back to crack: "
                 f"{', '.join(f'{c} {n:,} voxels' for c, n in sorted(fixed.items(), key=lambda x: -x[1])) or 'none on the logs'}; "
                 f"on the gold, dub_37_part4's crack codes went from {g37[0]:,} to {g37[1]:,} insect voxels.",
         "cases": (sorted(fixed, key=lambda c: -fixed[c])[:3] or ["DUB_18"]) + ["dub_37_part4"]},
        {"title": "Air inside a defect now belongs to it",
         "html": f"After the background step, air no class claimed stayed Background even inside galleries, cracks and "
                 f"rotten knots. A new last step gives it the class around it: Insect {f1(pair['0->6'])} cm³ "
                 f"(gallery middles), Crack {f1(pair['0->5'])} cm³ (open air of checks and splits, including a split "
                 f"through the pith of DUB_18), Rot {f1(pair['0->3'])} cm³ (air in rotten or hollow knots, with DUB_36). "
                 f"Gaps under lifting bark and sheets within 8 mm of the surface stay Background, as do cavities with "
                 f"sound walls (your open question).",
         "cases": top("0->6", 2) + top("0->5", 2)},
        {"title": "Speckle in the dried band of stored logs",
         "html": f"Single voxels a little below the air threshold but surrounded by tissue were Background specks, mostly "
                 f"in the dark band under the bark of the stored logs. They are partial-volume tissue: {f1(pair['0->1'])} cm³ "
                 f"surrounded mostly by wood became Healthy wood. Specks on the bark side of the gap under lifting bark "
                 f"stay Background (Bark exists only inside your bark layer), and clear air keeps its label.",
         "cases": top("0->1", 3)},
        {"title": "Your knot keeps on the 'leave' logs",
         "html": f"On logs where you left the knot step off, the bark layer turned your knot keeps inside it into Bark; "
                 f"where the step applies, they are protected. They are protected on both now: "
                 f"{f1(pair['4->2'])} cm³ back to Knot.",
         "cases": [c for c in ("DUB_17", "DUB_22", "DUB_40") if per["4->2"].get(c)] or ["DUB_17"]},
        {"title": "The insect score counted two logs without insect",
         "html": f"dub_11 and dub_5 were annotated without insect damage, so any insect the procedure finds there scores "
                 f"0 and pulled the mean to {t_old['mean']['Insect damage']:.3f}. Over the logs whose gold has insect the "
                 f"new procedure scores {ins_p:.3f}" if ins_p is not None else "",
         "cases": ["dub_37_part4", "dub_1_part1"]},
    ]
    out = Path(__file__).with_name("findings.json")
    out.write_text(json.dumps(cards, indent=1))
    print(f"{len(cards)} cards -> {out}")
    print({k: round(v, 1) for k, v in sorted(pair.items(), key=lambda x: -x[1])})


if __name__ == "__main__":
    main()
