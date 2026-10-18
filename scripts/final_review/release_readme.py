"""Fill scripts/final_labels/RELEASE_README_2026-10-19.md's {CHANGELOG} and {SCORES} from the run's outputs.

python scripts/final_review/release_readme.py --qa DIR --scores-old FILE --scores-new FILE --out FILE
({SHA} is left for build_release.py.)
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

CLS = ["Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage"]


def main():
    ap = argparse.ArgumentParser()
    for a in ("--qa", "--scores-old", "--scores-new", "--out"):
        ap.add_argument(a, required=True)
    a = ap.parse_args()
    qa = Path(a.qa)
    pair, per = defaultdict(float), defaultdict(lambda: defaultdict(float))
    for p in sorted(qa.glob("*.diff.json")):
        d = json.loads(p.read_text())
        for k, v in d["changes_cm3"].items():
            pair[k] += v
            per[k][d["case"]] += v
    ins = [json.loads(p.read_text()) for p in sorted(qa.glob("*.insect.json"))]
    slabs = {d["case"]: d["lost_total"] for d in ins if d.get("lost_total", 0) > 100}
    d36 = sum(per[k].get("DUB_36", 0.0) for k in per if k.endswith("->3"))
    so, sn = json.loads(Path(a.scores_old).read_text()), json.loads(Path(a.scores_new).read_text())
    to, tn = so["table"]["new_vs_final"], sn["table"]["new_vs_final"]
    ch = f"""- **Air inside the log** goes to the defect it lies in (new last step, `annotation/voids.py`): Insect
  {pair['0->6']:.1f} cm³ (gallery middles), Crack {pair['0->5']:.1f} cm³ (open air of checks and splits), Rot
  {pair['0->3']:.1f} cm³ (air enclosed in rot or a decayed knot, and the DUB_36 rulings). Partial-volume speckle in sound-walled
  voids and gaps under the bark: Healthy wood {pair['0->1']:.1f} cm³, Bark {pair['0->4']:.1f} cm³.
- **DUB_36** (rulings, `configs/rulings/voids.json`): a 300 cm³ hollow knot and a block of cube-shaped voids (cubical rot by
  appearance) are Rot, {d36:.1f} cm³ in all.
- **DUB_39** (ruling, `configs/rulings/knot.json`): the knot step applies, as the author's stripe ruling of 2026-10-13 implies:
  {per['2->1'].get('DUB_39', 0.0):.1f} cm³ of knot band became wood.
- **Insect slabs on radial checks**: the crack step no longer takes a piece of a longer crack for a network confined to one
  cross-section. Insect returned to crack/wood on the logs: {', '.join(f'{c} {n:,} vx' for c, n in sorted(slabs.items(), key=lambda x: -x[1])) or 'none over 100 voxels'};
  on the gold, dub_37_part4 lost 28,485 voxels of false insect and dub_37_part1 884.
- **Knot keeps on 'leave' logs**: the author's knot keeps stay Knot inside the bark layer, {pair['4->2']:.2f} cm³.
- The crack step was rerun on DUB_14/16/17/18/20/22/23/36/40, from their current labels (most had run before the rot rerun
  of 2026-10-13): small redraw differences, the largest on DUB_23 ({per['5->2'].get('DUB_23', 0.0):.1f} cm³ of crack inside knots
  no longer drawn, {per['1->5'].get('DUB_23', 0.0):.1f} cm³ newly drawn).
- The 2026-10-13 release, `data/raw/labels_final` and master are unchanged; this release's gold is
  `data/raw/labels_final_v2` (crack codes `data/annotation/gold_crack_v2`)."""

    def row(label, t, key="mean", k16="mean_of_classes_1_6"):
        return f"| {label} | " + " | ".join(f"{t[key][c]:.3f}" for c in CLS) + f" | {t[k16]:.3f} |"
    sc = "\n".join([
        "Every step that built `logs/` was also run, without any human decision, on held-out model predictions of the 21",
        "annotated parts and scored against `gold/` (Dice, mean over the 5 logs):", "",
        "| | wood | knot | rot | bark | crack | insect | mean |", "|---|---|---|---|---|---|---|---|",
        row("2026-10-13 procedure vs 2026-10-13 gold", to), row("this procedure vs this gold", tn),
        row("same, insect over the 3 logs whose gold has insect", tn, "mean_present", "mean_of_classes_1_6_present"), "",
        "The 2026-10-13 insect score counted Dice 0 on dub_11 and dub_5, annotated without insect, and scored dub_37 at 0.386",
        "only because gold and procedure shared the false insect slabs; the procedure finds none of dub_37's insect damage",
        f"(0.001). Bark, crack and void labels in `gold/` come from the same procedures as the prediction, so for those the",
        "score partly measures consistency."])
    t = Path(__file__).resolve().parents[1] / "final_labels" / "RELEASE_README_2026-10-19.md"
    Path(a.out).write_text(t.read_text().replace("{CHANGELOG}", ch).replace("{SCORES}", sc))
    print("README ->", a.out)


if __name__ == "__main__":
    main()
