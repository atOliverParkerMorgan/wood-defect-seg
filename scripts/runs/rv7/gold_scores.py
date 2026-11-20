"""Mean Dice over the 5 annotated logs (parts summed per log) of the procedure vs the gold: python gold_scores.py DIR..."""
import json, glob, sys, collections
NAMES = {"1": "wood", "2": "knot", "3": "rot", "4": "bark", "5": "crack", "6": "insect"}
for v in sys.argv[1:]:
    acc = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0]))
    for f in sorted(glob.glob(v + "/*.score.json")):
        d = json.load(open(f)); log = d["case"].split("_part")[0]
        for c, (tp, fp, fn) in d["new_vs_final"].items():
            a = acc[c][log]; a[0] += tp; a[1] += fp; a[2] += fn
    row = {}
    for c, n in NAMES.items():
        ds = [2 * tp / (2 * tp + fp + fn) for tp, fp, fn in acc[c].values() if 2 * tp + fp + fn]
        row[n] = round(sum(ds) / len(ds), 3) if ds else None
    row["mean"] = round(sum(x for x in row.values() if x is not None) / 6, 3)
    print(v, row)
