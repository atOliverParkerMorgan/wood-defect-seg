"""Mean-over-logs Dice per class from score_bg JSONs (pooled per log, as cli._gold_summary)."""
import glob
import json
import math
import sys

NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage"]


def dice(tp, fp, fn):
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else math.nan


def main(root):
    docs = [json.load(open(f)) for f in sorted(glob.glob(f"{root}/*.json"))]
    logs = sorted({d["case"].rsplit("_part", 1)[0] for d in docs})
    variants = ["pred1_G", "pred2_G", "pred1_G2", "pred2_G2"]
    table = {}
    for v in variants:
        per_log = {}
        for lg in logs:
            tot = {c: [0, 0, 0] for c in range(7)}
            for d in docs:
                if d["case"].rsplit("_part", 1)[0] != lg:
                    continue
                for c, cnt in d[v].items():
                    if int(c) < 7:
                        for k in range(3):
                            tot[int(c)][k] += cnt[k]
            per_log[lg] = {NAMES[c]: dice(*tot[c]) for c in range(7)}
        mean = {}
        for n in NAMES:
            vals = [per_log[lg][n] for lg in logs if math.isfinite(per_log[lg][n])]
            mean[n] = sum(vals) / len(vals) if vals else math.nan
        table[v] = {"per_log": per_log, "mean": mean}
    print("variant   " + "".join(n[:10].rjust(12) for n in NAMES))
    for v in variants:
        print(v.ljust(10) + "".join(f"{table[v]['mean'][n]:12.4f}" for n in NAMES))
    print("per log, Background / Healthy wood:")
    for lg in logs:
        print(lg.ljust(8) + "  ".join(f"{v}: {table[v]['per_log'][lg]['Background']:.4f}/{table[v]['per_log'][lg]['Healthy wood']:.4f}"
                                      for v in variants))
    tot_p, tot_g = {}, {}
    for d in docs:
        for k, x in ((k, x) for k, x in d["stats_pred"].items() if isinstance(x, (int, float))):
            tot_p[k] = tot_p.get(k, 0) + x
        for k, x in ((k, x) for k, x in d["stats_gold"].items() if isinstance(x, (int, float))):
            tot_g[k] = tot_g.get(k, 0) + x
    print("step on pred (voxels):", tot_p)
    print("step on gold (voxels):", tot_g)
    json.dump(table, open(f"{root}/../score_bg_table.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
