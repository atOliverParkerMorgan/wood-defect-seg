import json, sys
for f in sys.argv[1:]:
    s = json.load(open(f))["summary"]
    per = " ".join(f"{k.split()[0][:6]} {v['dice']:.3f}" for k, v in s["mean"].items() if isinstance(v, dict) and "dice" in v)
    lo, hi = s["ci95_mean_dice_1_6"]
    ins = s.get("insect_detection_pooled", {}).get("f1", float("nan"))
    print(f"{f.split('phase1/')[-1]:62s} mean {s['mean_dice_1_6']:.3f} [{lo:.3f}-{hi:.3f}] | {per} | insect F1 {ins:.3f}")
