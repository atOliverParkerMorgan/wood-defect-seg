"""Summarise bg_probe JSONs: per log / part, cm3 of each problem category (labels, and pred for gold parts)."""
import glob
import json
import re
import sys


def summ(ct):
    def s(pat):
        return sum(v for k, v in ct.items() if isinstance(v, float) and re.fullmatch(pat, k))
    return {
        "wood_off_env": s(r"L1_Y\d_E0_M\d"), "knot_off_env": s(r"L2_Y\d_E0_M\d"),
        "wood_off_hull": ct["off_hull_cm3"].get("1", 0) + ct["off_hull_cm3"].get("2", 0),
        "bg_on_layerwood": s(r"L0_Y1_E\d_M\d"), "bg_mat_in_env": s(r"L0_Y\d_E1_M1"),
        "woodknot_void": s(r"L[12]_Y\d_E1_M0"), "bg_void": s(r"L0_Y\d_E1_M0"),
        "wood_total": s(r"L1_Y\d_E\d_M\d"), "woodknot_layer_outside_in_env": s(r"L[12]_Y0_E1_M\d"),
        "wood_untouched": s(r"L1_Y3_E\d_M\d"), "mat_off_env_bg": s(r"L0_Y\d_E0_M1"),
    }


def main(root):
    rows = []
    for f in sorted(x for x in glob.glob(f"{root}/*.json") if not x.endswith("summary_rows.json")):
        d = json.load(open(f))
        r = {"name": d["name"], **{k: round(v, 2) for k, v in summ(d["crosstab"]).items()}}
        if "pred_crosstab" in d:
            r.update({"P_" + k: round(v, 2) for k, v in summ(d["pred_crosstab"]).items()})
        sp = d["specks"]
        r["islands_off_env_cm3"] = round(sp.get("islands_mostly_off_env_mm3", 0) / 1e3, 3)
        r["bg_holes_cm3"] = round(sp.get("bg_holes_total_mm3", 0) / 1e3, 3)
        r["bg_holes_mat_cm3"] = round(sp.get("bg_holes_material_mm3", 0) / 1e3, 3)
        v = d["voids"]
        big = v.get("largest", [])
        r["cavities_gt6mm"] = [(x["mm3"], x["thick_mm"], x["open"], x["lab_mm3"]) for x in big if x["thick_mm"] > 6][:6]
        r["meta_wood"] = d.get("meta_wood")
        r["wood_lab"] = d["wood_stats_labels"]
        r["wood_mat"] = d["wood_stats_material"]
        rows.append(r)
    json.dump(rows, open(f"{root}/summary_rows.json", "w"), indent=1)
    keys = ["wood_off_env", "knot_off_env", "wood_off_hull", "bg_on_layerwood", "bg_mat_in_env", "woodknot_void",
            "bg_void", "wood_untouched", "mat_off_env_bg", "islands_off_env_cm3", "bg_holes_cm3", "wood_total"]
    print("name".ljust(20) + "".join(k[:12].rjust(13) for k in keys) + "  meta_wood  wood_lab  wood_mat")
    for r in rows:
        print(r["name"].ljust(20) + "".join(f"{r.get(k, 0):13.2f}" for k in keys) + f"  {r['meta_wood']} {r['wood_lab']} {r['wood_mat']}")
        if "P_wood_off_env" in r:
            print("  pred".ljust(20) + "".join(f"{r.get('P_' + k, 0):13.2f}" if 'P_' + k in r else ' ' * 13 for k in keys))
    for r in rows:
        if r["cavities_gt6mm"]:
            print(r["name"], "cavities>6mm:", r["cavities_gt6mm"])


if __name__ == "__main__":
    main(sys.argv[1])
