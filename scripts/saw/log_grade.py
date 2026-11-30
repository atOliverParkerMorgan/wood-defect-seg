"""Indicative log grades (src/wood_seg/analysis/log_grade.py) for every log report in a results folder. Light: reads
JSON and CSV only, runs anywhere.

    python log_grade.py RESULTS [CONFIG]

RESULTS holds log_report/<case>.json, knot_csv/<case>.csv and knot_state/<case>_state.csv. Writes
RESULTS/log_grade/<case>.json and RESULTS/log_grade/summary.csv: per log and view (visible, ct) the grade with all
features, and the grade without the diameter limit (the defects alone; our logs are 0.25-0.35 m thick).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from wood_seg.analysis import log_grade

ROOT = Path(__file__).resolve().parents[2]


def main(res: Path, cfg_path: Path) -> list:
    cfg = log_grade.load_config(cfg_path)
    out = res / "log_grade"
    out.mkdir(exist_ok=True)
    rows = []
    for rp in sorted((res / "log_report").glob("*.json")):
        case = rp.stem
        rep = json.loads(rp.read_text())
        if not rep.get("ends"):
            print(case, "has no end faces: rerun log_report.py", file=sys.stderr)
        kp, sp = res / "knot_csv" / f"{case}.csv", res / "knot_state" / f"{case}_state.csv"
        knots = list(csv.DictReader(open(kp))) if kp.exists() else []
        st_rows = list(csv.DictReader(open(sp))) if sp.exists() else []
        states = {r["knot"]: r["state"] for r in st_rows}
        kinds = {r["knot"]: r["kind"] for r in knots}
        clash = sum(kinds.get(r["knot"]) != r["kind"] for r in st_rows)
        doc = {"case": case, "config": str(cfg_path), "knot_state_kind_mismatch": clash,
               "with_diameter": log_grade.grade_log(rep, knots, states, cfg),
               "defects_only": log_grade.grade_log(rep, knots, states, cfg, ignore=["min_mid_diameter_mm"])}
        (out / f"{case}.json").write_text(json.dumps(doc, indent=1))
        for view in ("visible", "ct"):
            g, g0 = doc["with_diameter"][view], doc["defects_only"][view]
            nxt = g0["held_back_by"].get(list(g0["held_back_by"])[-1]) if g0["held_back_by"] else []
            rows.append({"case": case, "view": view, "grade": g["grade"], "grade_defects_only": g0["grade"],
                         "held_back_by": "; ".join(f"{k} {v} > {lim}" if not k.startswith("min_") else
                                                   f"{k} {v} < {lim}" for k, v, lim in nxt),
                         **{f"class_{k}": c for k, c in g["by_group"].items()}, **g["features"]})
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    res = Path(sys.argv[1])
    cfg = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "configs" / "sawmill_grade.yaml"
    for r in main(res, cfg):
        print(r["case"], r["view"], r["grade"], r["grade_defects_only"], r["held_back_by"])
