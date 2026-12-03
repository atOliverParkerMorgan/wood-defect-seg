"""Step 5 summary of ~/final_run/qa/*.json (pure python, runs on the login node).

python3 qa_summary.py  ->  ~/final_run/qa_summary.json and a text table on stdout
"""
import glob
import json
import os
from pathlib import Path

HOME = Path(os.environ.get("FINAL_RUN_HOME", str(Path.home() / "final_run")))   # ~/review_fix for the 2026-10-19 run
NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect", "Ignore"]


def main():
    out = {"logs": {}, "gold": {}, "fail": []}
    for f in sorted(glob.glob(str(HOME / "qa" / "*.qa.json"))):
        q = json.load(open(f))
        name = q["name"]
        kind = "gold" if name.startswith("dub_") else "logs"
        row = {"checks": {k: q.get(k) for k in ("values_ok", "shape_ok", "affine_ok", "seg_nrrd_equal",
                                                 "seg_nrrd_affine_ok", "bark_approved", "crack_applied", "knot_applied")}}
        before, after = q.get("volume_before_cm3"), q["volume_cm3"]
        if before:
            row["volume"] = {NAMES[c]: [before[str(c)], after[str(c)]] for c in range(8)}
            row["change_pct"] = {NAMES[c]: (round(100 * (after[str(c)] - before[str(c)]) / before[str(c)], 1)
                                            if before[str(c)] > 0 else None) for c in range(8)}
            row["over_10pct"] = [n for n, p in row["change_pct"].items() if p is not None and abs(p) > 10
                                 and abs(row["volume"][n][1] - row["volume"][n][0]) > 1.0]
        else:
            row["volume"] = {NAMES[c]: after[str(c)] for c in range(8)}
        if "human" in q:
            row["human"] = q["human"]
        ins = HOME / "qa" / f"{name}.insect.json"
        if ins.exists():
            row["insect"] = {k: v for k, v in json.load(open(ins)).items() if k in ("insect_before", "insect_after",
                                                                                     "lost", "added",
                                                                                     "added_not_crack_insect_code",
                                                                                     "added_not_explained")}
        elif "insect" in q:
            row["insect"] = q["insect"]
        row["background"] = (q.get("background") or {}).get("stats")
        row["meta_wood"] = [q.get("meta_wood_consensus"), q.get("meta_wood")]
        bad = [k for k, v in row["checks"].items() if v is False and k not in ("knot_applied", "crack_applied")]
        # round 10 (2026-12-02): a QA file older than the labels it describes is stale (round 10's insect files were
        # those of the first build; the summary read them for hours). cwd: the data repo.
        lab = Path("data/annotation/cases") / name / "final" / f"{name}.nii.gz"
        if kind == "logs" and lab.exists():
            for tag, qf in (("stale_qa", Path(f)), ("stale_insect", ins)):
                if qf.exists() and qf.stat().st_mtime < lab.stat().st_mtime:
                    bad.append(tag)
        if kind == "logs" and not row["checks"].get("crack_applied"):
            bad.append("crack_not_applied")
        ins_row = row.get("insect") or {}
        unexplained = ins_row.get("added_not_explained", ins_row.get("added_not_crack_insect_code"))
        if ins_row and (ins_row.get("lost") or unexplained):
            bad.append("insect")
        if row.get("human", {}).get("not_reflected"):
            row["human_exceptions"] = len(row["human"]["not_reflected"])
        if bad:
            out["fail"].append({"name": name, "bad": bad})
        out[kind][name] = row
    (HOME / "qa_summary.json").write_text(json.dumps(out, indent=1))
    print("FAIL:", out["fail"])
    print("name".ljust(14) + "".join(n[:8].rjust(18) for n in NAMES[:7]) + "  >10%")
    for kind in ("logs", "gold"):
        for name, r in out[kind].items():
            v = r["volume"]
            cells = "".join((f"{v[n][0]:8.0f}>{v[n][1]:8.0f}" if isinstance(v[n], list) else f"{v[n]:17.0f}").rjust(18)
                            for n in NAMES[:7])
            print(name.ljust(14) + cells + "  " + ",".join(r.get("over_10pct", [])))
    tally = {}
    for r in out["logs"].values():
        for k, n in (r.get("human") or {}).get("tally", {}).items():
            tally[k] = tally.get(k, 0) + n
    print("human decisions:", tally)


if __name__ == "__main__":
    main()
