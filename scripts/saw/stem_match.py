"""Sections cut from one stem (src/wood_seg/analysis/stem_match.py) from the end faces of scripts/saw/end_faces.py.
Light, runs anywhere.

    python stem_match.py FACES_DIR OUT_DIR [OFFSET]

Every face (case, end a or b; of gold parts, the first part's a and the last part's b; the cross-section OFFSET of
0, 1, 2 = 0, 2, 4 mm in) against every face of another log. Writes OUT_DIR/pairs.csv (all pairs) and OUT_DIR/best.csv (each face's best partner by outline, the runner-up's
rms, whether the choice is mutual).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from wood_seg.analysis import stem_match as sm


def main(faces: Path, out: Path, k: int = 0) -> list:
    F = {}
    for p in sorted(faces.glob("*.npz")):
        if "_part" in p.stem:                       # gold parts are crops of one scan: only the scan's own ends
            n = sorted(q.stem for q in faces.glob(p.stem.split("_part")[0] + "_part*.npz"))
            ends = [e for e, keep in (("a", p.stem == n[0]), ("b", p.stem == n[-1])) if keep]
        else:
            ends = ["a", "b"]
        d = np.load(p)
        for end in ends:
            F[(p.stem, end)] = sm.face_features(d[f"lab_{end}"][k], d[f"pith_{end}"][k], d["sp"])
    keys = sorted(F)
    rows = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a[0].split("_part")[0] == b[0].split("_part")[0]:      # one log, or parts cropped from one scan
                continue
            rows.append({"face1": f"{a[0]}:{a[1]}", "face2": f"{b[0]}:{b[1]}", **sm.compare(F[a], F[b])})
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pairs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        by.setdefault(r["face1"], []).append((r["outline_rms_mm"], r["face2"], r))
        by.setdefault(r["face2"], []).append((r["outline_rms_mm"], r["face1"], r))
    best = {f: sorted(v, key=lambda t: t[0]) for f, v in by.items()}
    brows = []
    for f, v in sorted(best.items()):
        rms, g, r = v[0]
        brows.append({"face": f, "partner": g, "mutual": best[g][0][1] == f, "outline_rms_mm": rms,
                      "runner_up_rms_mm": v[1][0], "margin": round(v[1][0] / max(rms, 1e-6), 2),
                      **{k_: r[k_] for k_ in ("outline_corr", "radius_diff_mm", "pith_mm", "knot_corr", "crack_corr",
                                               "mirror", "shift_deg")}})
    with open(out / "best.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(brows[0]))
        w.writeheader()
        w.writerows(brows)
    return brows


if __name__ == "__main__":
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    for r in main(Path(sys.argv[1]), Path(sys.argv[2]), k):
        if r["mutual"]:
            print(r)
