"""Geometry of the parts of split knots (spot_eval2 output): per pair of parts of one knot, the overlap of their radial
ranges and their separation across the axis (azimuth arc and z). Run in a job: python split_geometry.py SPLIT_DIR."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from pith_check import pith_choice  # noqa: E402
from sapwood_feasibility import paths  # noqa: E402

from wood_seg.analysis.knots import _frame  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402

if __name__ == "__main__":
    d = Path(sys.argv[1])
    ev = json.loads((d / "spot_eval2.json").read_text())
    out = []
    for case in sorted({r["case"] for r in ev if len(r["parts"]) > 1}):
        V = volumes.load(d / f"{case}.nii.gz").data
        L = volumes.load(paths(case)[0], np.uint8)
        axis = volumes.infer_log_axis(L.data.shape, L.zooms)
        p = np.load(pith_choice(case, Path.home() / "val" / "pith2")["npz"])["line"].astype(float)
        for r in ev:
            if r["case"] != case or len(r["parts"]) < 2:
                continue
            geo = {}
            for i in r["parts"]:
                idx = np.argwhere(V == i)
                rr, th, z = _frame(V.shape, axis, p, L.zooms, idx)
                geo[i] = {"n": len(idx), "r": np.percentile(rr, [10, 90]).tolist(), "rmed": float(np.median(rr)),
                          "az": float(np.degrees(np.arctan2(np.sin(th).mean(), np.cos(th).mean()))),
                          "z": float(np.median(z))}
            pairs = []
            for a in r["parts"]:
                for b in r["parts"]:
                    if b <= a:
                        continue
                    ga, gb = geo[a], geo[b]
                    ov = min(ga["r"][1], gb["r"][1]) - max(ga["r"][0], gb["r"][0])
                    short = min(ga["r"][1] - ga["r"][0], gb["r"][1] - gb["r"][0])
                    daz = abs((ga["az"] - gb["az"] + 180) % 360 - 180)
                    arc = np.radians(daz) * (ga["rmed"] + gb["rmed"]) / 2
                    pairs.append({"a": a, "b": b, "r_overlap": round(ov / max(short, 1e-6), 2), "daz": round(daz, 1),
                                  "arc_mm": round(float(arc), 1), "dz_mm": round(abs(ga["z"] - gb["z"]), 1),
                                  "vol": [ga["n"], gb["n"]]})
            out.append({"id": r["id"], "case": case, "knot": r["knot"], "pairs": pairs})
            print(r["id"], pairs, flush=True)
    (d / "split_geometry.json").write_text(json.dumps(out, indent=1))
