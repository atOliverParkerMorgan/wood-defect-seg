"""Local overview: python ovl.py CASE labels.npy tag [shell]  -> img/ov/CASE_core<tag>.png (r12/npy CT)"""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from overview import render
R = Path(__file__).resolve().parents[1]
case, lp, tag = sys.argv[1:4]
meta = json.load(open(R / "npy" / f"{case}_meta.json"))
ct = np.load(R / "npy" / f"{case}_ct.npy", mmap_mode="r"); lab = np.asarray(np.load(lp, mmap_mode="r"))
render(case, ct, lab, meta["sp"], R / "ov", tag, shell=len(sys.argv) > 4)
