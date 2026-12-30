"""Keep only some added gallery pieces: python keep_add.py CASE "query" -> npy/CASE_r12.npy = lab + kept pieces as Insect"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]
case, q = sys.argv[1:3]
d = np.load(R / "npy" / f"{case}_addpieces.npz"); xyz = d["xyz"].astype(np.int64); pl = d["lab"]
df = pd.read_csv(R / "img" / f"{case}_addpieces.csv")
keep = np.zeros(int(d["n"]), bool); keep[df.query(q).id.values] = True
lab = np.load(R / "npy" / f"{case}_lab.npy")
sel = xyz[keep[pl]]
assert (lab[sel[:, 0], sel[:, 1], sel[:, 2]] == 1).all()
lab[sel[:, 0], sel[:, 1], sel[:, 2]] = 6
np.save(R / "npy" / f"{case}_r12.npy", lab)
sp = json.load(open(R / "npy" / f"{case}_meta.json"))["sp"]
print(case, "kept", int(keep.sum()), "of", len(keep), "pieces,", len(sel), "voxels", round(len(sel) * float(np.prod(sp)) / 1e3, 1), "cm3")
