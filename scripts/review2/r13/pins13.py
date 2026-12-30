"""Points of the author's pins and drawings per log, with their class -> OUT/<log>.npz p (n, 4: x y z class). Run from the data repo."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r11"))
from pins_near import pin_points, P  # noqa: E402
WORD = dict(wood=1, healthy=1, knot=2, rot=3, bark=4, crack=5, insect=6, background=0, bg=0, ignore=7)
def cls(t):
    if isinstance(t, int): return t
    return next((v for k, v in WORD.items() if k in str(t or "").lower()), None)
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); n = 0
for case in sorted(p.stem.replace(".nii", "") for p in Path("data/annotation/r12/after").glob("DUB_*.nii.gz")):
    r = [np.column_stack([np.rint(np.atleast_2d(q)).astype(int), np.full(len(q), cls(p.get("target")))]) for p in P.load(case)
         if not str(p["id"]).lower().startswith("c") and cls(p.get("target")) is not None for q in [pin_points(p)] if len(q)]
    a = np.concatenate(r) if r else np.zeros((0, 4), int); np.savez_compressed(out / f"{case}.npz", p=a); n += len(a)
print("points", n)
