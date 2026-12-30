"""Before | after of the round-13 fixes at chosen places. python fixview.py OUT.png FIXDIR STEPS CASE:z:x:y[:k] ...
STEPS comma list applied in order for "after". Columns: plane y=const CT, before, after; section CT, before, after."""
import os, sys
from pathlib import Path
import nibabel as nib, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent)); from steps_view import load_ct, pan, LAB
def after(case, lab, d, steps):
    new = lab.copy(); n = 0
    for s in steps:
        f = Path(d) / s / f"{case}.npz"
        if f.exists():
            e = np.load(f); i = (e["x"], e["y"], e["z"]); ok = new[i] == e["was"]; new[tuple(v[ok] for v in i)] = e["to"][ok]; n += int((~ok).sum())
    return new, n
if __name__ == "__main__":
    out, d, steps, items = sys.argv[1], sys.argv[2], sys.argv[3].split(","), [a.split(":") for a in sys.argv[4:]]
    h, dz = int(os.environ.get("HALF", 60)), int(os.environ.get("DZ", 90)); c0 = None
    fig, axs = plt.subplots(len(items), 6, figsize=(19, 3.3 * len(items)), squeeze=False)
    for r, a in zip(axs, items):
        case, z, x, y = a[0], *map(int, a[1:4]); win = (-350, 350) if len(a) > 4 else (-1000, 200)
        if case != c0:
            c0 = case; ct = load_ct(case); lab = np.asarray(nib.load(str(LAB / f"{case}.nii.gz")).dataobj).astype(np.uint8)
            new, stale = after(case, lab, d, steps); print(case, "changed", int((new != lab).sum()), "stale", stale)
        zz, wx, wy = slice(max(z - dz, 0), z + dz), slice(max(x - h, 0), x + h), slice(max(y - h, 0), y + h); mk = z - zz.start + .5
        horiz = len(a) > 5 and a[5] == "x"
        P = (lambda v: v[x, wy, zz]) if horiz else (lambda v: v[wx, y, zz])
        for j, (l, t) in enumerate(((None, f"{case} {'x=%d' % x if horiz else 'y=%d' % y} z{zz.start}+"), (lab, "before"), (new, "after"))):
            pan(r[j], P(ct), None if l is None else P(l), win, 1.85, t, mk)
            pan(r[j + 3], ct[wx, wy, z + 2], None if l is None else l[wx, wy, z + 2], win, 1, f"section z{z + 2} {t if j else ''}")
    fig.tight_layout(); fig.savefig(out, dpi=58)
