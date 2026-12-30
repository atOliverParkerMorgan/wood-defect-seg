"""Bark-depth steps between neighbouring sampled slices, from the overview's shell maps (ov/<case>_shell.npz).

A step is a slice where the bark depth changes at many angles at once (a block drawn on some frames only).
Usage: python bark_steps.py OV_DIR [CASE ...] -> prints the steps and writes OV_DIR/bark_steps.json
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

ov = Path(sys.argv[1])
cases = sys.argv[2:] or sorted(p.name[:-10] for p in ov.glob("*_shell.npz"))
out = {}
for c in cases:
    d = np.load(ov / f"{c}_shell.npz")
    zs, b = d["zs"], d["bark_d"].astype(float)
    b = np.nan_to_num(b)
    rows = np.nonzero((b > 0).mean(1) > 0.05)[0]
    if len(rows) < 10:
        continue
    lo, hi = rows[0] + 12, rows[-1] - 12          # skip ~5 mm of the scan ends
    diff = np.abs(np.diff(np.minimum(b, 15), axis=0))  # (n-1, angles), mm
    big = diff > 2.0                              # a column whose depth moves > 2 mm in one step (0.8 mm along z)
    frac = big.mean(1)
    med = ndi.median_filter(frac, 21)
    steps = []
    for i in range(lo, hi):
        if frac[i] >= 0.04 and frac[i] >= 4 * max(med[i], 0.005):
            a = np.nonzero(big[i])[0] / 4.0
            # main angular run of the changed columns
            lab, n = ndi.label(ndi.binary_closing(big[i], np.ones(9)))
            sizes = ndi.sum(np.ones_like(lab), lab, range(1, n + 1))
            k = int(np.argmax(sizes)) + 1
            run = np.nonzero(lab == k)[0] / 4.0
            gain = float(((b[i + 1] - b[i]) > 2)[big[i]].mean())
            steps.append(dict(z=int(zs[i]), frac=round(float(frac[i]), 3), local=round(float(med[i]), 3),
                              angles=[float(run[0]), float(run[-1])], deg_changed=round(len(a) / 4.0, 1),
                              deeper_after=round(gain, 2)))
    out[c] = steps
    print(c, len(steps), [(s["z"], s["frac"], s["angles"]) for s in steps[:8]])
(ov / "bark_steps.json").write_text(json.dumps(out, indent=1))
