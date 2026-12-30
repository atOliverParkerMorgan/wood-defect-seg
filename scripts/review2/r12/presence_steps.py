"""Round 12: z-steps in bark presence (blocks of slices where the bark is on, or off, against the slices around it).

From a shell map (overview.py: bark depth per angle every 2 slices), presence = depth > 0.5 mm, smoothed over 3 rows.
A step is a pair of rows (z, z+2) where presence flips over a run of at least MIN_DEG degrees, and each side keeps its
state for at least HOLD rows (so a crevice or a single noisy slice is not a step). Such a straight edge across many
angles at one slice is what per-frame drawing leaves; the CT of a log does not change that way.
python presence_steps.py SHELL_DIR OUT_JSON [CASE ...]
"""
import json, sys, glob
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

MIN_DEG, HOLD = 6, 6
d_in, out = Path(sys.argv[1]), Path(sys.argv[2])
cases = sys.argv[3:] or sorted(Path(p).name.split("_shell")[0] for p in glob.glob(str(d_in / "*_shell.npz")))
res = {}
for c in cases:
    d = np.load(d_in / f"{c}_shell.npz")
    zs, bd = d["zs"], d["bark_d"]
    ok = ~np.isnan(bd).any(1)
    p = np.nan_to_num(bd) > 0.5
    p = ndi.median_filter(p.astype(np.uint8), size=(3, 9), mode="nearest").astype(bool)
    steps = []
    for i in range(HOLD, len(zs) - HOLD):
        if not ok[i - HOLD:i + HOLD].all():
            continue
        before = p[i - HOLD:i].all(0) | (~p[i - HOLD:i]).all(0)
        after = p[i:i + HOLD].all(0) | (~p[i:i + HOLD]).all(0)
        flip = (p[i - 1] != p[i]) & before & after
        lab, n = ndi.label(np.concatenate([flip, flip]))  # wrap
        for k in range(1, n + 1):
            idx = np.nonzero(lab == k)[0]
            if idx.size >= MIN_DEG * 4 and idx[0] < 1440:
                a0, a1 = idx[0] / 4, (idx[-1] + 1) / 4
                on = bool(p[i, idx[0] % 1440])
                steps.append(dict(z=int(zs[i]), a=[round(a0, 1), round(a1 % 360 if a1 > 360 else a1, 1)],
                                  deg=round(idx.size / 4, 1), bark_from_z=on))
    res[c] = steps
    print(c, len(steps), [(s["z"], s["a"]) for s in steps][:8])
out.write_text(json.dumps(res, indent=1))
