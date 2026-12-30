import numpy as np
from stripe15 import pieces
rng = np.random.default_rng(0); n, L = 160, 90; x, y = np.mgrid[:n, :n]; r = np.hypot(x - 80, y - 80)
true = np.zeros((n, n, L), np.uint8); true[r < 72] = 1; true[(r >= 64) & (r < 72) & ((x < 110) | (y < 60))] = 4          # one sector is bare wood
ct = np.where(true == 1, 0, np.where(true == 4, -230, -1000)) + rng.normal(0, 70, true.shape); lab = true.copy(); lab[(r >= 58) & (r < 72)] = 4       # bark drawn too deep, and on the bare face
m, g = pieces(ct, lab, np.zeros((0, 4), int)); new = np.where(m, 1, lab); a, b = (lab != true).sum(), (new != true).sum(); lost = ((true == 4) & (new == 1)).sum(); print(g, "wrong before", a, "after", b, "real bark lost", lost); assert b < .25 * a and lost < .03 * (true == 4).sum()
p = np.argwhere((r >= 59) & (r < 61) & (x < 60)); m, _ = pieces(ct, lab, np.c_[p, np.full(len(p), 40), np.full(len(p), 4)]); assert not m[p[:, 0], p[:, 1], 40].any()
m, _ = pieces(np.where(true == 0, -1000, 0) + rng.normal(0, 70, true.shape), lab, np.zeros((0, 4), int)); assert not m.any()
st = ct.copy(); k = (r >= 66) & (r < 72) & (x < 60) & (abs(y - 80) < 12); st[k] = 700; m, _ = pieces(st, true, np.zeros((0, 4), int)); print('stone', m.sum()); assert m.sum() < 50; print("PASSED")
