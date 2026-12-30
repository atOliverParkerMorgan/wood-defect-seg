import numpy as np
from arb15 import judge
rng = np.random.default_rng(0); n, L = 160, 96; x, y = np.mgrid[:n, :n]; r = np.hypot(x - 80, y - 80); sp = (.8, .8, .4)
true = np.zeros((n, n, L), np.uint8); true[r < 70] = 1; true[(r >= 60) & (r < 70)] = 4
ct = np.where(true == 1, 0, np.where(true == 4, -200, -1000)) + rng.normal(0, 60, true.shape); a, b = true.copy(), true.copy()
b[(r >= 60) & (r < 66) & (x > 80) & (y > 80)] = np.where(np.arange(L) > 40, 1, 4)[None]          # a: right, the present state cut the bark flat at z 40
a[(r >= 60) & (r < 66) & (x < 80) & (y < 80)] = 1                                                       # the present state is right here and must stay
b2 = (r >= 50) & (r < 60) & (x > 80) & (y < 80); b[b2] = 4                                                # false bark on wood
e = (b != true).sum(); new, t = judge(ct, a, b, sp, np.zeros((0, 4), int)); f = (new != true).sum(); print("wrong before", e, "after", f); assert f < .02 * e
flat = np.where(true == 0, -1000, 0) + rng.normal(0, 60, true.shape); new, t = judge(flat, a, b, sp, np.zeros((0, 4), int)); assert (new == b).all()   # no contrast: nothing moves
p = np.argwhere((r >= 60) & (r < 61) & (x > 80) & (y > 80)); P = np.c_[p, np.full(len(p), 70), np.full(len(p), 4)]; new, t = judge(flat, a, b, sp, P); assert (new[p[:, 0], p[:, 1], 70] == 4).all(); print("PASSED")
