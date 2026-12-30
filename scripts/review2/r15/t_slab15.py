"""Synthetic check of slab15 and fix15: planted errors are found, right labels stay. PYTHONPATH=<nibabel stub if needed> python t_slab15.py"""
import numpy as np
import slab15, fix15
sp = (.6, .6, .4); X, Y = np.mgrid[:120, :120]; R = np.hypot(X - 60, Y - 60); n = 200
lab = np.zeros((120, 120, n), np.uint8); lab[R < 50] = 4; lab[R < 42] = 1; ct = np.where(lab == 4, -200, np.where(lab == 1, 0, -1000)).astype(np.int16); true = lab.copy(); sec = lambda a, b: (np.arctan2(Y - 60, X - 60) > a) & (np.arctan2(Y - 60, X - 60) < b)
bare = sec(-1.0, -.2) & (R >= 42); lab[bare] = 0; ct[bare] = -1000; true[bare] = 0                                        # a bare face along the whole log
lab[(R < 50) & (R >= 42) & sec(.2, .6), 50:58] = 1                                                                      # slit in the bark -> Bark
lab[(R < 42) & (R > 34) & sec(-.8, -.5), 90:130] = 4                                                                    # box of bark on the bare face -> Wood
lab[(R < 30) & (R > 22) & sec(1.5, 2.2), 60:80] = 4                                                                     # box inside the wood -> Wood
wave = (R < 42) & (R >= 39) & sec(-3.0, -2.0); lab[wave, 20:60] = 4; true[wave, 20:60] = 4                               # the inner edge moves: stays
lab[(R < 42) & (R > 39) & sec(-.45, -.35), 150:156] = 4                                                                 # a crumb on the bare face -> Wood
q = (R < 42) & (R > 34) & sec(-.95, -.6); lab[q, 140:165] = 4; lab[q, 178:192] = 4                                       # two false blocks: the space between them stays Wood
pl = (R > 54) & (R < 58) & sec(1.0, 1.3); ct[pl, 100:140] = -200; lab[pl, 100:140] = 1; true[pl, 100:140] = 4             # a loose plate of bark called Wood -> Bark
G = np.zeros(lab.shape, bool); new, rows = slab15.slabs(lab, ct, G, sp); bad = int((new != true).sum()); print("slab: wrong before", int((lab != true).sum()), "after", bad); assert bad < 60, [r for r in rows]
G[:] = False; G[(R < 50) & (R >= 42) & sec(.2, .6), 50:58] = True; keep, _ = slab15.slabs(lab, ct, G, sp); assert (keep[(R < 49) & (R >= 43) & sec(.25, .55), 53] == 1).all(); print("a pinned slit stays")
# mouth: Crack slabs of 5 slices in the open mouth go, the crack inside the log stays
l = true.copy(); c = (abs(Y - 60) < 3) & (X > 80); l[c & (R < 42)] = 5; l[c & (R >= 42)] = 0; q = c & (R >= 42) & (R < 50); l[q, 40:45] = 5; l[q, 60:66] = 5; m = fix15.mouth(l, np.zeros(l.shape, bool)); assert not (m[q] == 5).any() and (m[c & (R < 42)] == 5).all(); print("mouth OK")
# dome: a flat knot end is rounded and the volume stays
l = np.ones((120, 120, 120), np.uint8); l[R < 20, :60] = 2; d, r = fix15.dome(l, np.zeros(l.shape, bool), sp, [(60, 60, 59)]); a, b = int((l == 2).sum()), int((d == 2).sum()); print("dome", r, a, b); assert abs(a - b) < .02 * a and (d != l).any()
face = lambda v: max(int(((v[:, :, z] == 2) != (v[:, :, z + 1] == 2)).sum()) for z in range(119)); print("largest step", face(l), "->", face(d)); assert face(d) < .2 * face(l)
