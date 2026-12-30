"""Round 11: crack pieces confined to a few millimetres along the log are insect galleries cut across
(reconcile.galleries_cut_across)."""
import numpy as np

from wood_seg.annotation import reconcile

Z = (0.8, 0.8, 0.4)          # 0.4 mm slices: 8 mm along the log = 20 slices


def log(nz=200):
    L = np.zeros((60, 60, nz), np.uint8)
    yy, xx = np.mgrid[:60, :60]
    disc = (xx - 30) ** 2 + (yy - 30) ** 2 <= 26 ** 2
    L[disc] = 1
    ring = disc & ((xx - 30) ** 2 + (yy - 30) ** 2 > 23 ** 2)
    L[ring] = 4
    return L


def test_short_isolated_piece_becomes_insect():
    L = log()
    L[20:30, 30, 100:104] = 5                       # a 10-voxel tangential line over 4 slices (1.6 mm)
    out, st = reconcile.galleries_cut_across(L, Z)
    assert (out[20:30, 30, 100:104] == 6).all()
    assert st["pieces"] == 1


def test_long_crack_stays():
    L = log()
    L[20:30, 30, 60:140] = 5                        # 32 mm along the log: a check
    out, st = reconcile.galleries_cut_across(L, Z)
    assert (out == 5).sum() == (L == 5).sum() and st["pieces"] == 0


def test_piece_continued_along_the_log_stays():
    L = log()
    L[20:30, 30, 100:104] = 5
    L[21:29, 30, 115:140] = 5                       # the same crack again 4.4 mm further on (the redraw cut it)
    out, _ = reconcile.galleries_cut_across(L, Z)
    assert (out[20:30, 30, 100:104] == 5).all()


def test_piece_touching_bark_or_background_stays():
    L = log()
    L[5:12, 30, 100:104] = 5                        # reaches the bark ring (rows 4-6 at column 30)
    out, _ = reconcile.galleries_cut_across(L, Z)
    assert (out[7:12, 30, 100:104] == 5).all()


def test_piece_near_the_log_end_stays():
    L = log()
    L[20:30, 30, 10:14] = 5                         # 4 mm from the first slice (< CUT_END_MM)
    out, _ = reconcile.galleries_cut_across(L, Z)
    assert (out[20:30, 30, 10:14] == 5).all()


def test_pinned_or_author_crack_stays():
    L = log()
    L[20:30, 30, 100:104] = 5
    keep = np.zeros(L.shape, bool)
    keep[25, 30, 101] = True
    out, _ = reconcile.galleries_cut_across(L, Z, keep=keep)
    assert (out[20:30, 30, 100:104] == 5).all()
    out, _ = reconcile.galleries_cut_across(L, Z, spare=keep)
    assert (out[20:30, 30, 100:104] == 5).all()


def test_too_long_piece_stays():
    L = log()
    L[20:30, 30, 100:125] = 5                       # 10 mm along the log
    out, _ = reconcile.galleries_cut_across(L, Z)
    assert (out == 5).sum() == (L == 5).sum()


def test_with_ct_open_piece_is_insect_and_airless_piece_is_wood():
    L = log()
    L[20:30, 30, 100:104] = 5                       # open: air in it
    L[20:30, 40, 150:154] = 5                       # no air: an earlywood ring the redraw followed
    ct = np.full(L.shape, -200.0, np.float32)
    ct[22:28, 30, 101:103] = -950.0
    ct[20:30, 40, 150:154] = -450.0                 # darker than wood, not air
    out, st = reconcile.galleries_cut_across(L, Z, ct=ct, thr=-600.0)
    assert (out[20:30, 30, 100:104] == 6).all()
    assert (out[20:30, 40, 150:154] == 1).all()
    assert st["pieces"] == 1 and st["ring_pieces"] == 1


def test_piece_touching_knot_or_rot_stays():
    L = log()
    L[20:30, 30, 100:104] = 5
    L[20:30, 31, 100:104] = 2                       # a knot beside it
    L[20:30, 50, 150:154] = 5
    L[20:30, 51, 150:154] = 3                       # rot beside it
    out, st = reconcile.galleries_cut_across(L, Z)
    assert (out == 5).sum() == (L == 5).sum() and st["pieces"] == 0


def test_airless_piece_touching_insect_is_insect():
    L = log()
    L[20:30, 30, 100:104] = 5
    L[30:36, 30, 100:104] = 6                       # the gallery it ends
    ct = np.full(L.shape, -200.0, np.float32)
    out, st = reconcile.galleries_cut_across(L, Z, ct=ct, thr=-600.0)
    assert (out[20:30, 30, 100:104] == 6).all() and st["ring_pieces"] == 0


def test_piece_near_rot_stays():
    L = log()
    L[20:30, 30, 100:104] = 5
    L[20:30, 34, 100:104] = 3                       # rot 2 mm away (0.5 mm voxels)
    out, st = reconcile.galleries_cut_across(L, Z)
    assert (out == 5).sum() == (L == 5).sum() and st["pieces"] == 0
