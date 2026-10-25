"""Defects that touch decided as one object (review 2, 2026-10-25)."""
import numpy as np

from wood_seg.annotation import reconcile as rc

SP = (0.8, 0.8, 0.5)          # log axis = 2


def test_a_short_gallery_with_crack_tips_is_insect_and_a_long_check_is_crack():
    lab = np.ones((40, 40, 80), np.uint8)
    lab[10, 5:20, 10:14] = rc.INSECT          # a gallery, 2 mm along the log ...
    lab[10, 20:24, 10:14] = rc.CRACK          # ... whose tip the redraw called crack
    lab[30, 5:25, 10:60] = rc.CRACK           # a check, 25 mm along the log ...
    lab[30, 25:30, 30:33] = rc.INSECT         # ... with an insect piece on it
    lab[20, 5:10, 70:72] = rc.INSECT          # insect touching nothing
    out, st = rc.unify_insect_crack(lab, SP, 2)
    assert (out[10, 5:24, 10:14] == rc.INSECT).all()
    assert (out[30, 5:30, 10:60][lab[30, 5:30, 10:60] != 1] == rc.CRACK).all()
    assert (out[20, 5:10, 70:72] == rc.INSECT).all()
    assert st["objects"] == 2 and st["to_insect_vox"] == 16 and st["to_crack_vox"] == 15
