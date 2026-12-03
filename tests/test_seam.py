import json

import numpy as np

from wood_seg.annotation import seam

SP = (0.8, 0.8, 0.8)


def _log(gap_wide_from=None):
    """A log along axis 2: wood r < 30, a thin air seam 30 <= r < 31.5 (1.2 mm), bark 31.5 <= r < 36, air outside.
    From angle *gap_wide_from* (radians) on, the bark has lifted: a 4 mm gap."""
    n, nz = 90, 6
    yy, xx = np.mgrid[0:n, 0:n] - 45
    r = np.hypot(yy, xx)
    t = np.arctan2(yy, xx)
    L = np.zeros((n, n), np.uint8)
    L[r < 30] = seam.WOOD
    L[(r >= 31.5) & (r < 36)] = seam.BARK
    if gap_wide_from is not None:
        lift = t >= gap_wide_from
        L[lift & (r >= 30) & (r < 35)] = seam.BACKGROUND
        L[lift & (r >= 35) & (r < 39)] = seam.BARK
    return np.repeat(L[..., None], nz, axis=2), r, t


def test_the_thin_seam_between_bark_and_wood_takes_the_ruled_class():
    lab, r, t = _log()
    out, st = seam.apply(lab, SP, 2, 6)
    ring = (r >= 30.2) & (r < 31.3)
    assert (out[..., 3][ring] == 6).all() and st["seam_vox"] > 0
    assert (out[..., 3][r >= 37] == seam.BACKGROUND).all()        # the air outside stays air
    assert (out[..., 3][r < 29] == seam.WOOD).all()


def test_a_wide_gap_under_lifting_bark_stays_air():
    lab, r, t = _log(gap_wide_from=1.0)
    out, _ = seam.apply(lab, SP, 2, 5)
    mid = (t >= 1.3) & (r >= 31.5) & (r < 33.5)                   # the middle of the 4 mm gap
    assert (out[..., 2][mid] == seam.BACKGROUND).all()
    thin = (t <= -1.0) & (r >= 30.2) & (r < 31.3)
    assert (out[..., 2][thin] == 5).all()


def test_rulings_name_the_class_per_log(tmp_path):
    p = tmp_path / "seam.json"
    p.write_text(json.dumps({"logs": {"DUB_17": {"class": "Insect damage"}, "DUB_30": {"class": "Crack"}}}))
    assert seam.read_ruling("DUB_17", p) == 6 and seam.read_ruling("DUB_30", p) == 5
    assert seam.read_ruling("DUB_10", p) is None and seam.read_ruling("DUB_17", tmp_path / "none.json") is None


def test_air_in_an_outer_bark_furrow_thin_over_the_wood_stays_air():
    """Bark sits right on the wood (no seam); a furrow cuts in from the outside down to 0.8 mm above the wood."""
    n, nz = 90, 4
    yy, xx = np.mgrid[0:n, 0:n] - 45
    r, t = np.hypot(yy, xx), np.arctan2(yy, xx)
    L = np.zeros((n, n), np.uint8)
    L[r < 30] = seam.WOOD
    L[(r >= 30) & (r < 36)] = seam.BARK
    furrow = (np.abs(t) < 0.2) & (r >= 31.0) & (r < 36)
    L[furrow] = seam.BACKGROUND
    lab = np.repeat(L[..., None], nz, axis=2)
    out, st = seam.apply(lab, SP, 2, 6)
    assert (out[..., 1][furrow] == seam.BACKGROUND).all() and st["seam_vox"] == 0


def test_a_bark_speck_on_the_wood_surface_makes_no_seam():
    n, nz = 90, 4
    yy, xx = np.mgrid[0:n, 0:n] - 45
    r = np.hypot(yy, xx)
    L = np.zeros((n, n), np.uint8)
    L[r < 30] = seam.WOOD
    L[44:46, 76:78] = seam.BARK                                    # 4 px = 2.6 mm2, 1 px off the wood at x=75
    lab = np.repeat(L[..., None], nz, axis=2)
    _, st = seam.apply(lab, SP, 2, 5)
    assert st["seam_vox"] == 0


def test_single_specks_of_seam_air_stay_air_a_continuous_seam_is_labelled():
    # round 9 (2026-12-01): on the seam logs the rule left about 6,500 pieces under 5 mm3 per log (DUB_16/17/18/22;
    # DUB_21 2,600 as Crack): partial-volume specks of air along the boundary, not a seam
    n, nz = 90, 12
    yy, xx = np.mgrid[0:n, 0:n] - 45
    r = np.hypot(yy, xx)
    L = np.zeros((n, n), np.uint8)
    L[r < 30.2] = seam.WOOD
    L[(r >= 30.2) & (r < 36)] = seam.BARK
    lab = np.repeat(L[..., None], nz, axis=2)
    lab[(r >= 30) & (r < 31.3) & (yy < -20)] = seam.BACKGROUND          # a real seam on one side, every slice
    speck = (r >= 30) & (r < 31.3) & (np.abs(xx) <= 1) & (yy > 0)            # a short arc on one slice, other side
    lab[..., 5][speck] = seam.BACKGROUND
    out, st = seam.apply(lab, SP, 2, 6)
    assert (out[..., 3][(r >= 30.4) & (r < 31.1) & (yy < -22) & (np.abs(xx) < 15)] == 6).mean() > 0.85
    assert (out[..., 5][speck] == seam.BACKGROUND).all()
    assert st["speck_vox"] >= 1
