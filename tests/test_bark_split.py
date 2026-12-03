import json

import numpy as np

from wood_seg.annotation import bark_split

SP = (0.75, 0.75, 0.4)
N = 220
NZ = 30


def _log(split_bark_slices=()):
    """A round log (wood r < 90 px, bark 90..96 px) split along a row from the surface past the centre: the split is
    Crack, 3 px wide. On *split_bark_slices* a 6 px Bark band runs along the split's upper face (the DUB_18 error).
    The CT: wood -250, bark -320, air -1000, with a few air-dark earlywood pores in the band."""
    yy, xx = np.mgrid[0:N, 0:N] - N // 2
    r = np.hypot(yy, xx)
    L = np.zeros((N, N, NZ), np.uint8)
    ct = np.full((N, N, NZ), -1000.0, np.float32)
    L[r < 96] = 1
    L[(r >= 90) & (r < 96)] = bark_split.BARK
    ct[r < 90] = -250.0
    ct[(r >= 90) & (r < 96)] = -320.0
    split = (np.abs(yy) <= 1) & (xx > -40) & (r < 96)
    L[split] = bark_split.CRACK
    ct[split] = -1000.0
    band = (yy >= -7) & (yy <= -2) & (xx > -40) & (r < 90)
    for z in split_bark_slices:
        L[..., z][band] = bark_split.BARK
    pores = band & ((yy == -5) & (xx % 17 == 0))
    ct[pores] = -700.0
    return L, ct, band


def test_bark_along_a_split_becomes_wood_and_its_margin_crack():
    L, ct, band = _log(split_bark_slices=range(10, 20))
    out, st = bark_split.apply(L, ct, SP, 2)
    deep = band & (np.hypot(*np.mgrid[0:N, 0:N] - N // 2) < 70)       # well inside the outline
    for z in range(10, 20):
        o = out[..., z]
        assert (o[deep] != bark_split.BARK).all()
        row = o[-2 + N // 2, N // 2 + 30]                                 # the voxel touching the split
        assert row == bark_split.CRACK
        assert o[-6 + N // 2, N // 2 + 30] == bark_split.WOOD
    # the bark layer round the outside is untouched, and so are the slices without the error
    yy, xx = np.mgrid[0:N, 0:N] - N // 2
    ring = (np.hypot(yy, xx) >= 90) & (np.hypot(yy, xx) < 96) & (np.abs(yy) > 10)
    assert (out[..., 15][ring] == bark_split.BARK).all()
    assert (out[..., 5] == L[..., 5]).all()
    assert st["to_wood_vox"] > 0 and st["to_crack_vox"] > 0 and st["T_mm"] >= bark_split.MIN_T_MM


def test_air_dark_pores_away_from_the_split_stay_wood():
    L, ct, band = _log(split_bark_slices=range(10, 20))
    out, _ = bark_split.apply(L, ct, SP, 2)
    yy, xx = np.mgrid[0:N, 0:N] - N // 2
    pores = band & (yy == -5) & (xx % 17 == 0) & (np.hypot(yy, xx) < 70)
    assert pores.any()
    assert (out[..., 12][pores] == bark_split.WOOD).all()


def test_outside_the_scanned_range_nothing_changes():
    L, ct, _ = _log(split_bark_slices=range(0, NZ))
    out, st = bark_split.apply(L, ct, SP, 2, start=5, end=25)
    assert (out[..., :5] == L[..., :5]).all() and (out[..., 25:] == L[..., 25:]).all()
    assert (out[..., 10] != L[..., 10]).any()


def test_a_log_without_the_error_is_unchanged():
    L, ct, _ = _log()
    out, st = bark_split.apply(L, ct, SP, 2)
    assert (out == L).all() and st["slices"] is None


def test_ruling(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"logs": {"DUB_18": {"why": "x"}}}))
    assert bark_split.ruled("DUB_18", p) and not bark_split.ruled("DUB_22", p)
    assert bark_split.ruled("DUB_18") and not bark_split.ruled("DUB_22")
