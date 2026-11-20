import json

import numpy as np

from wood_seg.annotation import rot_zone

SP = (0.75, 0.75, 0.4)
N = 200


def _disc_log():
    """A cross-section: wood r < 90 px, bark 90 <= r < 96, air outside; repeated over 3 slices along axis 2."""
    yy, xx = np.mgrid[0:N, 0:N] - N // 2
    r = np.hypot(yy, xx)
    L = np.zeros((N, N), np.uint8)
    L[r < 90] = 1
    L[(r >= 90) & (r < 96)] = rot_zone.BARK
    return L, r


def _network(L, cx, cy, size=24):
    """Short fissures along and across a grid, 1 px wide, 4 px apart, broken every few pixels: cubical checks."""
    for k in range(0, size, 4):
        for j in range(0, size, 6):
            L[cx + k, cy + j:cy + j + 4] = rot_zone.CRACK
            L[cx + j:cx + j + 4, cy + k] = rot_zone.CRACK
    return L


def _vol(L):
    return np.repeat(L[..., None], 3, axis=2)


def test_a_network_of_short_fissures_in_the_heartwood_becomes_rot():
    L, _ = _disc_log()
    L = _network(L, 90, 90)
    out, st = rot_zone.apply(_vol(L), SP, 2)
    was = L == rot_zone.CRACK
    assert (out[..., 1][was] == rot_zone.ROT).mean() > 0.9 and st["rot_zone_vox"] > 0


def test_a_long_wide_shake_and_a_thin_check_stay_crack():
    L, r = _disc_log()
    L[60:140, 98:103] = rot_zone.CRACK          # a straight open shake, 3.75 mm wide, 60 mm long
    L[30:32, 40:90] = rot_zone.CRACK            # a thin check, 1.5 mm wide
    out, st = rot_zone.apply(_vol(L), SP, 2)
    assert st["rot_zone_vox"] == 0
    assert (out[..., 1][L == rot_zone.CRACK] == rot_zone.CRACK).all()


def test_a_shake_through_a_network_stays_crack_where_it_is_the_shake():
    L, _ = _disc_log()
    L = _network(L, 90, 90)
    L[40:160, 120:125] = rot_zone.CRACK         # a 90 mm open shake beside the network, touching it
    out, _ = rot_zone.apply(_vol(L), SP, 2)
    assert (out[..., 1][40:160, 121:124] == rot_zone.CRACK).all()
    assert (out[..., 1][90:110, 90:110][L[90:110, 90:110] == rot_zone.CRACK] == rot_zone.ROT).mean() > 0.9


def test_fissures_near_the_bark_stay_crack():
    L, _ = _disc_log()
    L = _network(L, 100 - 5, 100 + 80, size=10)     # 0.8-7.5 mm from the bark
    was = L == rot_zone.CRACK
    out, _ = rot_zone.apply(_vol(L), SP, 2)
    assert (out[..., 1][was] == rot_zone.CRACK).mean() > 0.9


def test_only_ruled_logs(tmp_path):
    p = tmp_path / "rot_zone.json"
    p.write_text(json.dumps({"logs": {"DUB_36": {"why": "x"}}}))
    assert rot_zone.ruled("DUB_36", p) and not rot_zone.ruled("DUB_28", p)
    assert not rot_zone.ruled("DUB_36", tmp_path / "none.json")


def test_a_long_curved_shake_lying_diagonally_stays_crack():
    # review of 2026-11-20: the extent was the bounding box's longer side, so a curved shake lying across the diagonal
    # (an arc of 130 degrees, 77 mm end to end, not straight enough for the straightness test) read 58 mm
    L, _ = _disc_log()
    yy, xx = np.mgrid[0:N, 0:N]
    t = np.degrees(np.arctan2(yy - 40, xx - 40))
    arc = (np.abs(np.hypot(xx - 40, yy - 40) - 55) <= 3) & (t >= -20) & (t <= 110)
    L[arc] = rot_zone.CRACK                                             # 5 mm wide
    long_ = rot_zone._long_cracks(L, SP[:2])
    assert long_[arc].mean() > 0.9
