import numpy as np

from wood_seg.analysis import sawing as sw

CELL = (2.0, 2.0)            # mm along the log, mm across


def _log(defects_on_plane: bool):
    """A round log 100 mm in radius, 120 mm long (2 mm cells); knots 8 mm across scattered on the plane x = centre."""
    nz, n = 60, 110
    c = (n - 1) / 2
    yy, xx = np.mgrid[:n, :n]
    disk = np.hypot(yy - c, xx - c) * 2.0 < 100
    C = np.where(disk, sw.WOOD, sw.OUT).astype(np.uint8)
    C = np.repeat(C[None], nz, 0)
    if defects_on_plane:
        rng = np.random.default_rng(0)
        for _ in range(14):
            z, y = rng.integers(5, nz - 5), rng.integers(int(c - 40), int(c + 40))
            C[z - 2:z + 2, y - 2:y + 2, int(c) - 2:int(c) + 2] = sw.KNOT_SOUND
    return C, np.tile([[c, c]], (nz, 1))


def test_clear_log_all_boards_are_A_at_any_rotation():
    C, ctr = _log(False)
    res = sw.simulate(C, ctr, CELL, [0, 45, 90])
    assert all(r["grades"]["A"] == len(r["boards"]) > 3 for r in res)
    v = [r["value"] for r in res]
    assert max(v) / min(v) < 1.15


def test_defects_on_one_plane_saw_best_when_the_boards_lie_along_it():
    C, ctr = _log(True)
    res = sw.simulate(C, ctr, CELL, list(range(0, 180, 15)))
    best = max(res, key=lambda r: r["value"])
    worst = min(res, key=lambda r: r["value"])
    assert abs(((best["theta"] - 90) + 90) % 180 - 90) <= 15          # boards parallel to the plane of knots
    assert best["value"] > 1.3 * worst["value"]
