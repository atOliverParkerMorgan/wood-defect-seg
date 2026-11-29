import numpy as np

from wood_seg.analysis.pith import ring_centre


def test_ring_centre_found_off_the_guess():
    rng = np.random.default_rng(1)
    n, sp = 200, (0.8, 0.8)
    yy, xx = np.mgrid[:n, :n]
    true = (96.0, 108.0)                                  # voxels
    r = np.hypot((yy - true[0]) * sp[0], (xx - true[1]) * sp[1])
    img = 60 * np.sin(2 * np.pi * r / 2.2) + rng.normal(0, 40, (n, n))
    img += 80 * (np.abs(np.arctan2(yy - true[0], xx - true[1]) - 1.0) < 0.02)   # a ray
    c, ratio = ring_centre(img, sp, (true[0] + 7, true[1] - 6))     # guess about 7 mm off
    assert c is not None
    assert np.hypot((c[0] - true[0]) * sp[0], (c[1] - true[1]) * sp[1]) < 1.0
    assert ratio > 1.5


def test_refine_line_moves_onto_the_rings():
    from wood_seg.analysis.pith import refine_line

    rng = np.random.default_rng(2)
    n, nz, sp = 160, 40, 0.8
    yy, xx = np.mgrid[:n, :n]
    ct = np.zeros((n, n, nz), np.float32)
    lab = np.zeros((n, n, nz), np.uint8)
    true = np.stack([80 + 4 * np.sin(np.arange(nz) / 10), np.full(nz, 76.0)], 1)
    for z in range(nz):
        r = np.hypot(yy - true[z, 0], xx - true[z, 1]) * sp
        ct[..., z] = 60 * np.sin(2 * np.pi * r / 2.2) + rng.normal(0, 40, (n, n))
        lab[..., z] = np.where(r < 60, 1, 0)
    voted = true + np.array([5.0, -4.0])                    # voting 5 mm off
    line, recs = refine_line(ct, lab, (sp, sp, 0.4), 2, voted, step=4)
    err = np.hypot(*((line[5:-5] - true[5:-5]) * sp).T)
    assert np.median(err) < 1.0
    assert all(r["used"] for r in recs)


def test_fallback_finds_the_pith_far_from_any_guess_and_keeps_one_stem():
    from wood_seg.analysis.pith import fallback_line

    rng = np.random.default_rng(3)
    n, nz, sp = 170, 48, 0.8
    yy, xx = np.mgrid[:n, :n]
    ct = np.zeros((n, n, nz), np.float32)
    lab = np.zeros((n, n, nz), np.uint8)
    a, b = np.array([60.0, 60.0]), np.array([110.0, 115.0])      # two stems (a fork); a is the sharper one
    for z in range(nz):
        ra = np.hypot((yy - a[0]) * sp, (xx - a[1]) * sp)
        rb = np.hypot((yy - b[0]) * sp, (xx - b[1]) * sp)
        near_a = ra < rb
        ct[..., z] = np.where(near_a, 70 * np.sin(2 * np.pi * ra / 2.2), 55 * np.sin(2 * np.pi * rb / 2.2))
        ct[..., z] += rng.normal(0, 40, (n, n))
        lab[..., z] = np.where(np.minimum(ra, rb) < 60, 1, 0)
    line, recs = fallback_line(ct, lab, (sp, sp, 0.4), 2, step=8)
    err = np.hypot(*((line[8:-8] - a) * sp).T)
    assert np.median(err) < 1.5 and err.max() < 5


def test_grid_path_stays_on_a_steady_centre_past_sharper_distractors():
    from wood_seg.analysis.pith import grid_path

    rng = np.random.default_rng(5)
    costs = []
    for k in range(30):
        C = 0.6 + 0.3 * rng.random((20, 20))
        C[10, 5 + k // 10] = 0.2                      # the pith, drifting one cell (5 mm) every 10 estimates
        if k % 3 == 0:
            C[3, 15] = 0.0                            # a sharper ring system (a knot, the other stem) 50 mm away
        costs.append(C)
    path = grid_path(costs, 5.0)
    assert [p for p in path] == [(10, 5 + k // 10) for k in range(30)]


def test_grid_path_never_jumps_further_than_allowed():
    from wood_seg.analysis.pith import grid_path

    a = np.ones((20, 20))
    a[2, 2] = 0
    b = np.ones((20, 20))
    b[17, 17] = 0                                     # 106 mm away: out of reach in one step
    path = grid_path([a, b], 5.0, max_jump_mm=15.0)
    (i0, j0), (i1, j1) = path
    assert np.hypot(i1 - i0, j1 - j0) * 5 <= 15


def test_refine_line_drops_a_short_spike_of_the_voted_line_but_keeps_a_step():
    from wood_seg.analysis.pith import refine_line

    rng = np.random.default_rng(4)
    n, nz, sp = 170, 160, 0.8
    yy, xx = np.mgrid[:n, :n]
    ct = np.zeros((n, n, nz), np.float32)
    lab = np.zeros((n, n, nz), np.uint8)
    true = np.zeros((nz, 2))
    true[:, 0], true[:, 1] = 85.0, 80.0
    true[100:, 1] = 100.0                                   # a fork: the pith steps 16 mm at slice 100
    for z in range(nz):
        r = np.hypot(yy - true[z, 0], xx - true[z, 1]) * sp
        ct[..., z] = 60 * np.sin(2 * np.pi * r / 2.2) + rng.normal(0, 40, (n, n))
        lab[..., z] = np.where(np.hypot(yy - 85, xx - 90) * sp < 64, 1, 0)
    voted = true.copy()
    voted[40:62, 0] += 40.0                                 # voting off by 32 mm over 22 slices (6 estimates)
    line, recs = refine_line(ct, lab, (sp, sp, 0.4), 2, voted, step=4)
    err = np.hypot(*((line - true) * sp).T)
    assert err[10:95].max() < 2.0
    assert err[106:150].max() < 2.0
