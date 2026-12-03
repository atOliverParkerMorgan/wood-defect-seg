"""The approved bark layer refined after the user's pins (review 2, 2026-10-26/27)."""
import numpy as np

from wood_seg.annotation.bark import refine
from wood_seg.annotation.bark.layer import BARK, OUTSIDE, WOOD

SP = (0.7, 0.7, 0.5)
N, NZ = 300, 12
R_LOG = 95.0
AIR, WOOD_HU, BARK_HU, BAND_HU = -1000.0, -200.0, -300.0, -480.0


def _grid():
    yy, xx = (np.mgrid[0:N, 0:N] - N / 2) * SP[0]
    return np.hypot(yy, xx), np.degrees(np.arctan2(yy, xx))


def _vol(img):
    return np.repeat(img[..., None], NZ, axis=2) + np.random.default_rng(0).normal(0, 15, (N, N, NZ)).astype(np.float32)


def _layer(r, bark_mm, no_bark=None):
    lay = np.where(r < R_LOG, WOOD, OUTSIDE).astype(np.uint8)
    b = (r >= R_LOG - bark_mm) & (r < R_LOG)
    if no_bark is not None:
        b &= ~no_bark
    lay[b] = BARK
    return np.repeat(lay[..., None], NZ, axis=2)


def test_bark_over_a_dark_band_ends_at_the_band():
    # DUB_16/36: bright bark 4 mm, a dark band 10 mm below it; the approved line sat at the bottom of the band (14 mm)
    r, th = _grid()
    img = np.full((N, N), AIR, np.float32)
    img[r < R_LOG] = WOOD_HU
    img[(r >= R_LOG - 14) & (r < R_LOG - 4)] = BAND_HU
    img[(r >= R_LOG - 4) & (r < R_LOG)] = BARK_HU
    new, st = refine.refine_layer(_vol(img), _layer(r, 14.0), 2, SP, -700.0, case="DUB_16")
    z = NZ // 2
    band = (r < R_LOG - 5.5) & (r >= R_LOG - 13)
    assert (new[..., z][band] == WOOD).mean() > 0.95
    assert (new[..., z][(r >= R_LOG - 3) & (r < R_LOG - 0.5)] == BARK).mean() > 0.95
    other, _ = refine.refine_layer(_vol(img), _layer(r, 14.0), 2, SP, -700.0, case="DUB_9")   # not a dark-band log
    assert (other[..., z][band] == BARK).mean() > 0.95


def test_a_gap_between_bark_is_filled():
    r, th = _grid()
    img = np.full((N, N), AIR, np.float32)
    img[r < R_LOG] = WOOD_HU
    gap = (th > -160) & (th < -120)
    new, st = refine.refine_layer(_vol(img), _layer(r, 5.0, no_bark=gap), 2, SP, -700.0, case="DUB_9")
    z = NZ // 2
    assert (new[..., z][gap & (r >= R_LOG - 4.0) & (r < R_LOG - 1.0)] == BARK).mean() > 0.9
    wide = (th > -170) & (th < 0)                                    # 170 degrees without bark: not a gap
    kept, _ = refine.refine_layer(_vol(img), _layer(r, 5.0, no_bark=wide), 2, SP, -700.0, case="DUB_9")
    assert (kept[..., z][(th > -120) & (th < -60) & (r >= R_LOG - 4.0) & (r < R_LOG - 1.0)] == WOOD).all()


def test_bark_on_a_sawn_face_goes():
    # DUB_28: bark along a flat cut face
    r, th = _grid()
    yy = (np.mgrid[0:N, 0:N][0] - N / 2) * SP[0]
    log = (r < R_LOG) & (yy < 70.0)
    img = np.full((N, N), AIR, np.float32)
    img[log] = WOOD_HU
    lay = np.where(log, WOOD, OUTSIDE).astype(np.uint8)
    rim = log & ~(ndi_erode(log, 7))                                  # bark 5 mm all round, the face included
    lay[rim] = BARK
    lay = np.repeat(lay[..., None], NZ, axis=2)
    new, st = refine.refine_layer(_vol(img), lay, 2, SP, -700.0, case="DUB_9")
    z = NZ // 2
    face = rim & (yy > 67) & (np.abs(th - 90) < 25)
    assert (new[..., z][face] == WOOD).mean() > 0.9
    side = rim & (np.abs(th + 90) < 30)
    assert (new[..., z][side] == BARK).mean() > 0.9


def ndi_erode(m, it):
    from scipy import ndimage as ndi
    return ndi.binary_erosion(m, iterations=it)


def test_a_bulge_of_the_line_is_flattened_and_the_ruling_caps_the_bark():
    r, th = _grid()
    img = np.full((N, N), AIR, np.float32)
    img[r < R_LOG] = WOOD_HU
    lay = _layer(r, 5.0)
    bulge = (th > 100) & (th < 106) & (r >= R_LOG - 12) & (r < R_LOG)
    lay[np.repeat(bulge[..., None], NZ, axis=2)] = BARK
    new, _ = refine.refine_layer(_vol(img), lay, 2, SP, -700.0, case="DUB_9")
    z = NZ // 2
    assert (new[..., z][bulge & (r < R_LOG - 7.5)] == WOOD).mean() > 0.9
    capped, _ = refine.refine_layer(_vol(img), _layer(r, 8.0), 2, SP, -700.0, case="DUB_9", max_bark_mm=3.0)
    assert (capped[..., z][(r < R_LOG - 4.5) & (r >= R_LOG - 7.5)] == WOOD).mean() > 0.95


def test_repo_bark_rulings_parse():
    assert refine.read_ruling("DUB_4") == 3.5 and refine.read_ruling("DUB_9") is None


def test_a_radial_line_of_wood_in_the_bark_is_smoothed_away():
    # DUB_14 (2026-10-28): "bark should rarely have small blobs or lines of healthy wood within it"
    r, th = _grid()
    img = np.full((N, N), AIR, np.float32)
    img[r < R_LOG] = WOOD_HU
    lay = _layer(r, 6.0)
    spike = (np.abs(th - 40) < 0.6) & (r >= R_LOG - 6) & (r < R_LOG - 1)   # a column one degree wide ends 5 mm early
    lay[np.repeat(spike[..., None], NZ, axis=2)] = WOOD
    new, st = refine.refine_layer(_vol(img), lay, 2, SP, -700.0, case="DUB_9")
    z = NZ // 2
    assert (new[..., z][spike] == BARK).mean() > 0.9 and st["steps"]["despike"] > 0


def test_on_a_stripe_log_the_bark_ends_at_the_stripes_outer_edge():
    # DUB_2: dark bark 6 mm, a bright stripe of wood 3 mm under it; the approved line sat at the stripe's peak (7.5 mm)
    r, th = _grid()
    img = np.full((N, N), AIR, np.float32)
    img[r < R_LOG] = WOOD_HU
    img[(r >= R_LOG - 6) & (r < R_LOG)] = -550.0
    img[(r >= R_LOG - 9) & (r < R_LOG - 6)] = 0.0
    lay = _layer(r, 7.5)
    new, st = refine.refine_layer(_vol(img), lay, 2, SP, -700.0, case="DUB_9", stripe=True)
    z = NZ // 2
    assert (new[..., z][(r >= R_LOG - 7.2) & (r < R_LOG - 6.5)] == WOOD).mean() > 0.9     # the stripe is wood
    assert (new[..., z][(r >= R_LOG - 5.5) & (r < R_LOG - 0.5)] == BARK).mean() > 0.95
    same, _ = refine.refine_layer(_vol(img), lay, 2, SP, -700.0, case="DUB_9")              # no ruling: as approved
    assert (same[..., z][(r >= R_LOG - 7.2) & (r < R_LOG - 6.5)] == BARK).mean() > 0.9


def test_the_users_drawn_wood_and_bark_move_the_line_where_they_are():
    from wood_seg.annotation.pins import BARK as P_BARK, WOOD as P_WOOD
    r, th = _grid()
    img = np.full((N, N), AIR, np.float32)
    img[r < R_LOG] = WOOD_HU
    lay = _layer(r, 8.0)
    wood_area = (th > 10) & (th < 30) & (r >= R_LOG - 12) & (r < R_LOG - 3)      # bark ends 3 mm under the surface
    bark_area = (th > 60) & (th < 80) & (r >= R_LOG - 12) & (r < R_LOG)          # bark down to 12 mm
    no_bark = (th > 120) & (th < 140) & (r >= R_LOG - 12) & (r < R_LOG + 2)      # a wood area from the air down
    hints = {z: [(P_WOOD, True, *np.nonzero(wood_area)), (P_BARK, True, *np.nonzero(bark_area)),
                 (P_WOOD, True, *np.nonzero(no_bark))] for z in range(NZ)}
    new, st = refine.refine_layer(_vol(img), lay, 2, SP, -700.0, case="DUB_9", hints=hints)
    z = NZ // 2
    mid = lambda a, b: (th > a) & (th < b)
    assert (new[..., z][mid(14, 26) & (r >= R_LOG - 7.5) & (r < R_LOG - 3.5)] == WOOD).mean() > 0.9
    assert (new[..., z][mid(14, 26) & (r >= R_LOG - 2.5) & (r < R_LOG - 0.5)] == BARK).mean() > 0.9
    assert (new[..., z][mid(64, 76) & (r >= R_LOG - 11.5) & (r < R_LOG - 8.5)] == BARK).mean() > 0.9
    assert (new[..., z][mid(124, 136) & (r < R_LOG - 1)] == WOOD).mean() > 0.95
    assert (new[..., z][mid(-160, -100) & (r >= R_LOG - 7.5) & (r < R_LOG - 0.5)] == BARK).mean() > 0.95   # elsewhere as approved
    assert st["steps"]["hint"] > 0


def test_a_wood_area_and_a_bark_area_drawn_over_each_other_meet_halfway():
    # DUB_2 frame 36: a bark area drawn after a wood area reached 3 mm into it (a slippery mouse); the user meant the
    # boundary between them, whatever the order they were drawn in
    from wood_seg.annotation.pins import BARK as P_BARK, WOOD as P_WOOD
    r, th = _grid()
    img = np.full((N, N), AIR, np.float32)
    img[r < R_LOG] = WOOD_HU
    lay = _layer(r, 2.0)
    cols = (th > 20) & (th < 40)
    wood_area = cols & (r >= R_LOG - 14) & (r < R_LOG - 5)                     # wood from 5 mm
    bark_area = cols & (r >= R_LOG - 8) & (r < R_LOG)                          # bark down to 8 mm
    for order in ([(P_WOOD, wood_area), (P_BARK, bark_area)], [(P_BARK, bark_area), (P_WOOD, wood_area)]):
        hints = {z: [(T, True, *np.nonzero(a)) for T, a in order] for z in range(NZ)}
        new, _ = refine.refine_layer(_vol(img), lay, 2, SP, -700.0, case="DUB_9", hints=hints)
        z, mid = NZ // 2, (th > 24) & (th < 36)
        assert (new[..., z][mid & (r >= R_LOG - 6.0) & (r < R_LOG - 0.5)] == BARK).mean() > 0.9
        assert (new[..., z][mid & (r >= R_LOG - 13) & (r < R_LOG - 7.0)] == WOOD).mean() > 0.9


def test_a_bark_area_never_takes_the_top_of_a_wood_area_below_it():
    from wood_seg.annotation.pins import BARK as P_BARK, WOOD as P_WOOD
    r, th = _grid()
    img = np.full((N, N), AIR, np.float32)
    img[r < R_LOG] = WOOD_HU
    lay = _layer(r, 2.0)
    cols = (th > 20) & (th < 40)
    bark_area = cols & (r >= R_LOG - 4) & (r < R_LOG)                          # bark down to 4 mm
    wood_area = cols & (r >= R_LOG - 14) & (r < R_LOG - 6)                     # wood from 6 mm: a 2 mm gap between
    hints = {z: [(P_BARK, True, *np.nonzero(bark_area)), (P_WOOD, True, *np.nonzero(wood_area))] for z in range(NZ)}
    new, _ = refine.refine_layer(_vol(img), lay, 2, SP, -700.0, case="DUB_9", hints=hints)
    z, mid = NZ // 2, (th > 24) & (th < 36)
    assert (new[..., z][mid & (r >= R_LOG - 3.5) & (r < R_LOG - 0.5)] == BARK).mean() > 0.9
    assert (new[..., z][mid & (r >= R_LOG - 13) & (r < R_LOG - 6.5)] == WOOD).mean() > 0.9


def test_a_bark_line_drawn_round_a_band_takes_the_band():
    # DUB_10 #16: a bark line along the surface and back along the band's inner edge, not closed: bark down to the
    # inner crossing, not to the middle of the two
    from wood_seg.annotation.pins import BARK as P_BARK
    r, th = _grid()
    img = np.full((N, N), AIR, np.float32)
    img[r < R_LOG] = WOOD_HU
    lay = _layer(r, 2.0)
    loop = ((th > 20) & (th < 40) & (np.abs(r - (R_LOG - 1)) < 0.4)) | ((th > 20) & (th < 40) & (np.abs(r - (R_LOG - 9)) < 0.4))
    hints = {z: [(P_BARK, False, *np.nonzero(loop))] for z in range(NZ)}
    new, _ = refine.refine_layer(_vol(img), lay, 2, SP, -700.0, case="DUB_9", hints=hints)
    z, mid = NZ // 2, (th > 24) & (th < 36)
    assert (new[..., z][mid & (r >= R_LOG - 8.6) & (r < R_LOG - 0.5)] == BARK).mean() > 0.9
    assert (new[..., z][mid & (r >= R_LOG - 14) & (r < R_LOG - 10.5)] == WOOD).mean() > 0.9


def test_where_the_bark_is_is_learned_from_the_drawings(monkeypatch):
    # DUB_4 (round 4): a partly debarked log. On one side rays run up to the surface through a darker, dried band (bare
    # wood, drawn as wood); on the other a bright plate without rays, 5 mm thick, over a 1.5 mm air gap (drawn as bark).
    # The drawings cover part of each side; the rest follows what they teach, and the plates keep their full depth.
    from wood_seg.annotation.pins import BARK as P_BARK, WOOD as P_WOOD
    monkeypatch.setattr(refine, "LEARN_GROUP", 4)
    monkeypatch.setattr(refine, "LEARN_MIN_COLS", 100)
    r, th = _grid()
    img = np.full((N, N), AIR, np.float32)
    rays = np.cos(np.radians(th) * 90) > 0.8                                   # a ray every 4 degrees
    img[r < R_LOG] = WOOD_HU + 150 * rays[r < R_LOG]
    bare, plate = th < 0, th >= 0
    img[bare & (r >= R_LOG - 5) & (r < R_LOG)] = -350 + 150 * rays[bare & (r >= R_LOG - 5) & (r < R_LOG)]
    img[plate & (r >= R_LOG - 5) & (r < R_LOG)] = -120
    img[plate & (r >= R_LOG - 6.5) & (r < R_LOG - 5)] = AIR
    lay = _layer(r, 3.5)                                                       # the old cap: 3.5 mm everywhere
    lay[(plate & (r >= R_LOG - 6.5) & (r < R_LOG - 5))[..., None].repeat(NZ, axis=2)] = OUTSIDE
    wood_area = (th > -160) & (th < -110) & (r >= R_LOG - 9) & (r < R_LOG + 1)
    bark_area = (th > 20) & (th < 70) & (r >= R_LOG - 5) & (r < R_LOG + 1)
    hints = {z: [(P_WOOD, True, *np.nonzero(wood_area)), (P_BARK, True, *np.nonzero(bark_area))] for z in range(NZ)}
    new, st = refine.refine_layer(_vol(img), lay, 2, SP, -700.0, case="DUB_9", hints=hints, learn=True)
    assert st["learn"]["used"] and st["learn"]["acc"] > 0.9
    z = NZ // 2
    undrawn_bare, undrawn_plate = (th > -70) & (th < -20), (th > 110) & (th < 160)
    assert (new[..., z][undrawn_bare & (r >= R_LOG - 3) & (r < R_LOG - 0.5)] == WOOD).mean() > 0.95
    assert (new[..., z][undrawn_plate & (r >= R_LOG - 5.0) & (r < R_LOG - 0.5)] == BARK).mean() > 0.9   # down to the gap
    assert (new[..., z][undrawn_plate & (r < R_LOG - 7.5)] == WOOD).all()
    assert st["steps"]["learned_bare"] > 0 and st["steps"]["learned_bark"] > 0
    # without the ruling the log keeps its old line
    old, _ = refine.refine_layer(_vol(img), lay, 2, SP, -700.0, case="DUB_9", hints={})
    assert (old[..., z][undrawn_bare & (r >= R_LOG - 3) & (r < R_LOG - 0.5)] == BARK).mean() > 0.9


def test_learning_needs_both_kinds_drawn():
    from wood_seg.annotation.pins import WOOD as P_WOOD
    r, th = _grid()
    img = np.full((N, N), AIR, np.float32)
    img[r < R_LOG] = WOOD_HU
    wood_area = (th > -160) & (th < -110) & (r >= R_LOG - 9) & (r < R_LOG + 1)
    hints = {z: [(P_WOOD, True, *np.nonzero(wood_area))] for z in range(NZ)}
    new, st = refine.refine_layer(_vol(img), _layer(r, 5.0), 2, SP, -700.0, case="DUB_9", hints=hints, learn=True)
    assert not st["learn"]["used"] and st["learn"]["n_bark"] == 0
    assert st["steps"]["learned_bare"] == 0
    assert refine.read_learn("DUB_4") and not refine.read_learn("DUB_9")


def test_the_deeper_ruling_moves_the_line_down_where_there_is_bark():
    # round 6 (2026-11-17): on DUB_23/24/27/28/31/34 the user's bark areas end 2.3-4.5 mm under the line, steadily
    # along each log (round6_probe.py ramp: one offset per log, held out by stretch, beats a grey-level rule)
    r, th = _grid()
    img = np.full((N, N), AIR, np.float32)
    img[r < R_LOG] = WOOD_HU
    bare = (th > 40) & (th < 160)                                     # wider than a gap (GAP_DEG)
    lay = _layer(r, 5.0, no_bark=bare)
    new, st = refine.refine_layer(_vol(img), lay, 2, SP, -700.0, case="DUB_9", deeper_mm=3.0)
    z = NZ // 2
    side = (th < 20) & (th > -120)
    assert (new[..., z][side & (r >= R_LOG - 7.5) & (r < R_LOG - 5.5)] == BARK).mean() > 0.95
    assert (new[..., z][side & (r >= R_LOG - 12) & (r < R_LOG - 8.5)] == WOOD).mean() > 0.95
    assert (new[..., z][(th > 80) & (th < 120) & (r < R_LOG - 0.5)] == WOOD).mean() > 0.95       # no bark: none added
    assert st["steps"]["deeper"] > 0


def test_repo_deeper_rulings_parse():
    assert refine.read_deeper("DUB_27") > 2.0 and refine.read_deeper("DUB_9") == 0.0


def test_a_gap_is_filled_only_where_it_looks_like_bark_and_thin_bark_on_bare_wood_goes():
    # round 6 audit: on DUB_9/20 (never drawn on) the gap step painted a 2-3 mm band over bare wood (rings to the
    # surface, both models no bark); the user drew the same band away on DUB_25/26. A pooled presence model (the
    # drawn columns of six logs) gates the gap step and clears thin bark where it is sure there is none. Here a
    # stand-in model: bark where the outer 3 mm is brighter than the wood 5-9 mm down
    r, th = _grid()
    img = np.full((N, N), AIR, np.float32)
    img[r < R_LOG] = WOOD_HU
    barky = (r >= R_LOG - 4) & (r < R_LOG)
    img[barky & ~((th > 100) & (th < 140))] = BARK_HU + 200      # bright outer layer everywhere but one gap
    gap1 = (th > 40) & (th < 80)                                  # a gap the CT says is bark
    gap2 = (th > 100) & (th < 140)                                # a gap of bare wood
    lay = _layer(r, 4.0, no_bark=gap1 | gap2)
    thin = (th > -60) & (th < -20)                                # thin bark in the layer over bare wood
    img[thin & barky] = WOOD_HU
    pooled = {"mu": [0, 0, 0, 0], "sd": [1, 1, 1, 1], "beta": [0.05, 0, 0, 0, -3.0]}
    new, st = refine.refine_layer(_vol(img), lay, 2, SP, -700.0, case="DUB_9", pooled=pooled)
    z = NZ // 2
    outer = (r >= R_LOG - 2.5) & (r < R_LOG - 0.5)
    mid = lambda a, b: (th > a) & (th < b)
    assert (new[..., z][mid(50, 70) & outer] == BARK).mean() > 0.9         # filled
    assert (new[..., z][mid(110, 130) & outer] == WOOD).mean() > 0.95      # left bare
    assert (new[..., z][mid(-50, -30) & outer] == WOOD).mean() > 0.95      # thin band on bare wood cleared
    assert (new[..., z][mid(150, 179) & outer] == BARK).mean() > 0.95      # real bark stays
    assert st["steps"]["gap_bare"] > 0 and st["steps"]["bare"] > 0


def test_where_the_models_see_bark_the_pooled_model_alone_does_not_remove_it():
    # the first full run of round 6 (DUB_10): the pooled model alone took thin smooth bark for bare wood where both
    # nnU-Net models see bark; a stretch is bare only where both say so
    r, th = _grid()
    img = np.full((N, N), AIR, np.float32)
    img[r < R_LOG] = WOOD_HU                                      # no bright outer layer: the pooled model says bare
    lay = _layer(r, 4.0, no_bark=(th > 100) & (th < 140))         # one gap
    cons = np.zeros(lay.shape, bool)
    seen = (r >= R_LOG - 4) & (r < R_LOG) & ~((th > 40) & (th < 80)) & ~((th > 120) & (th < 140))
    cons[seen] = True                                             # the models see bark but at 40-80 and 120-140
    pooled = {"mu": [0, 0, 0, 0], "sd": [1, 1, 1, 1], "beta": [0.05, 0, 0, 0, -3.0]}
    new, st = refine.refine_layer(_vol(img), lay, 2, SP, -700.0, case="DUB_9", pooled=pooled, models_bark=cons)
    z = NZ // 2
    outer = (r >= R_LOG - 2.5) & (r < R_LOG - 0.5)
    mid = lambda a, b: (th > a) & (th < b)
    assert (new[..., z][mid(-50, -30) & outer] == BARK).mean() > 0.95      # the models see it: stays
    assert (new[..., z][mid(40, 80) & outer] == WOOD).mean() > 0.95        # neither: cleared
    assert (new[..., z][mid(104, 116) & outer] == BARK).mean() > 0.9       # gap half the models see: filled
    assert (new[..., z][mid(126, 136) & outer] == WOOD).mean() > 0.95      # the other half: left


def test_a_section_split_by_a_wide_crack_keeps_its_bark_on_both_halves():
    # DUB_18 z 1278-1521 (2026-12-01, the author: "missing half of the bark"): a crack through the pith splits some
    # cross-sections in two; the approved layer, built from the largest piece only, left the other half OUTSIDE (its
    # bark became wood) and ran the bark down the split's face on the half it kept
    nz = 40
    r, th = _grid()
    yy = (np.mgrid[0:N, 0:N][0] - N / 2) * SP[0]
    img = np.full((N, N), AIR, np.float32)
    img[r < R_LOG] = WOOD_HU
    img[(r >= R_LOG - 5) & (r < R_LOG)] = BARK_HU
    ct = np.repeat(img[..., None], nz, axis=2)
    gap = np.abs(yy) < 2.5
    split = range(15, 26)
    for z in split:
        ct[..., z][gap & (r < R_LOG + 2)] = AIR
    full = np.where(r < R_LOG, WOOD, OUTSIDE).astype(np.uint8)
    full[(r >= R_LOG - 5) & (r < R_LOG)] = BARK
    lay = np.repeat(full[..., None], nz, axis=2)
    half = np.where((r < R_LOG) & (yy <= -2.5), WOOD, OUTSIDE).astype(np.uint8)
    half[(yy <= -2.5) & (r < R_LOG) & ((r >= R_LOG - 5) | (yy > -7.5))] = BARK      # bark down the split's face
    for z in split:
        lay[..., z] = half
    new, st = refine.refine_layer(ct, lay, 2, SP, -700.0, case="DUB_9")
    assert st["split"]["slices"] == len(split)
    for z in (15, 20, 25):
        sl = new[..., z]
        lower_ring = (yy > 8) & (r >= R_LOG - 4.0) & (r < R_LOG - 1.0)
        assert (sl[lower_ring] == BARK).mean() > 0.9                  # the other half has its bark
        assert (sl[(yy > 3) & (r < R_LOG - 10)] == WOOD).mean() > 0.99  # and is wood inside
        face = (np.abs(yy) >= 3) & (np.abs(yy) < 7) & (r < R_LOG - 12)
        assert (sl[face] == WOOD).mean() > 0.99                       # no bark down the split's face
        assert (sl[gap & (r < R_LOG - 12)] == OUTSIDE).all()           # the split itself stays air
    assert (new[..., 5] == lay[..., 5]).mean() > 0.999                # unsplit slices as before


def test_a_loose_bark_slab_beside_the_log_is_not_joined_as_a_split_part():
    # code review of round 9: only a split-off part of the section (big and thick) joins the layer, not a lifted slab
    r, th = _grid()
    yy = (np.mgrid[0:N, 0:N][0] - N / 2) * SP[0]
    xx = (np.mgrid[0:N, 0:N][1] - N / 2) * SP[0]
    img = np.full((N, N), AIR, np.float32)
    img[r < R_LOG] = WOOD_HU
    slab = (r >= R_LOG + 3) & (r < R_LOG + 9) & (np.abs(xx) < 60) & (yy > 0)        # 6 mm thick, about 700 mm2
    img[slab] = BARK_HU
    lay = _layer(r, 5.0)
    got = refine.split_pieces(_vol(img), lay, 2, SP[:2], -700.0)
    assert got == {}
