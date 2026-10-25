"""Crack labels redrawn from the CT (docs/superpowers/specs/2026-10-11-crack-labels-design.md)."""
import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation.crack.darkness import air_level, darkness, local_wood, slab_mean

AIR, WOOD = -1000.0, -200.0


def _block(n=40):
    """Air volume with a wood block in the middle (1 mm voxels, log axis 2)."""
    ct = np.full((n, n, n), AIR, np.float32)
    ct[5:35, 5:35, :] = WOOD
    material = ct > (AIR + WOOD) / 2
    return ct, material


def test_darkness_is_air_fraction():
    d = darkness(np.array([-600.0, -200.0, -1000.0]), np.full(3, WOOD), AIR)
    assert np.allclose(d, [0.5, 0.0, 1.0])


def test_local_wood_ignores_crack_and_dark_band():
    ct, material = _block()
    ct[5:35, 5:21, :] = -450.0                    # a dried band, 16 mm wide
    ct[20, 5:35, :] = -900.0                      # a crack plane through both
    w = local_wood(ct, material, (1.0, 1.0, 1.0), 2, AIR)
    assert abs(w[20, 28, 20] - WOOD) < 0.05 * abs(WOOD)          # at the crack, outside the band
    assert abs(w[12, 13, 20] - (-450.0)) < 0.10 * 450.0          # inside the band


def test_darkness_on_uint8_ct():
    ct, material = _block()
    ct[20, 10:30, :] = -600.0
    scale = lambda v: np.round((v - AIR) * 180.0 / (WOOD - AIR)).astype(np.uint8)
    d_hu = darkness(ct, local_wood(ct, material, (1, 1, 1), 2, air_level(ct, ~material)), air_level(ct, ~material))
    c8 = scale(ct)
    a8 = air_level(c8, ~material)
    d_u8 = darkness(c8, local_wood(c8, material, (1, 1, 1), 2, a8), a8)
    assert np.allclose(d_u8[material], d_hu[material], atol=0.02)
    assert abs(d_u8[20, 20, 20] - 0.5) < 0.02


def test_slab_mean_averages_along_the_log():
    v = np.zeros((2, 2, 5), np.float32)
    v[..., 2] = 3.0
    assert np.allclose(slab_mean(v, 2, 3)[0, 0], [0, 1, 1, 1, 0])


def test_centre_line_marks_the_darkest_line_of_a_band():
    from wood_seg.annotation.crack.redraw import centre_line

    d = np.zeros((20, 20, 3), np.float32)
    d[10, 3:17, :] = 0.3
    d[9, 3:17, :] = d[11, 3:17, :] = 0.2                # partial volume either side
    seeds = np.zeros(d.shape, bool)
    seeds[8:13, 3:17, :] = True
    c = centre_line(d, seeds, 2, (0.77, 0.77, 0.4), 0.15)
    assert np.flatnonzero(c[:, 10, 1]).tolist() == [10]


def test_centre_line_ignores_flat_and_below_threshold():
    from wood_seg.annotation.crack.redraw import centre_line

    seeds = np.zeros((20, 20, 3), bool)
    seeds[8:13, 3:17, :] = True
    assert not centre_line(np.full((20, 20, 3), 0.3, np.float32), seeds, 2, (0.77, 0.77, 0.4), 0.15).any()
    d = np.zeros((20, 20, 3), np.float32)
    d[10, 3:17, :] = 0.1
    assert not centre_line(d, seeds, 2, (0.77, 0.77, 0.4), 0.15).any()


SP = (0.77, 0.77, 0.4)


def _log(n_slices=80, size=100, radius=40):
    """A round log of wood in air, log axis 2."""
    yy, xx = np.mgrid[:size, :size]
    disc = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 <= radius ** 2
    ct = np.where(disc[..., None], WOOD, AIR).astype(np.float32) * np.ones((1, 1, n_slices), np.float32)
    return ct


def _dark(frac):
    return WOOD + frac * (AIR - WOOD)


def _run(ct, seeds, **kw):
    from wood_seg.annotation.crack.redraw import Params, envelope_and_material, redraw

    env, mat, _, _ = envelope_and_material(ct, 2, SP)
    return redraw(ct, seeds, env, mat, SP, 2, AIR, Params(**kw))


def test_redraw_thin_crack_is_three_voxels_wide():
    ct = _log()
    ct[50, 55:85, :] = _dark(0.3)                       # a sub-voxel radial crack
    seeds = np.zeros(ct.shape, bool)
    seeds[49:54, 55:85, :] = True                       # a CVAT-style band, off-centre by one voxel
    core, crack = _run(ct, seeds)
    for z in (0, 40, 79):
        assert np.flatnonzero(crack[:, 70, z]).tolist() == [49, 50, 51]
    assert np.flatnonzero(core[:, 70, 40]).tolist() == [50]


def test_redraw_wide_crack_is_gap_plus_margin():
    ct = _log()
    ct[49:53, 55:80, :] = AIR                           # a 4-voxel gap inside the log
    seeds = np.zeros(ct.shape, bool)
    seeds[50, 60:75, :] = True
    _, crack = _run(ct, seeds)
    assert np.flatnonzero(crack[:, 70, 40]).tolist() == [48, 49, 50, 51, 52, 53]


def test_redraw_drops_seed_on_grey_wood():
    ct = _log()
    seeds = np.zeros(ct.shape, bool)
    seeds[49:54, 55:85, :] = True
    core, crack = _run(ct, seeds)
    assert not core.any() and not crack.any()


def test_min_along_drops_short_and_exempts_volume_ends():
    ct = _log()
    ct[50, 55:85, 30:45] = _dark(0.3)                   # 6 mm along the log, in the middle
    ct[30, 55:85, 0:15] = _dark(0.3)                    # 6 mm, touching the first slice
    seeds = (ct < _dark(0.2)) & (ct > AIR + 1)
    _, crack = _run(ct, seeds)
    assert not crack[50].any()
    assert crack[30, 70, 5]


def test_redraw_grows_gap_along_log_within_corridor():
    ct = _log()
    ct[50:52, 55:85, :] = AIR                           # an open crack, 2 voxels wide, along the whole log
    seeds = np.zeros(ct.shape, bool)
    seeds[50:52, 55:85, 30:41] = True
    _, crack = _run(ct, seeds)
    zs = np.flatnonzero(crack[50, 70, :])
    assert zs.min() == 5 and zs.max() == 65


def test_thin_line_does_not_extend_beyond_seeds():
    ct = _log()
    ct[50, 55:85, :] = _dark(0.3)                       # a thin crack along the whole log
    seeds = np.zeros(ct.shape, bool)
    seeds[49:52, 55:85, 20:51] = True                   # 12 mm along the log
    _, crack = _run(ct, seeds)
    zs = np.flatnonzero(crack[50, 70, :])
    assert zs.min() == 20 and zs.max() == 50


def test_oblique_rings_crossing_a_crack_are_not_added():
    ct = _log()
    yy, xx = np.mgrid[:100, :100]
    rings = ((yy + xx) % 5 == 0) & (np.abs(yy - 50) <= 6) & (xx >= 55) & (xx < 85)
    ct[rings] = _dark(0.25)                             # earlywood lines crossing at 45 degrees
    ct[50, 55:85, :] = _dark(0.3)
    seeds = np.zeros(ct.shape, bool)
    seeds[48:53, 55:85, :] = True
    _, crack = _run(ct, seeds)
    for col in (60, 64, 67, 70, 75):
        assert np.flatnonzero(crack[:, col, 40]).tolist() == [49, 50, 51], col


def test_redraw_ignores_air_outside_envelope():
    ct = _log()
    ct[:, :, 70] = AIR                                  # a slice with no log (scan end)
    ct[50, 55:85, :70] = _dark(0.3)
    seeds = np.zeros(ct.shape, bool)
    seeds[2:6, 2:6, :] = True                           # in the air outside the log
    seeds[50, 55:85, 40:80] = True
    _, crack = _run(ct, seeds)
    assert not crack[:10, :10, :].any()
    assert not crack[:, :, 70].any()
    assert crack[50, 70, 65]



def test_ring_lines_crossing_a_crack_are_not_added():
    ct = _log()
    for c in range(56, 85, 4):                          # earlywood rings crossing the crack
        ct[30:70, c, :] = _dark(0.25)
    ct[50, 55:85, :] = _dark(0.3)                       # the crack
    seeds = np.zeros(ct.shape, bool)
    seeds[48:53, 55:85, :] = True
    _, crack = _run(ct, seeds)
    for col in (60, 64, 70):
        assert np.flatnonzero(crack[:, col, 40]).tolist() == [49, 50, 51], col


def test_parallel_ring_beside_a_ring_shake_is_not_added():
    ct = _log()
    ct[50, 55:85, :] = _dark(0.3)                       # a thin ring shake
    ct[53, 55:85, :] = _dark(0.25)                      # the next earlywood band, 2.3 mm away
    ct[51:53, 70:72, :] = _dark(0.2)                    # noise joining the two
    seeds = np.zeros(ct.shape, bool)
    seeds[49:52, 55:85, :] = True
    _, crack = _run(ct, seeds)
    assert np.flatnonzero(crack[:, 70, 40]).tolist() == [49, 50, 51]


def _labels_layer(ct, bark_ring=None):
    """Wood labels in the log, background outside; layer WOOD on material, BARK on an outer ring if given."""
    from wood_seg.annotation.bark.layer import BARK, OUTSIDE, WOOD

    material = ct > (AIR + WOOD) / 2
    labels = np.where(material, 1, 0).astype(np.uint8)
    layer = np.where(material, WOOD, OUTSIDE).astype(np.uint8)
    if bark_ring is not None:
        layer[bark_ring & material] = BARK
    return labels, layer


def test_transverse_network_goes_to_insect():
    from wood_seg.annotation.crack.rules import CODE_CRACK, CODE_INSECT, crack_case

    ct = _log()
    ct[50, 25:75, 38:42] = _dark(0.6)                   # a branched network in 4 slices, 38 mm across
    ct[50:70, 60, 38:42] = _dark(0.6)
    labels, layer = _labels_layer(ct)
    net = np.zeros(ct.shape, bool)
    net[50, 25:75, 38:42] = net[50:70, 60, 38:42] = True
    labels[net] = 5
    codes, stats = crack_case(ct, labels, layer, SP, 2)
    assert (codes[net] == CODE_INSECT).all()
    assert not (codes == CODE_CRACK).any()
    assert stats["transverse_vox"] > 0


def test_a_piece_of_a_crack_that_runs_on_along_the_log_is_not_a_transverse_network():
    from wood_seg.annotation.crack.rules import transverse

    shape, sp = (100, 100, 80), (0.8, 0.8, 0.4)
    core = np.zeros(shape, bool)
    seeds = np.zeros(shape, bool)
    # a cross-shaped piece 2 slices thick (a network in the cross-section) cut out of a crack that runs along the log
    core[10:50, 30, 20:22] = core[30, 10:50, 20:22] = True
    seeds[10:50, 30, 0:60] = seeds[30, 10:50, 0:60] = True
    # the same shape confined to its two slices: a gallery network
    core[55:95, 75, 70:72] = core[75, 55:95, 70:72] = True
    seeds[55:95, 75, 70:72] = seeds[75, 55:95, 70:72] = True
    without = transverse(core, sp, 2)
    assert without[30, 30, 20] and without[75, 75, 70]                  # the old rule takes both
    out = transverse(core, sp, 2, seeds=seeds)
    assert not out[30, 30, 20] and out[75, 75, 70]
    out, cont = transverse(core, sp, 2, seeds=seeds, continued=True)
    assert cont[30, 30, 20] and not cont[75, 75, 70]


def test_pith_core_dropped_but_attached_check_kept():
    from wood_seg.annotation.crack.rules import CODE_CRACK, crack_case

    ct = _log()
    ct[48:52, 48:52, :] = _dark(0.6)                    # the pith: a 3 mm tube along the log axis
    labels, layer = _labels_layer(ct)
    labels[48:52, 48:52, :] = 5
    codes, _ = crack_case(ct, labels, layer, SP, 2)
    assert not (codes == CODE_CRACK).any()
    ct[50, 52:85, :] = _dark(0.3)                       # a heart check opening from it
    labels[50, 52:85, :] = 5
    codes, _ = crack_case(ct, labels, layer, SP, 2)
    assert codes[50, 70, 40] == CODE_CRACK and codes[50, 50, 40] == CODE_CRACK


def test_under_bark_gap_is_background_mouth_is_crack():
    from wood_seg.annotation.crack.rules import CODE_BACKGROUND, CODE_CRACK, crack_case

    ct = _log()
    yy, xx = np.mgrid[:100, :100]
    r = np.hypot(yy - 50, xx - 50)
    th = np.degrees(np.arctan2(yy - 50, xx - 50))
    ring = ((r >= 34) & (r <= 40))[..., None] * np.ones((1, 1, ct.shape[2]), bool)
    sheet2 = (r >= 32) & (r < 34) & (np.abs(th - 90) <= 30)          # air sheet just under the bark
    wedge2 = (np.abs(yy - 50) <= 0) & (xx < 50) & (r >= 20) & (r <= 40)   # radial check open to the surface
    sheet = sheet2[..., None] * np.ones((1, 1, ct.shape[2]), bool)
    wedge = wedge2[..., None] * np.ones((1, 1, ct.shape[2]), bool)
    ct[sheet] = AIR
    ct[wedge] = AIR
    labels, layer = _labels_layer(ct, ring)
    labels[sheet | wedge] = 5
    codes, _ = crack_case(ct, labels, layer, SP, 2)
    assert (codes[sheet] == CODE_BACKGROUND).all()
    assert codes[50, 25, 40] == CODE_CRACK                            # in the wood
    assert codes[50, 12, 40] == CODE_CRACK                            # the mouth, through the bark


def test_apply_codes_protects_rot_insect():
    from wood_seg.annotation.crack.rules import apply_codes

    out = apply_codes(np.array([1, 3, 6, 5, 5, 2], np.uint8), np.array([1, 1, 1, 4, 3, 1], np.uint8))
    assert out.tolist() == [5, 3, 6, 1, 0, 5]


def test_scores_identical_masks():
    from wood_seg.annotation.crack.metrics import scores, summarize

    m = np.zeros((40, 40, 20), bool)
    m[19:22, 5:35, :] = True
    s = summarize([scores(m, m, SP, 2)])
    assert s["dice"] == 1.0 and s["nsd1"] == 1.0 and s["cldice"] == 1.0


def test_scores_one_voxel_shift():
    from wood_seg.annotation.crack.metrics import scores, summarize

    g = np.zeros((40, 40, 20), bool)
    g[19:22, 5:35, :] = True
    p = np.roll(g, 1, axis=0)
    s = summarize([scores(p, g, SP, 2)])
    assert s["nsd1"] == 1.0 and s["dice"] < 0.8


def test_under_bark_gap_with_rims_and_junction():
    from wood_seg.annotation.crack.rules import CODE_CRACK, crack_case

    ct = _log()
    yy, xx = np.mgrid[:100, :100]
    r = np.hypot(yy - 50, xx - 50)
    th = np.degrees(np.arctan2(yy - 50, xx - 50))
    ring = ((r >= 34) & (r <= 40))[..., None] * np.ones((1, 1, ct.shape[2]), bool)
    arc = np.abs(th - 90) <= 35
    core2 = (r >= 32.5) & (r < 33.5) & arc                          # air under a lifting bark plate
    rim2 = ((r >= 31.5) & (r < 32.5) | (r >= 33.5) & (r < 34.5)) & arc   # its partial-volume edges
    radial2 = (np.abs(xx - 50) <= 0) & (yy > 50) & (r >= 15) & (r < 33)    # a radial crack joining it
    for m, v in ((rim2, _dark(0.6)), (core2, AIR), (radial2, _dark(0.6))):
        ct[m] = v
    labels, layer = _labels_layer(ct, ring)
    gap3 = (core2 | rim2)[..., None] * np.ones((1, 1, ct.shape[2]), bool)
    labels[gap3] = 5
    labels[radial2] = 5
    codes, _ = crack_case(ct, labels, layer, SP, 2)
    assert not (codes[gap3] == CODE_CRACK).any()
    assert codes[75, 50, 40] == CODE_CRACK                            # the radial crack, away from the bark


def test_gap_mouth_through_bark_is_background_check_mouth_is_crack():
    from wood_seg.annotation.crack.rules import CODE_CRACK, crack_case

    ct = _log()
    yy, xx = np.mgrid[:100, :100]
    r = np.hypot(yy - 50, xx - 50)
    th = np.degrees(np.arctan2(yy - 50, xx - 50))
    ring = ((r >= 34) & (r <= 40))[..., None] * np.ones((1, 1, ct.shape[2]), bool)
    sheet2 = (r >= 32.5) & (r < 33.5) & (np.abs(th - 90) <= 35)       # air under a lifting bark plate
    mouth2 = (np.abs(th - 125) <= 2) & (r >= 32.5) & (r <= 41)          # where it opens to the outside
    check2 = (np.abs(yy - 50) <= 0) & (xx < 50) & (r >= 15) & (r <= 41)  # a radial check open to the surface
    for m in (sheet2, mouth2, check2):
        ct[m] = AIR
    labels, layer = _labels_layer(ct, ring)
    for m in (sheet2, mouth2, check2):
        labels[m] = 5
    codes, _ = crack_case(ct, labels, layer, SP, 2)
    mouth = mouth2[..., None] * np.ones((1, 1, ct.shape[2]), bool)
    assert not (codes[mouth] == CODE_CRACK).any()
    assert codes[50, 12, 40] == CODE_CRACK and codes[50, 25, 40] == CODE_CRACK


def test_misses_finds_an_unlabelled_open_crack_not_rings():
    from wood_seg.annotation.crack.candidates import misses
    from wood_seg.annotation.crack.darkness import air_level
    from wood_seg.annotation.crack.redraw import envelope_and_material

    ct = _log()
    yy, xx = np.mgrid[:100, :100]
    r = np.hypot(yy - 32, xx - 50)                       # rings around an off-centre pith
    rings = (np.round(r) % 4 < 2) & (np.hypot(yy - 50, xx - 50) < 38) & (r > 3)
    ct[rings] = _dark(0.4)
    ct[50, 55:85, :] = _dark(0.9)                        # a labelled crack
    ct[20:45, 49:51, 20:60] = AIR                        # an unlabelled open crack, 16 mm along the log
    ct[60:62, 30:34, :] = AIR                            # a dark tube along the log: not a crack (3 mm across)
    ct[62:76, 58:74, 10:70] = AIR                        # a cavity, 11 x 12 mm: not a crack (rot work)
    ct = ndi.gaussian_filter(ct, (0.7, 0.7, 0))           # the scanner's blur
    labels, layer = _labels_layer(ct)
    labels[48:53, 55:85, :] = 5
    env, mat, centre, _ = envelope_and_material(ct, 2, SP)
    cand, rows = misses(ct, labels, layer, env, mat, SP, 2, air_level(ct, ~env), centre)
    assert len(rows) == 1
    c = rows[0]["c"]
    assert 20 <= c[0] <= 45 and abs(c[1] - 49.5) <= 1 and 20 <= c[2] <= 60
    assert cand[30, 50, 40] == 1 and not cand[:, :, :15].any()


def test_misses_drops_bark_gaps_near_the_surface_and_pockets():
    from wood_seg.annotation.crack.candidates import misses
    from wood_seg.annotation.crack.darkness import air_level
    from wood_seg.annotation.crack.redraw import envelope_and_material

    ct = _log()
    yy, xx = np.mgrid[:100, :100]
    r = np.hypot(yy - 50, xx - 50)
    th = np.degrees(np.arctan2(yy - 50, xx - 50))
    ct[(r >= 35) & (r < 37) & (np.abs(th + 90) <= 25)] = AIR      # a gap under a bark plate the layer does not know
    ct[20:45, 49:51, 20:60] = AIR                                 # an open radial crack
    tube = (((yy - 70) ** 2 + (xx - 35) ** 2) * 0.77 ** 2 <= 2.6 ** 2)[..., None] & (np.arange(80) >= 20)[None, None, :] \
        & (np.arange(80) < 60)[None, None, :]
    ct[tube] = AIR                                                # a pocket 5 mm across, 16 mm along: not a sheet
    for z in range(10, 70):                                       # a gallery 2.3 mm across drifting along the log
        ct[60:63, 55 + (z - 10) // 4:58 + (z - 10) // 4, z] = AIR
    labels, layer = _labels_layer(ct)
    env, mat, centre, _ = envelope_and_material(ct, 2, SP)
    cand, rows = misses(ct, labels, layer, env, mat, SP, 2, air_level(ct, ~env), centre)
    assert len(rows) == 1 and 20 <= rows[0]["c"][0] <= 45


def test_keep_crack_exempts_a_component_from_the_transverse_rule():
    from wood_seg.annotation.crack.rules import CODE_CRACK, CODE_INSECT, crack_case

    ct = _log()
    ct[50, 25:75, 38:42] = _dark(0.6)
    labels, layer = _labels_layer(ct)
    net = np.zeros(ct.shape, bool)
    net[50, 25:75, 38:42] = True
    labels[net] = 5
    codes, _ = crack_case(ct, labels, layer, SP, 2, keep_crack=net)
    assert not (codes[net] == CODE_INSECT).any()


def test_keep_crack_component_stays_crack_though_short_along_the_log():
    from wood_seg.annotation.crack.rules import CODE_CRACK, crack_case

    ct = _log()
    ct[50, 25:75, 38:42] = _dark(0.6)                   # 1.6 mm along the log: the size rules would drop it
    labels, layer = _labels_layer(ct)
    net = np.zeros(ct.shape, bool)
    net[50, 25:75, 38:42] = True
    labels[net] = 5
    codes, _ = crack_case(ct, labels, layer, SP, 2, keep_crack=net)
    assert (codes[net] == CODE_CRACK).all()


def test_relabel_the_redraw_drops_goes_back_to_insect():
    from wood_seg.annotation.crack.rules import CODE_BACKGROUND, CODE_CRACK, CODE_INSECT, CODE_WOOD, crack_case, reverse_dropped

    ct = _log()
    ct[50, 40:55, 38:42] = _dark(0.6)                   # 11.6 mm across (not transverse), 1.6 mm along (dropped)
    ct[30, 40:55, 10:70] = _dark(0.6)                   # a crack 24 mm along the log
    labels, layer = _labels_layer(ct)
    small, long_ = np.zeros(ct.shape, bool), np.zeros(ct.shape, bool)
    small[50, 40:55, 38:42] = True
    long_[30, 40:55, 10:70] = True
    labels[small | long_] = 5
    codes, _ = crack_case(ct, labels, layer, SP, 2)
    assert np.isin(codes[small], (CODE_WOOD, CODE_BACKGROUND)).all()       # dropped: air and margin, no defect
    out = reverse_dropped(codes, [small, long_])
    assert (out[small] == CODE_INSECT).all()
    assert (out[long_] == CODE_CRACK).all()
    assert np.array_equal(out[~small], codes[~small])


def test_a_section_split_by_a_wide_crack_keeps_the_crack():
    # review 2 (2026-10-25), DUB_13 and DUB_18: a crack splits the cross-section in two; the smaller half fell outside
    # the per-slice envelope (largest piece) and the bark layer's fragment rule made it bark, so the crack between the
    # halves was coded Background
    from wood_seg.annotation.bark.layer import BARK
    from wood_seg.annotation.crack.rules import CODE_CRACK, crack_case

    ct = _log(n_slices=60, size=110, radius=50)
    gap = np.zeros(ct.shape, bool)
    gap[37:41, :, :] = True                                        # a 3 mm split, 13 voxels above the centre
    ct[gap & (ct > AIR)] = AIR
    labels, layer = _labels_layer(ct)
    upper = (layer[:37] != 0)
    layer[:37][upper] = BARK                                       # the fragment rule took the smaller half as bark
    labels[gap & ndi.binary_dilation(ct > AIR, iterations=3)] = 5
    codes, _ = crack_case(ct, labels, layer, SP, 2)
    assert codes[38, 55, 30] == CODE_CRACK and codes[38, 25, 30] == CODE_CRACK
