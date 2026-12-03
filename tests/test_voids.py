"""Air inside the log takes the class of the defect it belongs to (annotation.voids, 2026-10-19)."""
import numpy as np

from wood_seg.annotation import voids as vd

SP = (0.8, 0.8, 0.4)               # log axis = 2
N, NZ = 80, 60
AIR, TISSUE, THR = -1000.0, -300.0, -600.0


def _log():
    """CT of a square log of tissue filling the inside mask but a 4-voxel border of air, labelled Healthy wood."""
    ct = np.full((N, N, NZ), AIR, np.float32)
    lab = np.zeros((N, N, NZ), np.uint8)
    inside = np.zeros((N, N, NZ), bool)
    inside[4:-4, 4:-4] = True
    ct[inside] = TISSUE
    lab[inside] = vd.WOOD
    return ct, lab, inside


def _void(ct, lab, sl):
    ct[sl] = AIR
    lab[sl] = vd.BACKGROUND


# ---- classify -------------------------------------------------------------------------------------------------
def test_classify_by_shell():
    W, K, R, B, C, I = vd.WOOD, vd.KNOT, vd.ROT, vd.BARK, vd.CRACK, vd.INSECT
    assert vd.classify({W: 70}, outside=30, thick_mm=0) == ("outside", vd.BACKGROUND)
    assert vd.classify({W: 70, B: 30}, outside=0, thick_mm=0) == ("under_bark", vd.BACKGROUND)
    assert vd.classify({W: 90, I: 10}, outside=0, thick_mm=0) == ("insect", vd.INSECT)
    assert vd.classify({W: 980, I: 20}, outside=0, thick_mm=0) == ("insect", vd.INSECT)   # 2 %: a gallery's end
    assert vd.classify({W: 99, I: 1}, outside=0, thick_mm=0) == ("walled", vd.BACKGROUND)  # one stray voxel
    assert vd.classify({W: 80, I: 6, C: 14}, outside=0, thick_mm=0) == ("crack", vd.CRACK)  # more crack than insect
    assert vd.classify({W: 25, K: 60, R: 15}, outside=0, thick_mm=0) == ("rot", vd.ROT)      # inside a decayed knot
    assert vd.classify({W: 45, R: 55}, outside=0, thick_mm=0) == ("rot", vd.ROT)             # enclosed in rot
    assert vd.classify({W: 70, R: 25, C: 5}, outside=0, thick_mm=0) == ("crack", vd.CRACK)   # a crack touching rot
    assert vd.classify({W: 75, R: 25}, outside=0, thick_mm=0) == ("walled", vd.BACKGROUND)
    assert vd.classify({W: 30, K: 70}, outside=0, thick_mm=4.0) == ("hollow_knot", vd.ROT)
    assert vd.classify({W: 30, K: 70}, outside=0, thick_mm=2.0) == ("knot", vd.KNOT)
    assert vd.classify({W: 90, C: 10}, outside=0, thick_mm=0) == ("crack", vd.CRACK)
    assert vd.classify({W: 98, C: 2}, outside=0, thick_mm=0) == ("walled", vd.BACKGROUND)
    assert vd.classify({W: 95}, outside=5, thick_mm=0) == ("walled", vd.BACKGROUND)  # a little outside is not a mouth


# ---- apply ----------------------------------------------------------------------------------------------------
def test_gallery_middle_becomes_insect():
    ct, lab, inside = _log()
    _void(ct, lab, (slice(30, 33), slice(30, 33), slice(10, 40)))
    lab[30:33, 30:33, 40:44] = vd.INSECT          # the models' insect at the end of the tunnel
    ct[30:33, 30:33, 40:44] = AIR
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[30:33, 30:33, 10:40] == vd.INSECT).all()
    assert st["insect"] == 3 * 3 * 30
    assert (out[29, 30:33, 10:40] == vd.WOOD).all() and (out[33, 30:33, 10:40] == vd.WOOD).all()  # no rim: not a hole


def test_crack_air_becomes_crack_and_rot_in_knot_becomes_rot():
    ct, lab, inside = _log()
    _void(ct, lab, (slice(20, 28), slice(30, 32), slice(5, 50)))        # wide crack air between crack margins
    lab[20:28, 29, 5:50] = vd.CRACK
    lab[20:28, 32, 5:50] = vd.CRACK
    lab[45:60, 45:60, 20:35] = vd.KNOT                                    # a knot with a hollow centre and some rot
    lab[50:55, 50:55, 25:30] = vd.ROT
    _void(ct, lab, (slice(51, 54), slice(51, 54), slice(26, 29)))
    out, _ = vd.apply(lab, ct, inside, SP, THR)
    assert (out[20:28, 30:32, 5:50] == vd.CRACK).all()
    assert (out[51:54, 51:54, 26:29] == vd.ROT).all()


def test_hollow_knot_centre_rot_when_thick_knot_when_thin():
    ct, lab, inside = _log()
    lab[10:30, 10:30, 10:40] = vd.KNOT
    _void(ct, lab, (slice(15, 22), slice(15, 22), slice(15, 30)))       # 5.6 mm across
    lab[40:60, 40:60, 10:40] = vd.KNOT
    _void(ct, lab, (slice(50, 52), slice(50, 52), slice(20, 30)))       # 1.6 mm across
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[15:22, 15:22, 15:30] == vd.ROT).all()
    assert (out[50:52, 50:52, 20:30] == vd.KNOT).all()
    assert st["hollow_knot"] and st["knot"]


def test_gap_open_to_the_outside_stays():
    ct, lab, inside = _log()
    _void(ct, lab, (slice(4, 10), slice(30, 34), slice(5, 50)))         # a notch from the outside
    lab[10, 30:34, 5:50] = vd.CRACK
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[4:10, 30:34, 5:50] == vd.BACKGROUND).all()
    assert st["outside"] == 6 * 4 * 45


def test_a_walled_cavity_is_a_pocket_and_speckle_becomes_tissue():
    ct, lab, inside = _log()
    _void(ct, lab, (slice(30, 40), slice(30, 40), slice(20, 30)))       # a clear cavity with sound walls
    lab[60, 60, 30] = vd.BACKGROUND                                       # a speck: low-density tissue, not air
    ct[60, 60, 30] = -650.0
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[31:39, 31:39, 21:29] == vd.INSECT).all()                 # round 5: a pocket in the wood
    assert out[60, 60, 30] == vd.WOOD
    assert st["speckle_to_wood"] == 1                                     # clear air (the cavity's corners) stays


def test_speckle_on_the_bark_side_stays_background():
    ct, lab, inside = _log()
    layer = np.ones(lab.shape, np.uint8)
    layer[4:10] = 2                                                       # bark layer code
    lab[4:10] = vd.BARK
    lab[7, 40, 30] = vd.BACKGROUND
    ct[7, 40, 30] = -650.0
    _void(ct, lab, (slice(10, 12), slice(20, 60), slice(10, 50)))        # a clear gap under lifting bark
    lab[20, 40, 30] = vd.BACKGROUND                                       # a speck in the wood
    ct[20, 40, 30] = -650.0
    out, st = vd.apply(lab, ct, inside, SP, THR, layer=layer)
    assert out[7, 40, 30] == vd.BACKGROUND and out[20, 40, 30] == vd.WOOD     # bark side stays, wood side is wood
    assert (out[10:12, 21:59, 11:49] == vd.BACKGROUND).all()             # the gap's air stays
    assert st["under_bark"] >= 2 * 40 * 40


def test_ruling_decayed_region_covers_the_walls():
    ct, lab, inside = _log()
    for x in range(30, 50, 3):                                            # a lattice of voids, 1-voxel walls
        for y in range(30, 50, 3):
            _void(ct, lab, (slice(x, x + 2), slice(y, y + 2), slice(10, 50)))
    _void(ct, lab, (slice(30, 50), slice(30, 50), slice(9, 10)))         # a floor joins them into one void
    out0, _ = vd.apply(lab, ct, inside, SP, THR)
    assert (out0[32, 32, 30] == vd.WOOD) and (out0[30, 30, 30] == vd.INSECT)      # round 5: a pocket
    out, st = vd.apply(lab, ct, inside, SP, THR, rulings=[{"point": [30, 30, 30], "to": "rot", "region": "decayed"}])
    assert out[30, 30, 30] == vd.ROT and out[32, 32, 30] == vd.ROT        # void and wall
    assert out[60, 60, 30] == vd.WOOD                                      # sound wood elsewhere
    assert st["rulings"][0]["voxels"] > 0


def test_ruling_point_off_by_a_voxel_still_finds_the_void():
    ct, lab, inside = _log()
    _void(ct, lab, (slice(30, 40), slice(30, 40), slice(20, 30)))
    out, st = vd.apply(lab, ct, inside, SP, THR, rulings=[{"point": [29, 29, 19], "to": "rot"}])
    assert (out[30:40, 30:40, 20:30] == vd.ROT).all()
    assert st["rulings"][0]["component"] > 0


def test_nothing_outside_the_log_or_off_background_changes():
    ct, lab, inside = _log()
    lab[20:30, 20:30, 20:30] = vd.KNOT
    out, _ = vd.apply(lab, ct, inside, SP, THR)
    assert (out == lab).all()


def test_crack_touching_a_sheet_along_the_surface_does_not_make_it_crack():
    ct, lab, inside = _log()
    _void(ct, lab, (slice(6, 8), slice(20, 60), slice(5, 55)))           # gap 2 mm under the surface, along it
    lab[8, 20:40, 5:55] = vd.CRACK                                        # crack labels along part of it
    _void(ct, lab, (slice(40, 42), slice(20, 60), slice(5, 55)))         # the same sheet 30 mm deep
    lab[42, 20:40, 5:55] = vd.CRACK
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[6:8, 20:60, 5:55] == vd.BACKGROUND).all()
    assert (out[40:42, 20:60, 5:55] == vd.CRACK).all()
    assert st["near_surface"] == 2 * 40 * 50


def test_a_deep_air_sheet_is_crack_even_where_it_touches_insect():
    ct, lab, inside = _log()
    _void(ct, lab, (slice(30, 31), slice(15, 65), slice(5, 55)))         # a check: 0.8 mm thin, 40 x 20 mm
    lab[31, 40:42, 20:24] = vd.INSECT                                     # an insect slab the transverse rule left
    _void(ct, lab, (slice(50, 53), slice(50, 53), slice(5, 55)))         # a gallery along the grain, insect at its end
    lab[50:53, 50:53, 55:58] = vd.INSECT
    ct[50:53, 50:53, 55:58] = AIR
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[30, 15:65, 5:55] == vd.CRACK).all() and st["sheet"] == 50 * 50
    assert (out[50:53, 50:53, 5:55] == vd.INSECT).all()


# ---- review 2 (2026-10-27): holes are insect, radial crack mouths at the surface are crack -------------------------
def test_a_small_hole_is_insect_with_its_rim_a_long_gap_under_the_bark_is_not():
    ct, lab, inside = _log()
    _void(ct, lab, (slice(30, 33), slice(30, 33), slice(20, 26)))          # 2.4 x 2.4 x 2.4 mm: an insect hole
    lab[4:10, 4:-4] = vd.BARK                                                # bark along one side
    _void(ct, lab, (slice(10, 11), slice(10, 70), slice(20, 30)))          # a 48 mm gap along it, under the bark
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[30:33, 30:33, 20:26] == vd.INSECT).all() and out[29, 31, 22] == vd.INSECT   # its rim too
    assert (out[10, 20:60, 22:28] == vd.BACKGROUND).all()
    assert st["hole"] > 0


def test_a_crack_mouth_across_the_surface_is_crack_a_sheet_along_it_is_not():
    ct, lab, inside = _log()
    lab[38:42, 10:40, 10:50] = vd.CRACK                                      # a radial crack from deep inside ...
    _void(ct, lab, (slice(39, 41), slice(4, 10), slice(10, 50)))           # ... its open mouth at the surface
    out, _ = vd.apply(lab, ct, inside, SP, THR)
    assert (out[39:41, 5:10, 12:48] == vd.CRACK).all()
    ct2, lab2, inside2 = _log()
    lab2[20:60, 10:12, 10:50] = vd.CRACK                                     # a crack along the surface ...
    _void(ct2, lab2, (slice(20, 60), slice(6, 8), slice(10, 50)))          # ... and the sheet of air beside it
    out2, _ = vd.apply(lab2, ct2, inside2, SP, THR)
    assert (out2[22:58, 6:8, 12:48] == vd.BACKGROUND).all()


def test_dim_tissue_around_a_hole_is_tissue_and_the_hole_is_a_pocket():
    # DUB_16 (2026-10-28): a band of dim tissue below the air threshold, labelled Background, joins a hole into one
    # walled component; the band is wood, the hole's air stays, and the noise in the band does not keep air in it
    ct, lab, inside = _log()
    band = (slice(20, 60), slice(10, 16), slice(10, 50))
    ct[band] = -760.0 + np.random.default_rng(1).normal(0, 40, (40, 6, 40)).astype(np.float32)
    lab[band] = vd.BACKGROUND
    _void(ct, lab, (slice(38, 41), slice(14, 17), slice(25, 30)))          # a 2.4 mm hole at the band's edge
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[38:41, 14:17, 25:30] == vd.INSECT).all()                 # round 5: the air left is a pocket
    assert (out[21:35, 10:16, 12:48] == vd.WOOD).mean() > 0.97
    assert (out[45:59, 10:16, 12:48] == vd.WOOD).mean() > 0.97
    assert st["split_tissue"] > 0


# ---- round 5 (2026-11-14): closed pockets in the wood are a defect; cambium galleries are insect --------------------
def test_a_closed_pocket_in_sound_wood_is_insect():
    ct, lab, inside = _log()
    _void(ct, lab, (slice(30, 40), slice(30, 40), slice(20, 30)))          # 8 x 8 x 4 mm, sound walls: not a hole
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[30:40, 30:40, 20:30] == vd.INSECT).all()
    assert st["pocket_insect"] == 10 * 10 * 10


def test_a_long_thin_pocket_is_crack():
    ct, lab, inside = _log()
    _void(ct, lab, (slice(30, 32), slice(30, 43), slice(20, 30)))          # 1.6 x 10.4 mm in-plane, 4 mm along
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[30:32, 30:43, 20:30] == vd.CRACK).all()
    assert st["pocket_crack"] == 2 * 13 * 10


def test_a_pocket_in_rot_is_rot():
    ct, lab, inside = _log()
    lab[26:44, 26:44, 16:34] = vd.ROT
    _void(ct, lab, (slice(30, 40), slice(30, 40), slice(20, 30)))
    out, _ = vd.apply(lab, ct, inside, SP, THR)
    assert (out[30:40, 30:40, 20:30] == vd.ROT).all()


def test_a_huge_walled_air_stays_background():
    ct, lab, inside = _log()
    _void(ct, lab, (slice(15, 60), slice(15, 60), slice(5, 55)))           # 25.9 cm3: the outside, not a pocket
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[16:59, 16:59, 6:54] == vd.BACKGROUND).all()
    assert st["walled"] == 45 * 45 * 50


def test_the_gap_under_lifting_bark_stays_background_but_a_short_gallery_at_the_cambium_is_insect():
    ct, lab, inside = _log()
    lab[4:10, 4:-4] = vd.BARK                                                # the bark layer along one side
    _void(ct, lab, (slice(10, 12), slice(15, 55), slice(10, 50)))          # a gap: 32 mm across, 16 mm along
    _void(ct, lab, (slice(10, 12), slice(62, 68), slice(5, 55)))           # a gallery: 4.8 mm across, 20 mm along
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[10:12, 16:54, 11:49] == vd.BACKGROUND).all()
    assert (out[10:12, 62:68, 5:55] == vd.INSECT).all()
    assert st["gallery"] == 2 * 6 * 50


def test_air_cut_by_the_end_of_the_scan_or_the_ignored_slices_is_not_a_pocket():
    # the review of round 5: a gold part is a crop along a log, and the scan ends are label 7; air running into
    # either is not known to be closed
    ct, lab, inside = _log()
    _void(ct, lab, (slice(30, 40), slice(30, 40), slice(50, 60)))          # runs into the last slice
    _void(ct, lab, (slice(30, 40), slice(30, 40), slice(2, 14)))           # touches the ignored first slices
    lab[..., :2][inside[..., :2]] = 7
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[31:39, 31:39, 51:60] == vd.BACKGROUND).all()
    assert (out[31:39, 31:39, 3:13] == vd.BACKGROUND).all()
    assert st.get("pocket_insect", 0) == 0


def test_a_big_pocket_is_reported_as_decided_in_step_4():
    # deferred minor of round 5: stats["big"] said to=0 (Background) for a pocket that step 4 makes Insect
    ct, lab, inside = _log()
    _void(ct, lab, (slice(20, 36), slice(20, 36), slice(10, 26)))          # 12.8 x 12.8 x 6.4 mm, 1,049 mm3
    out, st = vd.apply(lab, ct, inside, SP, THR)
    big = [b for b in st["big"] if b["kind"] == "pocket"]
    assert len(big) == 1 and big[0]["to"] == vd.INSECT
    assert (out[20:36, 20:36, 10:26] == vd.INSECT).all()


# ---- round 6: galleries cut across (step 5) --------------------------------------------------------------------
def _barked_log():
    """_log with a 6-voxel bark layer along the first rows and a long gap under it (16 mm around, all slices), as on
    DUB_23, where the cambium galleries join the gap and the furrows into one 'under the bark' component."""
    ct, lab, inside = _log()
    lab[4:10, 4:-4] = vd.BARK
    _void(ct, lab, (slice(10, 11), slice(20, 40), slice(0, NZ)))
    return ct, lab, inside


def test_a_compact_hole_at_the_cambium_is_insect_in_each_cross_section_the_gap_is_not():
    ct, lab, inside = _barked_log()
    _void(ct, lab, (slice(9, 12), slice(46, 50), slice(5, 55)))        # 2.4 x 3.2 mm, 20 mm along the log
    _void(ct, lab, (slice(10, 11), slice(40, 46), slice(30, 31)))      # joined to the gap on one slice only
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[10, 20:40, :] == vd.BACKGROUND).all()                  # the gap: 16 mm around
    hole = out[9:12, 46:50]
    assert (hole[..., 5:30] == vd.INSECT).all() and (hole[..., 31:55] == vd.INSECT).all()
    assert (hole[..., 30] == vd.BACKGROUND).all()                       # one cross-section with the gap: 21 mm long
    assert st["gallery_cut"] > 0


def test_a_hole_in_the_bark_away_from_the_wood_or_open_to_the_outside_stays_background():
    ct, lab, inside = _barked_log()
    lab[4:16, 42:76] = vd.BARK                                          # thick bark: 9.6 mm, 27 mm around
    _void(ct, lab, (slice(6, 8), slice(54, 62), slice(5, 55)))         # 6.4 mm around, 6.4 mm above the wood
    _void(ct, lab, (slice(2, 6), slice(66, 68), slice(5, 55)))         # a furrow open to the air
    ct[2:4, 66:68] = AIR
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[6:8, 54:62, 5:55] == vd.BACKGROUND).all()
    assert (out[4:6, 66:68, 5:55] == vd.BACKGROUND).all()
    assert st["gallery_cut"] == 0


def test_a_compact_cavity_labelled_crack_near_the_surface_is_insect_a_radial_crack_is_not():
    ct, lab, inside = _log()
    ct[12:16, 30:40, 10:40] = AIR                                       # an oval cavity 3.2 x 8 mm, 6 mm deep
    lab[12:16, 30:40, 10:40] = vd.CRACK
    ct[8:24, 55, 10:40] = AIR                                           # a radial check 12.8 mm long, one voxel wide
    lab[8:24, 55, 10:40] = vd.CRACK
    ct[50:54, 30:40, 10:40] = AIR                                       # the same cavity 37 mm deep: not a gallery
    lab[50:54, 30:40, 10:40] = vd.CRACK
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[12:16, 30:40, 10:40] == vd.INSECT).all()
    assert (out[8:24, 55, 10:40] == vd.CRACK).all()
    assert (out[50:54, 30:40, 10:40] == vd.CRACK).all()
    assert st["gallery_crack"] == 4 * 10 * 30


def test_a_slit_near_the_surface_a_speck_and_a_crack_bit_in_the_bark_are_not_galleries():
    # the dry run of round 6 on DUB_10: slits in the outer bark 1.5 mm deep, specks of 1-2 mm2, and crack bits the
    # models drew inside the bark became Insect
    ct, lab, inside = _barked_log()
    lab[4:12, 44:76] = vd.BARK                                          # 6.4 mm of bark there
    _void(ct, lab, (slice(5, 6), slice(50, 56), slice(5, 55)))         # a slit 0.8 x 4.8 mm, 1.6 mm under the surface
    _void(ct, lab, (slice(11, 12), slice(58, 60), slice(5, 55)))       # 0.8 x 1.6 mm at the cambium: 1.3 mm2
    ct[7:10, 64:68, 10:40] = AIR                                        # a cavity labelled crack, in the bark
    lab[7:10, 64:68, 10:40] = vd.CRACK
    out = lab.copy()
    st = vd.galleries(out, ct, inside, SP, (AIR + THR) / 2.0)                 # step 5 alone (steps 1-4 have their own)
    assert (out[5, 50:56, 5:55] == vd.BACKGROUND).all()
    assert (out[11, 58:60, 5:55] == vd.BACKGROUND).all()
    assert (out[7:10, 64:68, 10:40] == vd.CRACK).all()
    assert st["gallery_crack"] == 0


def test_a_hole_found_on_one_or_two_cross_sections_only_is_not_a_gallery():
    # the audit of release 2026-11-18: cut per cross-section, holes that qualify on a slice or two became 8,109 insect
    # pieces under 5 mm3 (20,424 pieces in all); the drawn galleries of DUB_23 were 33 mm3 and more (p10) and run
    # along the log. A gallery cut across must be a 3-D piece of GAL_MIN_MM3 or touch insect
    ct, lab, inside = _barked_log()
    _void(ct, lab, (slice(9, 12), slice(46, 50), slice(5, 55)))        # 20 mm along: a gallery
    _void(ct, lab, (slice(9, 12), slice(56, 60), slice(30, 32)))       # two slices (0.8 mm) only: 6 mm3
    out = lab.copy()
    st = vd.galleries(out, ct, inside, SP, (AIR + THR) / 2.0)
    assert (out[9:12, 46:50, 5:55] == vd.INSECT).all()
    assert (out[9:12, 56:60, 30:32] == vd.BACKGROUND).all()
    assert st["gallery_short"] == 3 * 4 * 2


def test_with_the_inner_bark_in_the_layer_a_cambium_gallery_is_measured_from_the_old_line():
    # round 7: a deeper_mm ruling (DUB_19 1.75, DUB_30 2.25) moves the wood down by the inner bark; the galleries at the
    # cambium were then more than GAL_WOOD_MM from the wood and went back to air (DUB_19: 11 cm3 of insect lost)
    ct, lab, inside = _barked_log()
    lab[10:14, 4:-4] = vd.BARK                                          # the line 3.2 mm deeper
    _void(ct, lab, (slice(10, 11), slice(20, 40), slice(0, NZ)))       # the gap under the bark, as before
    _void(ct, lab, (slice(9, 12), slice(46, 50), slice(5, 55)))        # at the old line: 2.4 mm from the new wood
    out = lab.copy()
    vd.galleries(out, ct, inside, SP, (AIR + THR) / 2.0)
    assert (out[9:12, 46:50, 5:55] == vd.BACKGROUND).all()
    out = lab.copy()
    vd.galleries(out, ct, inside, SP, (AIR + THR) / 2.0, wood_mm=vd.GAL_WOOD_MM + 3.2)
    assert (out[9:12, 46:50, 5:55] == vd.INSECT).all()
    out, _ = vd.apply(lab, ct, inside, SP, THR, gallery_wood_mm=vd.GAL_WOOD_MM + 3.2)
    assert (out[9:12, 46:50, 5:55] == vd.INSECT).all()


def test_two_short_holes_touching_the_same_insect_are_both_galleries():
    # review of 2026-11-20: the touch test took the highest-labelled piece next to each insect voxel only
    ct, lab, inside = _barked_log()
    lab[9:12, 60, 30:32] = vd.INSECT                                    # a gallery's insect between two cut holes
    ct[9:12, 60, 30:32] = AIR
    _void(ct, lab, (slice(9, 12), slice(56, 60), slice(30, 32)))       # 6 mm3 each: pores unless they touch insect
    _void(ct, lab, (slice(9, 12), slice(61, 65), slice(30, 32)))
    out = lab.copy()
    st = vd.galleries(out, ct, inside, SP, (AIR + THR) / 2.0)
    assert (out[9:12, 56:60, 30:32] == vd.INSECT).all() and (out[9:12, 61:65, 30:32] == vd.INSECT).all()
    assert st["gallery_short"] == 0


# ---- step 6 (round 10): air the models called Healthy wood ------------------------------------------------------
def test_a_closed_hole_labelled_wood_is_insect_with_its_rim():
    ct, lab, inside = _log()
    ct[30:33, 30:33, 20:26] = AIR                                            # an insect hole the models called wood
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[30:33, 30:33, 20:26] == vd.INSECT).all() and out[29, 31, 22] == vd.INSECT
    assert st["wood_hole"] == 3 * 3 * 6 and st["wood_hole_rim"] > 0


def test_a_gallery_cut_across_labelled_wood_is_insect():
    ct, lab, inside = _log()
    ct[10:13, 30:40, 20:50] = AIR                     # 2.4 x 8 mm oval, 4.8-7 mm under the surface, 12 mm along the log
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[10:13, 30:40, 20:50] == vd.INSECT).mean() > 0.9 and st["wood_gallery"] > 0


def test_speckle_and_air_open_to_a_gap_or_beside_a_crack_labelled_wood_stay_wood():
    ct, lab, inside = _log()
    rng = np.random.default_rng(0)
    sp = rng.random((N, N, NZ)) < 0.02
    sp[10:14] = False
    ct[sp & inside] = -700.0                          # dim voxels below the threshold, not clear air: speckle
    lab[4:10, 4:-4] = vd.BARK                                                # bark along one side
    _void(ct, lab, (slice(10, 11), slice(10, 70), slice(20, 30)))          # the gap under it (stays Background)
    ct[11:13, 20:24, 22:26] = AIR                                            # air below the gap the models called wood
    lab[40:41, 10:50, 10:50] = vd.CRACK                                      # a crack
    ct[40:41, 10:50, 10:50] = AIR
    ct[41:43, 30:34, 30:34] = AIR                                            # air beside it the models called wood
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[sp & inside & (lab == vd.WOOD)] == vd.WOOD).mean() > 0.99
    assert (out[11:13, 20:24, 22:26] == vd.WOOD).all()
    assert (out[41:43, 30:34, 30:34] == vd.WOOD).all()
    assert st["wood_hole"] == 0 and st["wood_gallery"] == 0


def test_air_labelled_wood_that_would_join_a_crack_through_insect_stays_wood():
    # the review of the round-10 run (2026-12-02): a gallery along the log at DUB_17's cambium, insect with the models'
    # wood gaps, ended in a crack-labelled tip; the gaps made insect joined it into one 18 mm object of insect and crack,
    # which reconcile.unify_insect_crack made Crack as a whole. Air that would join a crack, directly or through the
    # insect it touches, keeps its label.
    def scene(with_crack):
        ct, lab, inside = _log()
        ct[30:33, 30:33, 5:51] = AIR                                         # the gallery, 18 mm along the log
        lab[30:33, 30:33, 5:25] = vd.INSECT
        lab[30:33, 30:33, 28:41] = vd.INSECT
        if with_crack:
            lab[30:33, 30:33, 41:51] = vd.CRACK                              # the models' crack at its tip
        else:
            lab[30:33, 30:33, 41:51] = vd.INSECT
        return vd.apply(lab, ct, inside, SP, THR)
    out, st = scene(True)
    assert (out[30:33, 30:33, 25:28] == vd.WOOD).all()                       # the gap stays as the models had it
    assert st["wood_by_crack"] > 0
    out, st = scene(False)
    assert (out[30:33, 30:33, 25:28] == vd.INSECT).all()                     # without the crack it is insect


def test_air_labelled_wood_walled_mostly_by_bark_is_left_to_the_bark_island_rule():
    # a hole in the bark is bark's (background.wood_in_bark: "bark should rarely have small blobs of healthy wood
    # within it"); step 6 made such holes on DUB_23 insect before that rule could see them (the round-10 run)
    ct, lab, inside = _log()
    lab[4:12, 4:-4] = vd.BARK                                                # bark along one side, 6.4 mm thick
    ct[7:10, 30:33, 20:26] = AIR                                             # a hole inside it the models called wood
    lab[7:10, 30:33, 20:26] = vd.WOOD
    out, st = vd.apply(lab, ct, inside, SP, THR)
    assert (out[7:10, 30:33, 20:26] == vd.WOOD).all() and st["wood_hole"] == 0
