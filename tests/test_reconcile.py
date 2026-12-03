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


AIR, WOOD = -1000.0, -200.0


def test_a_crack_along_rot_and_a_cavity_in_a_decayed_knot_become_rot_a_crack_in_wood_stays():
    lab = np.ones((60, 60, 60), np.uint8)
    lab[10:20, 10:30, 10:40] = rc.ROT
    lab[20, 10:30, 10:40] = rc.CRACK                 # along the edge of the rot
    lab[40:58, 5:55, 5:55] = rc.KNOT                 # a knot ...
    lab[46:52, 22:32, 20:35] = rc.CRACK              # ... with a cavity 4.8 mm thick
    lab[44, 22:32, 20:35] = rc.ROT                   # (rot in the knot, so the step runs)
    lab[30, 35:58, 5:55] = rc.CRACK                  # a crack in sound wood
    out, st = rc.crack_to_rot(lab, SP)
    assert (out[20, 10:30, 10:40] == rc.ROT).all()
    assert (out[46:52, 22:32, 20:35] == rc.ROT).all()
    assert (out[30, 35:58, 5:55] == rc.CRACK).all()
    assert st["near_rot"] > 0 and st["decayed_knot_cavity"] > 0


def test_rot_on_a_crack_through_a_sound_knot_becomes_crack_and_knot_porous_rot_stays():
    ct = np.full((60, 60, 60), WOOD, np.float32)
    lab = np.ones(ct.shape, np.uint8)
    lab[15:45, 18:42, :] = rc.KNOT
    ct[15:45, 18:42, :] = WOOD + 150                 # a bright, sound knot
    ct[30, 5:55, :] = AIR                            # a crack through it ...
    lab[29:32, 5:18, :] = rc.CRACK                   # (the redraw's gap and margin, three voxels)
    lab[29:32, 42:55, :] = rc.CRACK
    lab[29:32, 18:42, :] = rc.ROT                    # ... whose part in the knot the model called rot: a seam
    out, st = rc.rot_to_crack(lab, ct, SP, 2, AIR, WOOD)
    assert (out[30, 18:42, :] == rc.CRACK).all() and st["pieces"] == 1
    assert st["pieces"] == 1
    # the same rot in a mottled, decayed knot stays rot
    rng = np.random.default_rng(0)
    ct2 = ct.copy()
    ct2[24:37, 18:42, :] = AIR + rng.uniform(0.2, 0.7, (13, 24, 60)) * (WOOD - AIR)
    ct2[30, 5:55, :] = AIR
    out2, st2 = rc.rot_to_crack(lab, ct2, SP, 2, AIR, WOOD)
    assert (out2[29:32, 18:42, :] == rc.ROT).all() and st2["pieces"] == 0


def test_a_crack_running_on_from_rot_into_sound_wood_keeps_that_part():
    lab = np.ones((60, 60, 60), np.uint8)
    lab[10:20, 10:30, 10:40] = rc.ROT
    lab[20, 10:30, 10:40] = rc.CRACK                 # along the rot ...
    lab[21:24, 28:30, 10:40] = rc.CRACK              # ... and short bits joining it (keep the share near rot high)
    lab[20, 30:40, 10:40] = rc.CRACK                 # ... running on 10 voxels into the wood
    out, _ = rc.crack_to_rot(lab, SP)
    assert (out[20, 10:30, 10:40] == rc.ROT).all()
    assert (out[20, 37:40, 10:40] == rc.CRACK).all()  # more than LEAVE_MM (5 mm) from the rot: still crack


def test_a_hollow_knot_with_a_rot_rim_becomes_rot_all_through():
    # DUB_23 frame 25: a cavity around a knot core, rot along part of its rim; the crack rule turned only the rim
    lab = np.ones((60, 60, 40), np.uint8)
    lab[10:50, 10:50, :] = rc.KNOT
    lab[18:42, 18:42, :] = rc.CRACK                  # the cavity, 19 mm across
    lab[27:33, 27:33, :] = rc.KNOT                   # the knot's core inside it
    lab[17, 18:42, :] = rc.ROT                       # rot along one side of the rim
    out, st = rc.crack_to_rot(lab, SP)
    assert (out[lab == rc.CRACK] == rc.ROT).mean() > 0.95 and st["decayed_knot_cavity"] > 0


def test_a_compact_rot_core_on_a_crack_stays_rot():
    # DUB_13 frame 18: "This is rot" - a round rotten knot core the rot->crack rule had made knot
    ct = np.full((60, 60, 60), WOOD, np.float32)
    lab = np.ones(ct.shape, np.uint8)
    lab[15:45, 15:45, :] = rc.KNOT
    ct[15:45, 15:45, :] = WOOD + 150
    ct[30, 5:55, :] = AIR
    lab[29:32, 5:25, :] = rc.CRACK
    lab[29:32, 35:55, :] = rc.CRACK
    lab[27:34, 25:35, 20:28] = rc.ROT                # a compact core, 5.6 x 8 x 4 mm
    out, st = rc.rot_to_crack(lab, ct, SP, 2, AIR, WOOD)
    assert (out[27:34, 25:35, 20:28] == rc.ROT).all() and st["pieces"] == 0


def test_specks_of_crack_become_insect_or_rot_in_a_decayed_knot():
    lab = np.ones((40, 40, 40), np.uint8)
    lab[10:12, 10:12, 10:12] = rc.CRACK              # a round hole in wood: insect
    lab[24:36, 24:36, 20:30] = rc.KNOT
    lab[28:32, 28:32, 22:28] = rc.ROT
    lab[29:31, 29:31, 23:25] = rc.CRACK              # a speck inside a decayed knot: rot
    lab[5, 20:38, 5:35] = rc.CRACK                   # a crack sheet stays
    out, st = rc.specks(lab, SP)
    assert (out[10:12, 10:12, 10:12] == rc.INSECT).all() and (out[29:31, 29:31, 23:25] == rc.ROT).all()
    assert (out[5, 20:38, 5:35] == rc.CRACK).all()


def test_insect_grows_along_a_dark_gallery_and_rot_into_dark_knot_tissue():
    ct = np.full((50, 50, 20), WOOD, np.float32)
    lab = np.ones(ct.shape, np.uint8)
    ct[20, 10:30, :] = AIR + 0.5 * (WOOD - AIR)       # a dark gallery ...
    lab[20, 10:13, :] = rc.INSECT                    # ... labelled only at one end
    lab[30:45, 30:45, :] = rc.KNOT
    ct[30:45, 30:45, :] = WOOD + 150
    ct[35:41, 35:41, :] = AIR + 0.6 * (WOOD - AIR)   # a dark, decayed centre ...
    lab[37:39, 37:39, :] = rc.ROT                    # ... only partly rot
    out, st = rc.grow(lab, ct, SP, 2, AIR, WOOD)
    assert (out[20, 13:15, :] == rc.INSECT).all() and (out[20, 25:30, :] == 1).all()   # up to 2.5 mm
    assert (out[35:41, 35:41, :] == rc.ROT).all() and (out[31, 31, :] == rc.KNOT).all()


# ---- round 5 (2026-11-14): cracks in rot are rot (DUB_36 #81 #91 #97 #98 #115) ----------------------------------------
def test_small_crack_patches_inside_rot_are_rot():
    lab = np.ones((60, 60, 60), np.uint8)
    lab[10:50, 10:50, 10:50] = rc.ROT
    for k in range(5):                                # five 8-voxel specks of crack in the rot
        lab[15 + 6 * k:17 + 6 * k, 20:22, 20:22] = rc.CRACK
    out, st = rc.crack_to_rot(lab, SP)
    assert (out[lab == rc.CRACK] == rc.ROT).all()
    assert st["in_rot"] == 40


def test_a_crack_leaving_rot_keeps_its_part_in_sound_wood():
    lab = np.ones((60, 80, 40), np.uint8)
    lab[10:50, 5:20, :] = rc.ROT                      # rot up to y = 19
    lab[30, 15:45, 5:35] = rc.CRACK                   # a crack: 4 mm in the rot, 20 mm on into sound wood
    out, st = rc.crack_to_rot(lab, SP)
    assert (out[30, 15:20, 5:35] == rc.ROT).all()     # its part in the rot
    far = out[30, 27:45, 5:35]                        # more than LEAVE_MM (5 mm) from the rot
    assert (far == rc.CRACK).all()
    assert st["in_rot"] > 0


def test_a_dotted_crack_into_sound_wood_is_judged_the_same_from_either_side():
    # the review of round 5: rot made from one speck must not pull in the next (order of the pieces)
    sp = (0.5, 0.5, 0.5)

    def run(flip):
        lab = np.ones((40, 80, 20), np.uint8)
        lab[5:35, 0:10, :] = rc.ROT                               # rot up to y = 9
        for k in range(12):                                       # specks 1.5 mm long, 1 mm apart, from the rot out
            y = 11 + 5 * k
            lab[20, y:y + 3, 8:12] = rc.CRACK
        if flip:
            lab = lab[:, ::-1].copy()
        out, _ = rc.crack_to_rot(lab, sp)
        return out[:, ::-1] if flip else out
    a, b = run(False), run(True)
    assert (a == b).all()
    assert (a[20, 16:80, 8:12] != rc.ROT).all()                  # beyond the first speck: still crack


def test_near_rot_by_chunks_equals_the_whole_box():
    # deferred minor of round 5: a whole-log crack box took ~9 GB for one distance transform; chunks along the longest
    # side give the same answer for distances up to the pad
    from scipy import ndimage as ndi
    rng = np.random.default_rng(3)
    rot = rng.random((30, 40, 90)) < 0.003
    for mm in (2.0, 5.0):
        want = ndi.distance_transform_edt(~rot, sampling=SP) <= mm
        got = rc._within(rot, mm, SP, chunk=7)
        assert (got == want).all()


def test_the_users_insect_keeps_and_crack_relabels_stay_when_they_touch():
    # round 6 audit: 153 of the author's insect keeps (DUB_14/17/...) became Crack where the gallery joins a crack 15 mm
    # or longer along the log, and 18 relabels to crack became Insect: the author's decision on the object wins
    lab = np.ones((40, 40, 80), np.uint8)
    lab[30, 5:25, 10:60] = rc.CRACK           # a check, 25 mm along the log ...
    lab[30, 25:30, 30:33] = rc.INSECT         # ... with a gallery the author kept as insect
    lab[10, 5:20, 10:14] = rc.INSECT          # a short gallery ...
    lab[10, 20:24, 10:14] = rc.CRACK          # ... with a piece the author relabelled crack
    spare_i = np.zeros(lab.shape, bool)
    spare_i[30, 25:30, 30:33] = True
    spare_c = np.zeros(lab.shape, bool)
    spare_c[10, 20:24, 10:14] = True
    out, st = rc.unify_insect_crack(lab, SP, 2, spare_insect=spare_i, spare_crack=spare_c)
    assert (out[30, 25:30, 30:33] == rc.INSECT).all() and (out[30, 5:25, 10:60] == rc.CRACK).all()
    assert (out[10, 20:24, 10:14] == rc.CRACK).all() and (out[10, 5:20, 10:14] == rc.INSECT).all()
    assert st["spared_vox"] == 15 + 16


def test_written_as_is_what_build_writes_for_the_users_keeps_and_relabels():
    from scipy import ndimage as ndi

    from wood_seg.annotation import apply as apply_mod
    from wood_seg.annotation.components import label_class

    a = np.ones((12, 12, 6), np.uint8)
    a[1:4, 1:4, 1:4] = rc.INSECT              # kept by the author
    a[6:9, 6:9, 1:4] = rc.INSECT              # kept by the filter, not the author
    a[1:4, 8:11, 1:4] = rc.CRACK              # relabelled to insect by the author
    recs = []
    for c in (rc.INSECT, rc.CRACK):
        _, lab, _ = label_class([a, a], c)
        recs += [{"id": f"T|{c}|{k}", "cls": c, "k": k, "bbox": [[int(s.start), int(s.stop)] for s in sl]}
                 for k, sl in enumerate(ndi.find_objects(lab), start=1)]
    dec = {recs[0]["id"]: {"decision": "keep", "source": "human"}, recs[1]["id"]: {"decision": "keep", "source": "filter"},
           recs[2]["id"]: {"decision": "relabel", "cls": rc.INSECT, "source": "human"}}
    m = apply_mod.written_as([a, a], recs, dec, rc.INSECT)
    assert m[1:4, 1:4, 1:4].all() and m[1:4, 8:11, 1:4].all() and not m[6:9, 6:9, 1:4].any()
    assert not apply_mod.written_as([a, a], recs, dec, rc.CRACK).any()


def test_tiny_pieces_of_knot_rot_and_insect_tissue_take_the_tissue_around_them():
    # round 6 audit: 6,436 knot pieces under 5 mm3 over the logs (88 % of DUB_2's knot pieces: fragments of the
    # removed stripe), 431 of rot, 3,447 of insect (the grow's scatter around galleries); a real knot or rot is never
    # that small, an insect speck of tissue is the scatter, an insect speck of clear air may be a pinhole
    lab = np.ones((40, 40, 40), np.uint8)
    ct = np.full(lab.shape, WOOD, np.float32)
    lab[5:7, 5:7, 5:7] = rc.KNOT                       # 8 voxels = 2.6 mm3: a speck
    lab[20:30, 20:30, 20:30] = rc.KNOT                 # a knot
    lab[22:24, 22:24, 22:24] = rc.ROT                  # a rot speck inside the knot -> knot
    lab[10, 30, 30] = rc.INSECT                        # a tissue speck of insect -> wood
    lab[34, 30, 30] = rc.INSECT                        # an air speck of insect: stays
    ct[34, 30, 30] = AIR
    lab[0:4, 30:40, 0:40] = rc.BARK
    lab[1, 35, 20] = rc.KNOT                           # a knot speck in the bark -> bark
    out, st = rc.tissue_specks(lab, ct, SP, thr=-600.0)
    assert (out[5:7, 5:7, 5:7] == rc.WOOD).all() and (out[20:30, 20:30, 20:30] == rc.KNOT).all()
    assert out[10, 30, 30] == rc.WOOD and out[34, 30, 30] == rc.INSECT and out[1, 35, 20] == rc.BARK
    assert st == {"knot": 9, "rot": 8, "insect": 1}


def test_after_the_pins_a_crack_speck_beside_insect_is_insect_and_pinned_voxels_stay():
    # round 9: an insect pin on part of a crack piece left the rest Crack, touching the new Insect (DUB_14)
    from wood_seg.annotation import reconcile as rc
    lab = np.ones((30, 30, 30), np.uint8)
    ct = np.full(lab.shape, -100.0, np.float32)
    lab[10:14, 10, 10] = rc.INSECT
    lab[14:16, 10, 10] = rc.CRACK            # 2 voxels of crack touching the insect
    ct[10:16, 10, 10] = -900.0               # the gallery is air (a pinhole stays insect at any size)
    lab[20:22, 20, 20] = rc.CRACK            # an isolated speck: not this step's business
    lab[5:8, 25, 5] = rc.KNOT                # a 3-voxel knot fragment
    out, st = rc.after_pins(lab, ct, (0.8, 0.8, 0.4), -600.0)
    assert (out[14:16, 10, 10] == rc.INSECT).all() and st["crack_to_insect"] == 2
    assert (out[20:22, 20, 20] == rc.CRACK).all()
    assert (out[5:8, 25, 5] == rc.WOOD).all()
    keep = np.zeros(lab.shape, bool)
    keep[14:16, 10, 10] = True
    keep[5:8, 25, 5] = True
    out2, _ = rc.after_pins(lab, ct, (0.8, 0.8, 0.4), -600.0, keep=keep)
    assert (out2[14:16, 10, 10] == rc.CRACK).all() and (out2[5:8, 25, 5] == rc.KNOT).all()
