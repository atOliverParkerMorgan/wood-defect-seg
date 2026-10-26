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
    lab[15:45, 25:35, :] = rc.KNOT
    ct[15:45, 25:35, :] = WOOD + 150                 # a bright, sound knot
    ct[30, 5:55, :] = AIR                            # a crack through it ...
    lab[29:32, 5:25, :] = rc.CRACK                   # (the redraw's gap and margin, three voxels)
    lab[29:32, 35:55, :] = rc.CRACK
    lab[28:33, 25:35, :] = rc.ROT                    # ... whose part in the knot the model called rot
    out, st = rc.rot_to_crack(lab, ct, SP, 2, AIR, WOOD)
    assert (out[30, 25:35, :] == rc.CRACK).all() and (out[28, 25:35, :] == rc.KNOT).all()
    assert st["pieces"] == 1
    # the same rot in a mottled, decayed knot stays rot
    rng = np.random.default_rng(0)
    ct2 = ct.copy()
    ct2[24:37, 25:35, :] = AIR + rng.uniform(0.2, 0.7, (13, 10, 60)) * (WOOD - AIR)
    ct2[30, 5:55, :] = AIR
    out2, st2 = rc.rot_to_crack(lab, ct2, SP, 2, AIR, WOOD)
    assert (out2[28:33, 25:35, :] == rc.ROT).all() and st2["pieces"] == 0


def test_a_crack_running_on_from_rot_into_sound_wood_keeps_that_part():
    lab = np.ones((60, 60, 60), np.uint8)
    lab[10:20, 10:30, 10:40] = rc.ROT
    lab[20, 10:30, 10:40] = rc.CRACK                 # along the rot ...
    lab[21:24, 28:30, 10:40] = rc.CRACK              # ... and short bits joining it (keep the share near rot high)
    lab[20, 30:36, 10:40] = rc.CRACK                 # ... running on 6 voxels into the wood
    out, _ = rc.crack_to_rot(lab, SP)
    assert (out[20, 10:30, 10:40] == rc.ROT).all()
    assert (out[20, 34:36, 10:40] == rc.CRACK).all()  # more than 3 mm from the rot: still crack


def test_a_hollow_knot_with_a_rot_rim_becomes_rot_all_through():
    # DUB_23 frame 25: a cavity around a knot core, rot along part of its rim; the crack rule turned only the rim
    lab = np.ones((60, 60, 40), np.uint8)
    lab[10:50, 10:50, :] = rc.KNOT
    lab[18:42, 18:42, :] = rc.CRACK                  # the cavity, 19 mm across
    lab[27:33, 27:33, :] = rc.KNOT                   # the knot's core inside it
    lab[17, 18:42, :] = rc.ROT                       # rot along one side of the rim
    out, st = rc.crack_to_rot(lab, SP)
    assert (out[lab == rc.CRACK] == rc.ROT).mean() > 0.95 and st["decayed_knot_cavity"] > 0
