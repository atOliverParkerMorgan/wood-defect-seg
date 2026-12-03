"""Background and healthy wood from the CT's log geometry: the last step before label 7."""
import numpy as np

from wood_seg.annotation import background as bg

SP = (0.8, 0.8, 0.4)               # log axis = 2
N, NZ = 140, 30
R_LOG = 30.0                       # mm
AIR, WOOD_HU = -1000.0, 200.0


def _grid():
    yy, xx = (np.mgrid[0:N, 0:N] - N // 2) * SP[0]
    return yy, xx, np.hypot(yy, xx)


def _log():
    """CT of a round log, labels Healthy wood on it and Background around it."""
    _, _, r = _grid()
    ct = np.full((N, N, NZ), AIR, np.float32)
    lab = np.zeros((N, N, NZ), np.uint8)
    ct[r < R_LOG] = WOOD_HU
    lab[r < R_LOG] = 1
    return ct, lab


def _ball(c_mm, r_mm):
    yy, xx, _ = _grid()
    zz = np.arange(NZ) * SP[2]
    d = (yy[..., None] - c_mm[0]) ** 2 + (xx[..., None] - c_mm[1]) ** 2 + (zz[None, None] - c_mm[2]) ** 2
    return d < r_mm ** 2


def test_wood_and_knot_on_air_off_the_log_become_background():
    ct, lab = _log()
    lab[:15, :15] = 1                       # image corner: air called wood
    lab[-12:, -12:, :10] = 2                # air called knot
    lab[-12:, -12:, 10:] = 5                # crack, rot, insect and bark keep their labels anywhere
    lab[:10, -10:] = 6
    out, stats = bg.apply(lab, ct, 2, SP)
    assert (out[:15, :15] == 0).all()
    assert (out[-12:, -12:, :10] == 0).all()
    assert (out[-12:, -12:, 10:] == 5).all() and (out[:10, -10:] == 6).all()
    assert stats["off_log_to_background"] == 15 * 15 * NZ + 12 * 12 * 10


def test_one_voxel_rim_of_wood_outside_the_surface_goes():
    ct, lab = _log()
    _, _, r = _grid()
    rim = (r >= R_LOG) & (r < R_LOG + SP[0])
    lab[rim] = 1
    out, _ = bg.apply(lab, ct, 2, SP)
    assert (out[rim] == 0).all()
    assert (out[(r < R_LOG - 1)] == 1).all()


def test_background_on_log_material_becomes_wood():
    ct, lab = _log()
    lab[60:70, 60:70, 5:15] = 0
    out, stats = bg.apply(lab, ct, 2, SP)
    assert (out[60:70, 60:70, 5:15] == 1).all()
    assert stats["material_to_wood"] == 10 * 10 * 10


def test_a_section_split_by_a_crack_stays_log():
    ct, lab = _log()
    gap = slice(N // 2 - 2, N // 2 + 2)     # 3.2 mm of air right across the section
    ct[:, gap] = AIR
    lab[:, gap] = 5
    lab[:, gap][ct[:, gap] == AIR] = 5
    out, stats = bg.apply(lab, ct, 2, SP)
    _, _, r = _grid()
    halves = (r < R_LOG - 1)
    halves[:, gap] = False
    assert (out[halves] == 1).all()
    assert stats["off_log_to_background"] == 0


def test_a_material_piece_away_from_the_log_is_not_log():
    ct, lab = _log()
    ct[2:6, 20:120] = WOOD_HU               # a bar (scanner cradle) about 21 mm below the log
    lab[2:6, 20:120] = 1
    out, _ = bg.apply(lab, ct, 2, SP)
    assert (out[2:6, 20:120] == 0).all()


def test_a_closed_cavity_thicker_than_6_mm_is_a_pocket_a_thin_void_stays():
    ct, lab = _log()
    cav = _ball((0.0, 0.0, 6.0), 4.0)       # 8 mm across, inside sound wood
    ct[cav] = AIR
    thin = np.zeros_like(cav)
    thin[90:94, 60:80, 8:20] = True        # 3.2 mm thick void, 16 mm long, called wood
    ct[thin] = AIR
    out, stats = bg.apply(lab, ct, 2, SP)
    assert (out[cav] == 6).all()            # round 5: the background step frees it, voids makes the pocket insect
    assert (out[thin] == 1).all()
    assert stats["cavity_to_background"] == int(cav.sum())
    assert len(stats["cavities"]) == 1 and stats["cavities"][0]["thick_mm"] > 6


def test_air_enclosed_in_rot_is_rot():
    ct, lab = _log()
    rot = _ball((10.0, 10.0, 6.0), 5.0)
    pocket = _ball((10.0, 10.0, 6.0), 2.0)
    lab[rot] = 3
    ct[pocket] = AIR
    lab[pocket] = 0
    out, stats = bg.apply(lab, ct, 2, SP)
    assert (out[pocket] == 3).all()
    assert stats["air_in_rot_to_rot"] == int(pocket.sum())


def test_a_speck_of_background_in_wood_becomes_wood_a_small_hole_is_insect_a_cavity_is_a_pocket():
    ct, lab = _log()
    ct[50, 50, 10] = AIR                    # one air voxel (0.26 mm3), called background
    lab[50, 50, 10] = 0
    ct[80:84, 80:84, 10:14] = AIR           # 64 voxels (16 mm3): an insect hole (the user's pins, 2026-10-26)
    lab[80:84, 80:84, 10:14] = 0
    ct[60:72, 55:67, 15:28] = AIR           # 9.6 mm across: a cavity in the wood, a pocket (round 5): Insect
    lab[60:72, 55:67, 15:28] = 0
    out, stats = bg.apply(lab, ct, 2, SP)
    assert out[50, 50, 10] == 1
    assert (out[80:84, 80:84, 10:14] == 6).all()
    assert (out[61:71, 56:66, 16:27] == 6).all()
    assert stats["speck_to_wood"] == 1


def test_ignore_and_other_classes_are_never_changed_and_logless_slices_are_left():
    ct, lab = _log()
    lab[..., :3] = 7
    ct[..., 25:] = AIR                      # no log in these slices
    lab[:5, :5, 25:] = 1
    out, _ = bg.apply(lab, ct, 2, SP)
    assert (out[..., :3] == 7).all()
    assert (out[:5, :5, 25:] == 1).all()


def test_slices_are_taken_along_the_log_axis():
    ct, lab = _log()
    ct_t, lab_t = np.moveaxis(ct, 2, 0).copy(), np.moveaxis(lab, 2, 0).copy()
    lab_t[:, :15, :15] = 1
    out, _ = bg.apply(lab_t, ct_t, 0, (SP[2], SP[0], SP[1]))
    assert (out[:, :15, :15] == 0).all()
    assert (out[:, 60:80, 60:80] == 1).all()


def test_a_split_off_half_the_bark_layer_made_bark_gets_its_labels_back(monkeypatch):
    from wood_seg.annotation.bark.layer import BARK as LB, WOOD as LW

    monkeypatch.setattr(bg, "SPLIT_MM2", 1000.0)  # the phantom is small; real split pieces are > 13,000 mm2

    ct, before = _log()
    gap = slice(72, 76)                      # off centre: the piece right of it (about 1,100 mm2) is the smaller
    ct[:, gap] = AIR
    before[:, gap] = 0
    _, _, r = _grid()
    layer = np.zeros(ct.shape, np.uint8)
    layer[r < R_LOG] = LW
    layer[:, gap] = 0
    half = np.zeros(ct.shape, bool)
    half[:, 76:] = (r < R_LOG)[:, 76:, None]
    layer[half] = LB                         # the layer's fragment rule took the whole piece as bark
    after = before.copy()
    after[half] = 4
    out, stats = bg.apply(after, ct, 2, SP, before=before, layer=layer)
    assert (out[half] == 1).all()
    assert stats["split_piece_restored"] == int(half.sum())
    out2, _ = bg.apply(after, ct, 2, SP)
    assert (out2[half] == 4).all()          # without the labels from before the layer nothing is undone


def test_a_bark_plate_smaller_than_a_split_piece_stays_bark():
    from wood_seg.annotation.bark.layer import BARK as LB, WOOD as LW

    ct, before = _log()
    _, _, r = _grid()
    plate = np.zeros(ct.shape, bool)
    plate[:, :, :] = ((r >= R_LOG + 1.0) & (r < R_LOG + 4.0) & (np.arange(N)[None, :] > N // 2))[..., None]
    ct[plate] = WOOD_HU                      # a lifted plate 1 mm off the log, about 140 mm2 per slice
    layer = np.zeros(ct.shape, np.uint8)
    layer[r < R_LOG] = LW
    layer[plate] = LB
    after = before.copy()
    after[plate] = 4
    out, stats = bg.apply(after, ct, 2, SP, before=before, layer=layer)
    assert (out[plate] == 4).all() and stats["split_piece_restored"] == 0


def test_apply_runs_the_step_last_and_records_the_wood_grey(tmp_path):
    import json

    import nibabel as nib
    from typer.testing import CliRunner

    from wood_seg.annotation.cli import app

    ct, lab = _log()
    ct += np.random.default_rng(0).normal(0, 5, ct.shape).astype(np.float32)
    _, _, r = _grid()
    air = ((r >= R_LOG + 2.0) & (np.arange(N)[None, :] < 60))[..., None] & np.ones(NZ, bool)
    lab[air] = 1                             # more air called wood than there is log, as on DUB_24/28
    aff = np.diag([SP[0], SP[1], SP[2], 1.0])
    paths = {}
    for name, arr in (("t", lab), ("s", lab), ("ct", ct.astype(np.int16))):
        paths[name] = tmp_path / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(arr, aff), str(paths[name]))
    runner = CliRunner()
    r = runner.invoke(app, ["case", "--case", "T", "--voter", str(paths["t"]), "--voter", str(paths["s"]),
                            "--ct", str(paths["ct"]), "--out", str(tmp_path / "cases"),
                            "--filter", str(tmp_path / "missing.joblib"), "--no-render"])
    assert r.exit_code == 0, r.output
    d = tmp_path / "cases" / "T"
    wood_before = json.loads((d / "meta.json").read_text())["wood"]
    assert wood_before[0] < -500                       # the corner air drags the log's "wood" grey towards air
    r = runner.invoke(app, ["apply", str(d)])
    assert r.exit_code == 0, r.output
    final = np.asarray(nib.load(str(d / "final" / "T.nii.gz")).dataobj)
    assert (final[air] == 0).all() and (final[60:80, 60:80] == 1).all()
    meta = json.loads((d / "meta.json").read_text())
    assert meta["wood_consensus"] == wood_before and abs(meta["wood"][0] - WOOD_HU) < 5
    assert json.loads((d / "background.json").read_text())["stats"]["off_log_to_background"] == int(air.sum())
    r = runner.invoke(app, ["apply", str(d)])         # a second rebuild changes nothing and keeps the old grey
    assert json.loads((d / "meta.json").read_text())["wood_consensus"] == wood_before


def test_apply_case_runs_the_steps_in_the_priority_order(tmp_path, monkeypatch):
    """component decisions -> rot levels (1b) -> crack codes -> knot near the bark -> bark layer -> background and
    healthy wood -> label 7 (insect > crack > rot > bark > knot > background > healthy wood)."""
    import json

    import nibabel as nib
    from typer.testing import CliRunner

    from wood_seg.annotation import background, knot, knot_review
    from wood_seg.annotation.bark import layer as layer_mod
    from wood_seg.annotation.cli import app
    from wood_seg.annotation.crack import logs as crack_logs
    from wood_seg.annotation.rot import pipeline as rot_pipeline

    ct, lab = _log()
    aff = np.diag([SP[0], SP[1], SP[2], 1.0])
    paths = {}
    for name, arr in (("t", lab), ("s", lab), ("ct", ct.astype(np.int16))):
        paths[name] = tmp_path / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(arr, aff), str(paths[name]))
    r = CliRunner().invoke(app, ["case", "--case", "T", "--voter", str(paths["t"]), "--voter", str(paths["s"]),
                                 "--ct", str(paths["ct"]), "--out", str(tmp_path / "cases"),
                                 "--filter", str(tmp_path / "missing.joblib"), "--no-render"])
    assert r.exit_code == 0, r.output
    d = tmp_path / "cases" / "T"
    (d / "rot").mkdir()
    (d / "rot" / "objects.json").write_text("[]")
    (d / "bark").mkdir()
    nib.save(nib.Nifti1Image(np.ones(lab.shape, np.uint8), aff), str(d / "bark" / "layer.nii.gz"))
    (d / "valid_range.json").write_text(json.dumps({"axis": 2, "n_slices": NZ, "start": 2, "end": NZ - 2}))
    calls = []

    def rec(name, ret):
        def f(*a, **k):
            calls.append(name)
            return ret(*a, **k)
        return f

    monkeypatch.setattr(rot_pipeline, "apply_case_levels", rec("rot", lambda c, n, final, v, h, p: (final, p)))
    monkeypatch.setattr(crack_logs, "apply_if_ready", rec("crack", lambda c, final: final))
    monkeypatch.setattr(knot_review, "effective", lambda *a: "apply")
    monkeypatch.setattr(knot, "near_bark", rec("knot", lambda final, layer, *a, **k: (final, np.zeros(final.shape, bool), {})))
    monkeypatch.setattr(layer_mod, "apply_layer", rec("bark layer", lambda final, layer, case, keep=None: final))
    real = background.apply
    monkeypatch.setattr(background, "apply", rec("background", real))
    r = CliRunner().invoke(app, ["apply", str(d), "--knot-human", str(tmp_path / "hk")])
    assert r.exit_code == 0, r.output
    assert calls == ["rot", "crack", "knot", "bark layer", "background"]
    final = np.asarray(nib.load(str(d / "final" / "T.nii.gz")).dataobj)
    assert (final[..., :2] == 7).all() and (final[..., -2:] == 7).all()


def test_a_small_piece_of_wood_closed_in_the_bark_is_bark():
    from wood_seg.annotation import background as bg
    lab = np.full((40, 40, 20), bg.WOOD, np.uint8)
    lab[:, :8] = bg.BARK
    lab[20:22, 3:5, 8:12] = bg.WOOD                     # a blob of wood inside the bark: 16 voxels
    lab[30:34, 4:8, 8:12] = bg.WOOD                     # wood reaching into the bark from below: joined to the wood
    from wood_seg.annotation.bark.layer import BARK as LB, WOOD as LW
    layer = np.where(np.arange(40)[None, :, None] < 8, LB, LW).astype(np.uint8) * np.ones((40, 40, 20), np.uint8)
    out, n = bg.wood_in_bark(lab.copy(), (0.8, 0.8, 0.4), layer)
    assert (out[20:22, 3:5, 8:12] == bg.BARK).all() and n == 16
    assert (out[30:34, 4:8, 8:12] == bg.WOOD).all()


def test_a_small_closed_bubble_of_air_in_the_bark_is_bark():
    # DUB_14 #35 "bark should rarely have small blibs / bubbles"; the user's bark drawings lie on such pockets
    from wood_seg.annotation import background as bg
    from wood_seg.annotation.bark.layer import BARK as LB, OUTSIDE as LO, WOOD as LW
    lab = np.full((40, 40, 20), bg.WOOD, np.uint8)
    lab[:, :8] = bg.BARK
    inside = np.ones(lab.shape, bool)
    inside[:, :1] = False                               # the air outside the log
    lab[20:22, 3:5, 8:12] = bg.BACKGROUND               # a bubble in the bark: 16 voxels
    lab[30:34, 6:10, 8:12] = bg.BACKGROUND              # a pocket at the cambium: half bark, half wood around it
    lab[10:12, 0:4, 8:12] = bg.BACKGROUND               # a furrow open to the outside
    lab[3:13, 3:6, 13:19] = bg.BACKGROUND               # a pocket of 180 voxels (46 mm3): no bubble
    layer = np.where(np.arange(40)[None, :, None] < 8, LB, LW).astype(np.uint8) * np.ones((40, 40, 20), np.uint8)
    layer[lab == bg.BACKGROUND] = LO                    # the layer is the material's: its air is outside
    out, n = bg.air_in_bark(lab.copy(), inside, (0.8, 0.8, 0.4), layer)
    assert (out[20:22, 3:5, 8:12] == bg.BARK).all() and n == 16
    assert (out[30:34, 6:10, 8:12] == bg.BACKGROUND).all()
    assert (out[10:12, 0:4, 8:12] == bg.BACKGROUND).all()
    assert (out[3:13, 3:6, 13:19] == bg.BACKGROUND).all()


def test_the_mouth_of_a_crack_open_at_the_surface_is_crack():
    # round 4 (DUB_4 #52/#63/#77): the crack reaches the surface, its last millimetres were left Background
    yy, xx, r = _grid()
    th = np.degrees(np.arctan2(yy, xx))
    ct, lab = _log()
    slit = (np.abs(yy) < 0.9) & (xx > 8) & (r < R_LOG + 1)             # a radial check along +x, open at the surface
    ct[slit] = AIR
    lab[slit & (r < R_LOG - 5)] = 5                                     # labelled crack up to 5 mm under the surface
    lab[slit & (r >= R_LOG - 5)] = 0
    # a gap 1.6 mm thick under a bark plate on the other side, a crack along -y running into it
    gap = (r >= R_LOG - 4.6) & (r < R_LOG - 3) & (th > -150) & (th < -30)
    ct[gap] = AIR
    lab[gap] = 0
    into = (np.abs(xx) < 0.9) & (yy < -8) & (r < R_LOG - 4.6)
    ct[into] = AIR
    lab[into] = 5
    # a crack closed under sound wood: no mouth
    shut = (np.abs(yy - xx) < 1.0) & (yy > 5) & (r < R_LOG - 6)
    ct[shut] = AIR
    lab[shut] = 5
    out, st = bg.apply(lab, ct, 2, SP)
    z = NZ // 2
    mouth = slit & (r >= R_LOG - 4.5) & (r < R_LOG - 0.5)
    assert (out[..., z][mouth] == 5).mean() > 0.9
    assert (out[..., z][gap & (np.abs(xx) < 0.7)] == 5).mean() > 0.9          # the gap over the crack's width
    far = gap & ((th < -120) | (th > -60))
    assert (out[..., z][far] == 0).all()                                    # the rest of the gap stays Background
    assert (out[..., z][(r > R_LOG + 2)] == 0).all()
    assert st["crack_mouth"] > 0


def test_the_mouth_of_a_wide_crack_closes_at_the_line_between_its_lips():
    # round 4 (DUB_13 #5, #19, #20): a wide crack opening into a notch; the log's outline dips into the notch, so the
    # mouth stopped at the crack's end and left the notch between the lips Background
    yy, xx, r = _grid()
    ct, lab = _log()
    half = np.where(r < R_LOG - 6, 2.5, 2.5 + (r - (R_LOG - 6)) * 0.6)  # 5 mm wide, opening to 12 mm at the surface
    crack = (np.abs(yy) < half) & (xx > 8) & (r < R_LOG + 1)
    ct[crack] = AIR
    lab[crack & (r < R_LOG - 6)] = 5
    lab[crack & (r >= R_LOG - 6)] = 0
    out, st = bg.apply(lab, ct, 2, SP)
    z = NZ // 2
    # the lips' line is at x = 29.4 mm; an 8 mm disc bridges this 12 mm opening 2.8 mm below it in the middle
    notch = crack & (r >= R_LOG - 6) & (xx < R_LOG - 3.5)
    assert (out[..., z][notch] == 5).mean() > 0.9
    assert (out[..., z][(r > R_LOG + 2)] == 0).all()


def test_a_pocket_in_dark_wood_is_insect_but_does_not_spread_into_the_wood():
    # round 5 (DUB_4 pilot): pockets became insect, then the insect growth into dark wood took 4x their volume of
    # the dried band around them; a pocket is its own air only, a gallery the models called insect still grows
    _, _, r = _grid()
    ct, lab = _log()
    dark = WOOD_HU - 0.5 * (WOOD_HU - AIR)                              # a dark band, as dark as dried sapwood
    band = r < 20
    ct[band] = dark
    ct[60:70, 60:70, 8:24] = AIR                                         # a closed pocket in it, 8 mm across
    lab[60:70, 60:70, 8:24] = 0
    out, st = bg.apply(lab, ct, 2, SP)
    assert (out[60:70, 60:70, 8:24] == 6).all()
    assert (out[56:59, 60:70, 8:24] == 1).all() and (out[71:74, 60:70, 8:24] == 1).all()
    ct2, lab2 = _log()
    ct2[band] = dark
    ct2[60:70, 60:70, 8:24] = AIR
    lab2[60:70, 60:70, 8:24] = 6                                         # the models' insect: it still grows
    out2, _ = bg.apply(lab2, ct2, 2, SP)
    assert (out2[58, 60:70, 8:24] == 6).any()


def test_a_split_off_half_with_a_proper_bark_ring_keeps_its_bark(monkeypatch):
    # round 9 (DUB_18, the other session's check of 2026-12-01): bark.refine now gives a split-off half a ring of bark
    # at its outer edge; the undo, meant for the old layer's whole-piece fragments, took that ring back to the labels
    # before the layer (wood, the models' knot bands) on the slices where those were not bark
    from wood_seg.annotation.bark.layer import BARK as LB, WOOD as LW

    monkeypatch.setattr(bg, "SPLIT_MM2", 1000.0)
    ct, before = _log()
    gap = slice(72, 76)
    ct[:, gap] = AIR
    before[:, gap] = 0
    _, _, r = _grid()
    layer = np.zeros(ct.shape, np.uint8)
    layer[r < R_LOG] = LW
    layer[:, gap] = 0
    half = np.zeros(ct.shape, bool)
    half[:, 76:] = (r < R_LOG)[:, 76:, None]
    ring = half & ((r >= R_LOG - 2.5) & (r < R_LOG))[..., None]
    layer[ring] = LB
    after = before.copy()
    after[ring] = 4
    out, stats = bg.apply(after, ct, 2, SP, before=before, layer=layer)
    assert (out[ring] == 4).all() and stats["split_piece_restored"] == 0
