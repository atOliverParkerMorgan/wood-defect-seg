"""Knot labels near the bark: false bands under the bark go, real stubs through the bark stay."""
import json

import numpy as np
import pytest

from wood_seg.annotation import knot
from wood_seg.annotation.bark.layer import BARK, OUTSIDE, UNTOUCHED, WOOD

SP2 = (0.6, 0.6)
DZ = 0.4
SPACING = (0.6, 0.6, DZ)          # log axis = 2
N, NZ = 120, 80
R_WOOD, R_BARK = 28.0, 33.0        # wood inside 28 mm, bark 28-33 mm


def _grid():
    yy, xx = (np.mgrid[0:N, 0:N] - N // 2) * SP2[0]
    return yy, xx, np.hypot(yy, xx), np.degrees(np.arctan2(yy, xx))


def _log(bark=True):
    _, _, r, _ = _grid()
    layer = np.zeros((N, N, NZ), np.uint8)
    lab = np.zeros_like(layer)
    for k in range(NZ):
        layer[..., k][r < R_BARK] = WOOD
        lab[..., k][r < R_BARK] = 1
        if bark:
            layer[..., k][(r >= R_WOOD) & (r < R_BARK)] = BARK
    return lab, layer


def _knot(tilt_deg, z0_mm=8.0, radius=2.5, r_max=R_BARK + 0.5):
    yy, xx, r, _ = _grid()
    d = np.array([np.cos(np.radians(tilt_deg)), 0.0, np.sin(np.radians(tilt_deg))])
    m = np.zeros((N, N, NZ), bool)
    for k in range(NZ):
        p = np.stack([xx, yy, np.full_like(xx, k * DZ - z0_mm)], -1)
        t = p @ d
        m[..., k] = (t > 0) & (np.linalg.norm(p - t[..., None] * d, axis=-1) < radius) & (r < r_max)
    return m


def _band(a0, a1, z0, z1, depth=(0.0, 3.0)):
    _, _, r, ang = _grid()
    m = np.zeros((N, N, NZ), bool)
    for k in range(NZ):
        if z0 <= k * DZ <= z1:
            m[..., k] = (ang > a0) & (ang < a1) & (r >= R_WOOD - depth[1]) & (r < R_WOOD - depth[0])
    return m


def test_tilted_knot_through_bark_is_kept():
    lab, layer = _log()
    k = _knot(30)
    lab[k] = 2
    out, _, stats = knot.near_bark(lab, layer, 2, SPACING)
    assert (out[k] == 2).all() and stats["band"] == 0


def test_radial_knot_through_bark_is_a_stub():
    # a stub goes straight out over its knot; one tilted along the log keeps only part (21 % at 30 degrees)
    lab, layer = _log()
    k = _knot(0, z0_mm=16.0)
    lab[k] = 2
    _, stub, _ = knot.near_bark(lab, layer, 2, SPACING)
    assert stub[k & (layer == BARK)].all()


def test_free_band_under_bark_becomes_wood():
    lab, layer = _log()
    b = _band(100, 160, 5, 20)
    lab[b] = 2
    out, stub, stats = knot.near_bark(lab, layer, 2, SPACING)
    assert (out[b] == 1).all()
    assert stats["band"] == int(b.sum())
    assert not stub.any()


def test_a_shallow_compact_knot_under_bark_is_a_speck():
    # was "oak's epicormic knots: real, a few mm across, and shallow"; round 5 (the user, DUB_40 #97, 2026-11-14):
    # knot in small pieces around the bark is noise; a knot piece never deeper than SPECK_DEPTH_MM is not a knot
    yy, xx, r, ang = _grid()
    lab, layer = _log()
    blob = np.zeros(lab.shape, bool)
    for k in range(NZ):
        if 10 <= k * DZ <= 16:
            blob[..., k] = (r >= R_WOOD - 3.5) & (r < R_WOOD) & (np.abs(ang - 130) < 6)
    lab[blob] = 2
    out, _, stats = knot.near_bark(lab, layer, 2, SPACING)
    assert (out[blob] == 1).all() and stats["band"] == 0 and stats["speck"] == int(blob.sum())


def test_bright_bark_beside_a_stub_is_not_a_stub():
    # DUB_18/22: bright bark the models call knot runs along the bark next to a real stub
    from scipy import ndimage as ndi

    lab, layer = _log()
    k = _knot(0, z0_mm=16.0)
    bright = _band(-70, 0, 8, 24, depth=(-5.0, -0.5)) & ~k        # inside the bark ring, touching the stub
    lab[k | bright] = 2
    _, stub, _ = knot.near_bark(lab, layer, 2, SPACING)
    assert stub[k & (layer == BARK)].all()
    far = bright & (ndi.distance_transform_edt(~k, sampling=SPACING) > 6.0)
    assert far.any() and not stub[far].any()


def test_bark_over_a_band_beside_a_knot_is_not_a_stub():
    # DUB_22: a band under the bark touches a real knot; the bright bark over the band is not its stub
    from scipy import ndimage as ndi

    lab, layer = _log()
    k = _knot(0, z0_mm=16.0)
    band = _band(-50, 0, 6, 26) & ~k
    over = _band(-50, 0, 6, 26, depth=(-4.0, -0.5)) & ~k
    lab[k | band | over] = 2
    _, stub, _ = knot.near_bark(lab, layer, 2, SPACING)
    assert stub[k & (layer == BARK)].mean() > 0.9
    far = over & (ndi.distance_transform_edt(~k, sampling=SPACING) > 4.0)
    assert far.any() and not stub[far].any()


def test_whole_ring_under_the_bark_goes():
    # DUB_29/35/39: the bright ring under the bark is up to 7 mm thick where the boundary undulates
    lab, layer = _log()
    ring = _band(100, 170, 5, 20, depth=(0.0, 7.0))
    lab[ring] = 2
    out, _, _ = knot.near_bark(lab, layer, 2, SPACING)
    assert (out[ring] == 1).all()


def test_a_shallow_knot_away_from_a_band_stays():
    # dub_37: compact knots 4-12 mm under the bark, running along the log, whose deep end is outside the part
    yy, xx, r, ang = _grid()
    lab, layer = _log()
    blob = np.zeros(lab.shape, bool)
    for k in range(NZ):
        if 5 <= k * DZ <= 25:
            blob[..., k] = (r >= R_WOOD - 11) & (r < R_WOOD - 5) & (np.abs(ang - 130) < 8)
    lab[blob] = 2
    out, _, _ = knot.near_bark(lab, layer, 2, SPACING)
    assert (out[blob] == 2).all()


def test_a_stub_is_no_wider_than_its_knot():
    # bright bark around a real stub (DUB_22/18/40, bark about 9 mm thick) stays Bark beyond 2 mm of the knot;
    # the earlier 40 degree cone kept bark up to 6 mm beside it
    from scipy import ndimage as ndi

    _, _, r, _ = _grid()
    lab, layer = _log()
    for kk in range(NZ):
        layer[..., kk][(r >= 24.0) & (r < R_BARK)] = BARK              # 9 mm of bark
    k = _knot(0, z0_mm=16.0)
    bright = _band(-40, 40, 8, 24, depth=(-5.0, 4.0)) & ~k             # the whole bark ring, 24-33 mm
    lab[k | bright] = 2
    beyond = bright & (ndi.distance_transform_edt(~k, sampling=SPACING) > 2.0)
    _, stub, _ = knot.near_bark(lab, layer, 2, SPACING)
    assert stub[k & (layer == BARK)].mean() > 0.9
    assert beyond.any() and not stub[beyond].any()
    _, wide, _ = knot.near_bark(lab, layer, 2, SPACING, params={**knot.PARAMS, "OUTWARD": 0.75})
    assert wide[beyond].any()                                          # the test can tell the two apart


def test_knot_only_inside_bark_is_not_a_stub():
    lab, layer = _log()
    b = _band(100, 160, 5, 20, depth=(-4.0, -1.0))     # inside the bark ring, no wood below it
    lab[b] = 2
    _, stub, _ = knot.near_bark(lab, layer, 2, SPACING)
    assert not stub.any()


def test_band_touching_a_knot_goes_except_next_to_it():
    from scipy import ndimage as ndi

    lab, layer = _log()
    k = _knot(0, z0_mm=16.0)
    b = _band(-60, 0, 10, 22) & ~k
    lab[k | b] = 2
    out, _, _ = knot.near_bark(lab, layer, 2, SPACING)
    assert (out[k] == 2).all()
    far = b & (ndi.distance_transform_edt(~k, sampling=SPACING) > 10.0)
    assert far.any() and (out[far] == 1).all()


def test_human_keeps_are_never_bands_and_always_stubs():
    lab, layer = _log()
    b = _band(100, 160, 5, 20)
    inb = _band(20, 60, 5, 20, depth=(-4.0, -1.0))
    lab[b | inb] = 2
    out, stub, stats = knot.near_bark(lab, layer, 2, SPACING, protect=b | inb)
    assert (out[b] == 2).all()
    assert stub[inb].all()
    assert stats["band"] == 0


def test_no_band_where_the_log_has_no_bark():
    lab, layer = _log(bark=False)
    b = _band(100, 160, 5, 20, depth=(-5.0, -2.0))    # 0-3 mm under the bare surface (r 30-33)
    lab[b] = 2
    out, stub, stats = knot.near_bark(lab, layer, 2, SPACING)
    assert (out[b] == 2).all() and stats["band"] == 0 and not stub.any()


def test_untouched_slices_are_left_alone():
    lab, layer = _log()
    b = _band(100, 160, 0, NZ * DZ)
    lab[b] = 2
    layer[..., : NZ // 2] = UNTOUCHED
    out, _, _ = knot.near_bark(lab, layer, 2, SPACING)
    assert (out[..., : NZ // 2][b[..., : NZ // 2]] == 2).all()
    assert (out[..., NZ // 2:][b[..., NZ // 2:]] == 1).all()


def test_crack_inside_the_wood_does_not_change_depth():
    lab, layer = _log()
    sl = layer[..., 0].copy()
    yy, xx, r, _ = _grid()
    crack = (np.abs(xx) < 0.7) & (yy > -20) & (yy < -5)       # air inside the wood, far from the bark
    sl2 = sl.copy()
    sl2[crack] = OUTSIDE
    s1 = knot.signed_depth(sl, SP2)
    s2 = knot.signed_depth(sl2, SP2)
    near = (np.abs(xx) > 1.5) & (np.abs(xx) < 3) & (yy > -15) & (yy < -10)
    assert np.allclose(s1[near], s2[near], atol=0.7)
    assert (s1[near] > 10).all()


def test_spot_centre_lies_on_a_curved_piece():
    from wood_seg.annotation.knot_render import _largest

    _, _, r, _ = _grid()
    ring = np.zeros((N, N, 6), bool)
    ring[..., 2:4] = ((r > 24) & (r < 26))[..., None]               # its centroid is the empty middle
    (size, centre), = _largest(ring, 1)
    assert ring[tuple(np.round(centre).astype(int))]


def test_images_draw_only_knot_that_stays_knot():
    from wood_seg.annotation.knot_render import final_knot

    labels = np.array([2, 2, 2, 2, 1], np.uint8)
    layer = np.array([WOOD, BARK, BARK, WOOD, WOOD], np.uint8)
    band = np.array([False, False, False, True, False])
    stub = np.array([False, True, False, False, False])
    assert final_knot(labels, band, stub, layer).tolist() == [True, True, False, False, False]


def test_revision_depends_on_params_and_layer(tmp_path):
    p = tmp_path / "layer.nii.gz"
    p.write_bytes(b"one")
    a = knot.revision(p)
    assert a == knot.revision(p) and len(a) == 12
    assert knot.revision(p, {**knot.PARAMS, "D_KEEP_MM": knot.PARAMS["D_KEEP_MM"] + 1}) != a
    p.write_bytes(b"two")
    assert knot.revision(p) != a


def test_labels_other_than_knot_are_untouched():
    lab, layer = _log()
    b = _band(100, 160, 5, 20)
    lab[b] = 2
    rot = _band(20, 60, 5, 20)
    lab[rot] = 3
    out, _, _ = knot.near_bark(lab, layer, 2, SPACING)
    assert (out[rot] == 3).all()
    assert ((out != lab) == b).all()


# ---------------------------------------------------------------- assembly


def test_apply_layer_keeps_masked_voxels_inside_the_bark():
    from wood_seg.annotation.bark.layer import apply_layer

    labels = np.array([[[2, 2, 1]]], np.uint8)
    layer = np.full(labels.shape, BARK, np.uint8)
    keep = np.array([[[True, False, False]]])
    assert apply_layer(labels, layer, "T", keep=keep).ravel().tolist() == [2, 4, 4]
    assert apply_layer(labels, layer, "T").ravel().tolist() == [4, 4, 4]


def test_kept_mask_is_what_build_writes_for_human_keeps():
    from wood_seg.annotation import apply as apply_mod
    from wood_seg.annotation.components import label_class

    a = np.ones((10, 10, 6), np.uint8)
    b = a.copy()
    a[2:6, 2:6, 1:4] = 2
    b[3:6, 3:6, 1:4] = 2                    # one voter sees a smaller knot: the core is where both agree
    a[7:9, 7:9, 1:3] = 2                    # a second knot only one voter sees
    _, lab, n = label_class([a, b], 2)
    recs = [{"id": f"T|2|{k}", "cls": 2, "k": k,
             "bbox": [[int(s.start), int(s.stop)] for s in sl]}
            for k, sl in enumerate(__import__("scipy").ndimage.find_objects(lab), start=1)]
    decisions = {recs[0]["id"]: {"decision": "keep", "source": "human"},
                 recs[1]["id"]: {"decision": "keep", "source": "filter"}}
    m = apply_mod.kept_mask([a, b], recs, decisions, 2)
    assert m.sum() == 3 * 3 * 3 and m[3:6, 3:6, 1:4].all()
    assert not m[7:9, 7:9, 1:3].any()


def test_review_state_counts_only_this_revision(tmp_path):
    from wood_seg.annotation import knot_review

    (tmp_path / "a.json").write_text(json.dumps({"kind": "knot", "exported_at": "2026-10-12T10:00:00",
                                                "revs": {"DUB_2": "r1", "DUB_4": "r1"},
                                                "logs": {"DUB_2": "apply", "DUB_4": "leave"}}))
    (tmp_path / "b.json").write_text(json.dumps({"kind": "bark", "logs": {"DUB_2": "approved"}}))
    docs = knot_review.read_docs(tmp_path)
    assert len(docs) == 1
    assert knot_review.state(docs, "DUB_2", "r1") == "apply"
    assert knot_review.state(docs, "DUB_4", "r1") == "leave"
    assert knot_review.state(docs, "DUB_2", "r2") is None
    assert knot_review.state(docs, "DUB_9", "r1") is None
    assert knot_review.state(knot_review.read_docs(tmp_path / "missing"), "DUB_2", "r1") is None


def test_gold_v2_keeps_a_cvat_stub_through_the_bark(tmp_path):
    import nibabel as nib
    from wood_seg.annotation import volumes
    from wood_seg.annotation.bark.layer import write_gold_v2

    lab, layer = _log()
    k = _knot(0, z0_mm=16.0)
    lab[k] = 2
    lab[(layer == BARK) & ~k] = 4
    raw = tmp_path / "labels" / "p.nii.gz"
    raw.parent.mkdir()
    nib.save(nib.Nifti1Image(lab, np.diag([*SPACING, 1.0])), str(raw))
    v2 = volumes.load(write_gold_v2(raw, layer, np.diag([*SPACING, 1.0]), tmp_path / "v2"), np.uint8).data
    inb = k & (layer == BARK)
    assert inb.any() and (v2[inb] == 2).all()
    assert (v2[(layer == BARK) & ~k] == 4).all()


def _bark_ring(case_dir):
    """A bark layer for the end-to-end fixture: three voxels of bark inside the one-voxel border."""
    import nibabel as nib

    lab = np.asarray(nib.load(str(case_dir / "consensus.nii.gz")).dataobj)
    layer = np.full(lab.shape, OUTSIDE, np.uint8)
    layer[1:-1, 1:-1] = BARK
    layer[4:-4, 4:-4] = WOOD
    (case_dir / "bark").mkdir(exist_ok=True)
    nib.save(nib.Nifti1Image(layer, np.diag([0.766, 0.766, 0.4, 1.0])), str(case_dir / "bark" / "layer.nii.gz"))
    return case_dir / "bark" / "layer.nii.gz"


def _decide(path, case, rev, state):
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{state}.json").write_text(json.dumps({"kind": "knot", "exported_at": "2026-10-12T10:00:00",
                                                   "revs": {case: rev}, "logs": {case: state}}))


def test_knot_step_follows_the_review_and_applies_by_default(tmp_path, monkeypatch):
    # the user (2026-10-13): where not reviewed, the proposal (apply) is applied; earlier exports stand
    pytest.importorskip("matplotlib")
    from test_annotation import _case_fixture
    from wood_seg.annotation import volumes

    monkeypatch.setitem(knot.PARAMS, "SMALL_MM", 0.0)      # the fixture's knot is tiny; this test is about the gate
    runner, app, case_dir = _case_fixture(tmp_path)
    rev = knot.revision(_bark_ring(case_dir))
    human = tmp_path / "human_knot"
    human.mkdir()

    def final():
        r = runner.invoke(app, ["apply", str(case_dir), "--knot-human", str(human)])
        assert r.exit_code == 0, r.output
        return volumes.load(case_dir / "final" / "T.nii.gz", np.uint8).data

    applied = final()                                    # not reviewed: the proposal
    assert (applied[5:9, 5:9, 4:8] == 1).all()            # 1-4 voxels under the bark, too shallow to be real
    _decide(human, "T", rev, "leave")
    left = final()
    assert (left[5:9, 5:9, 4:8] == 2).all()
    assert ((applied != left) == ((left == 2) & (applied == 1))).all()
    (human / "leave.json").unlink()
    _decide(human, "T", "an-older-version", "leave")      # an earlier export stands
    assert (final() == left).all()
    (human / "leave.json").unlink()
    _decide(human, "T", "an-older-version", "apply")
    assert (final() == applied).all()


def test_a_human_keep_survives_the_knot_step(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from test_annotation import _case_fixture
    from wood_seg.annotation import volumes

    monkeypatch.setitem(knot.PARAMS, "SMALL_MM", 0.0)      # otherwise the tiny fixture knot would stay anyway
    runner, app, case_dir = _case_fixture(tmp_path)
    rev = knot.revision(_bark_ring(case_dir))
    human = tmp_path / "human_knot"
    _decide(human, "T", rev, "apply")
    knot_id = next(r["id"] for r in json.loads((case_dir / "components.json").read_text()) if r["cls"] == 2)
    (case_dir / "human_decisions.json").write_text(json.dumps({"decisions": {knot_id: {"decision": "keep"}}}))
    r = runner.invoke(app, ["apply", str(case_dir), "--knot-human", str(human)])
    assert r.exit_code == 0, r.output
    assert (volumes.load(case_dir / "final" / "T.nii.gz", np.uint8).data[5:9, 5:9, 4:8] == 2).all()


def test_a_human_keep_stays_knot_inside_the_bark_layer_on_a_leave_log(tmp_path):
    pytest.importorskip("matplotlib")
    import nibabel as nib
    from test_annotation import _case_fixture
    from wood_seg.annotation import volumes

    runner, app, case_dir = _case_fixture(tmp_path)
    lab = np.asarray(nib.load(str(case_dir / "consensus.nii.gz")).dataobj)
    layer = np.full(lab.shape, OUTSIDE, np.uint8)
    layer[1:-1, 1:-1] = BARK                     # a thick bark ring: the fixture's knot (5:9) reaches into it
    layer[7:-7, 7:-7] = WOOD
    (case_dir / "bark").mkdir(exist_ok=True)
    nib.save(nib.Nifti1Image(layer, np.diag([0.766, 0.766, 0.4, 1.0])), str(case_dir / "bark" / "layer.nii.gz"))
    rev = knot.revision(case_dir / "bark" / "layer.nii.gz")
    human = tmp_path / "human_knot"
    _decide(human, "T", rev, "leave")
    in_bark = np.zeros(lab.shape, bool)
    in_bark[5:9, 5:9, 4:8] = True
    in_bark &= layer == BARK

    def final():
        r = runner.invoke(app, ["apply", str(case_dir), "--knot-human", str(human)])
        assert r.exit_code == 0, r.output
        return volumes.load(case_dir / "final" / "T.nii.gz", np.uint8).data

    assert in_bark.any() and (final()[in_bark] == 4).all()          # leave, no keep: the layer makes it Bark
    knot_id = next(r["id"] for r in json.loads((case_dir / "components.json").read_text()) if r["cls"] == 2)
    (case_dir / "human_decisions.json").write_text(json.dumps({"decisions": {knot_id: {"decision": "keep"}}}))
    out = final()
    assert (out[in_bark] == 2).all()                                 # the user's keep stays Knot
    assert (out[(layer == BARK) & ~in_bark & (out != 0)] == 4).all()


# ---------------------------------------------------------------- command and review page


def test_knot_command_and_review_page(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("sklearn")
    from typer.testing import CliRunner

    from bark_phantom import phantom_case
    from wood_seg.annotation import knot_review
    from wood_seg.annotation.cli import app

    case_dir = phantom_case(tmp_path, with_annotation=True)
    runner = CliRunner()
    root = str(case_dir.parent)
    assert runner.invoke(app, ["bark", "--only", "T", "--cases-root", root]).exit_code == 0
    r = runner.invoke(app, ["bark-apply", "--only", "T", "--cases-root", root, "--queue", str(tmp_path / "q"),
                            "--human", str(tmp_path / "hb")])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["knot", "--only", "T", "--cases-root", root])
    assert r.exit_code == 0, r.output
    rep = json.loads((case_dir / "knot" / "report.json").read_text())
    assert rep["rev"] == knot.revision(case_dir / "bark" / "layer.nii.gz") and rep["params"] == knot.PARAMS
    assert {"band", "stub", "protected"} <= set(rep["stats"]) and rep["band_mm3"] >= 0
    assert (case_dir / "knot" / rep["strips"]).exists()
    assert all((case_dir / "knot" / s["image"]).exists() for s in rep["spots"])

    human = tmp_path / "hk"
    r = runner.invoke(app, ["knot-report", "--cases-root", root, "--human", str(human), "--out", str(tmp_path / "rv")])
    assert r.exit_code == 0, r.output
    page = json.loads((tmp_path / "rv" / "tasks.js").read_text()[len("window.KNOT = "):].rstrip().rstrip(";"))
    log = page["logs"][0]
    assert log["case"] == "T" and log["rev"] == rep["rev"] and log["proposed"] == "apply" and log["state"] is None
    assert (tmp_path / "rv" / log["strips"]).exists() and (tmp_path / "rv" / "index.html").exists()
    html = (tmp_path / "rv" / "index.html").read_text()
    assert 'kind: "knot"' in html and "push-knot" in html

    # an export of the page, as the page writes it, is what apply reads
    _decide(human, "T", log["rev"], "apply")
    r = runner.invoke(app, ["knot-report", "--cases-root", root, "--human", str(human), "--out", str(tmp_path / "rv")])
    page = json.loads((tmp_path / "rv" / "tasks.js").read_text()[len("window.KNOT = "):].rstrip().rstrip(";"))
    assert page["logs"][0]["state"] == "apply"
    assert knot_review.state(knot_review.read_docs(human), "T", rep["rev"]) == "apply"


def test_unknown_log_fails_cleanly(tmp_path):
    from typer.testing import CliRunner

    from wood_seg.annotation.cli import app

    (tmp_path / "cases").mkdir()
    r = CliRunner().invoke(app, ["knot", "--only", "NOPE", "--cases-root", str(tmp_path / "cases")])
    assert r.exit_code != 0 and "NOPE" in r.output


def test_knot_gold_patches_stubs_into_gold_v2_in_place(tmp_path):
    # gold v2 is edited by other work too (the rot fix on dub_37, 2026-10-12): only the stub voxels may change
    import nibabel as nib
    from typer.testing import CliRunner

    from wood_seg.annotation import volumes
    from wood_seg.annotation.bark.layer import apply_layer
    from wood_seg.annotation.cli import app

    lab, layer = _log()
    k = _knot(0, z0_mm=16.0)
    lab[k] = 2
    lab[(layer == BARK) & ~k] = 4
    aff = np.diag([*SPACING, 1.0])
    for d in ("labels", "v2", "gold_bark/p/bark", "images"):
        (tmp_path / d).mkdir(parents=True)
    nib.save(nib.Nifti1Image(lab, aff), str(tmp_path / "labels" / "p.nii.gz"))
    nib.save(nib.Nifti1Image(layer, aff), str(tmp_path / "gold_bark" / "p" / "bark" / "layer.nii.gz"))
    v2 = apply_layer(lab, layer, "p")
    other = _band(100, 160, 5, 20, depth=(5.0, 8.0))
    v2[other] = 3                                            # someone else's later fix
    nib.save(nib.Nifti1Image(v2, aff), str(tmp_path / "v2" / "p.nii.gz"))
    r = CliRunner().invoke(app, ["knot-gold", "--labels", str(tmp_path / "labels"), "--gold-v2", str(tmp_path / "v2"),
                                 "--gold-root", str(tmp_path / "gold_bark"), "--images", str(tmp_path / "images")])
    assert r.exit_code == 0, r.output
    out = volumes.load(tmp_path / "v2" / "p.nii.gz", np.uint8).data
    inb = k & (layer == BARK)
    assert (out[inb] == 2).all() and (out[other] == 3).all()
    assert ((out != v2) == inb).all()
    r = CliRunner().invoke(app, ["knot-gold", "--labels", str(tmp_path / "labels"), "--gold-v2", str(tmp_path / "v2"),
                                 "--gold-root", str(tmp_path / "gold_bark"), "--images", str(tmp_path / "images")])
    assert r.exit_code == 0 and (volumes.load(tmp_path / "v2" / "p.nii.gz", np.uint8).data == out).all()


def test_previous_decisions_become_the_proposals():
    from wood_seg.annotation import knot_review

    docs = [{"kind": "knot", "exported_at": "2026-10-12T22:25:32Z", "revs": {"A": "old", "B": "old"},
             "logs": {"A": "leave", "B": "apply"}}]
    assert knot_review.previous(docs, "A") == "leave" and knot_review.previous(docs, "C") is None
    assert knot_review.state(docs, "A", "new") is None                     # not a decision on the new version...
    assert knot_review.effective(docs, "A", "new") == "leave"              # ...but it stands (user, 2026-10-13)
    assert knot_review.effective(docs, "C", "new") == "apply"              # not reviewed: the proposal


def test_ruling_replaces_an_earlier_revision_decision_but_not_a_current_one(tmp_path):
    import json

    from wood_seg.annotation import knot_review

    old = [{"kind": "knot", "exported_at": "2026-10-12T22:25:32Z", "revs": {"A": "old"}, "logs": {"A": "leave"}}]
    p = tmp_path / "knot.json"
    p.write_text(json.dumps({"logs": {"A": {"state": "apply", "why": "x"}, "B": {"state": "bogus"}}}))
    rulings = knot_review.read_rulings(p)
    assert rulings == {"A": "apply"}
    assert knot_review.read_rulings(tmp_path / "missing.json") == {}
    assert knot_review.effective(old, "A", "new", rulings) == "apply"     # the ruling beats the earlier revision
    now = old + [{"kind": "knot", "exported_at": "2026-10-19T08:00:00Z", "revs": {"A": "new"}, "logs": {"A": "leave"}}]
    assert knot_review.effective(now, "A", "new", rulings) == "leave"     # the user's decision now beats the ruling
    assert knot_review.effective(old, "A", "new") == "leave"              # no rulings: as before


def test_repo_knot_rulings_parse():
    from pathlib import Path

    from wood_seg.annotation import knot_review

    p = Path(__file__).resolve().parents[1] / "configs" / "rulings" / "knot.json"
    assert knot_review.read_rulings(p).get("DUB_39") == "apply"


def test_review_page_proposes_your_previous_decision(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("sklearn")
    from typer.testing import CliRunner

    from bark_phantom import phantom_case
    from wood_seg.annotation.cli import app

    case_dir = phantom_case(tmp_path, with_annotation=True)
    runner = CliRunner()
    root = str(case_dir.parent)
    runner.invoke(app, ["bark", "--only", "T", "--cases-root", root])
    runner.invoke(app, ["bark-apply", "--only", "T", "--cases-root", root, "--queue", str(tmp_path / "q"),
                        "--human", str(tmp_path / "hb")])
    assert runner.invoke(app, ["knot", "--only", "T", "--cases-root", root]).exit_code == 0
    human = tmp_path / "hk"
    _decide(human, "T", "an-older-version", "leave")
    r = runner.invoke(app, ["knot-report", "--cases-root", root, "--human", str(human), "--out", str(tmp_path / "rv")])
    assert r.exit_code == 0, r.output
    log = json.loads((tmp_path / "rv" / "tasks.js").read_text()[len("window.KNOT = "):].rstrip().rstrip(";"))["logs"][0]
    assert log["state"] is None and log["previous"] == "leave" and log["proposed"] == "leave"
    assert 'id="acceptAll"' in (tmp_path / "rv" / "index.html").read_text()


def test_a_knot_crosses_the_stripe_at_its_own_width():
    # review 2 (2026-10-25), DUB_2: band within 6 mm of a knot survived, so knots flared along the stripe under the bark
    from scipy import ndimage as ndi

    lab, layer = _log()
    k = _knot(0, z0_mm=16.0)
    b = _band(-60, 0, 10, 22) & ~k
    lab[k | b] = 2
    out, _, _ = knot.near_bark(lab, layer, 2, SPACING)
    assert (out[k] == 2).all()
    flare = b & (ndi.distance_transform_edt(~k, sampling=SPACING) > 4.5)
    assert flare.any() and (out[flare] == 1).all()


@pytest.mark.parametrize("tilt", [45, 55])
def test_a_steeply_tilted_knot_keeps_its_end_under_the_bark(tilt):
    lab, layer = _log()
    k = _knot(tilt)
    lab[k] = 2
    out, _, stats = knot.near_bark(lab, layer, 2, SPACING)
    assert (out[k & (layer == WOOD)] == 2).mean() > 0.97


# ---- round 5 (2026-11-14): knot specks along the bark (DUB_40 #97, DUB_39 #27/#29) -----------------------------------
def _speck(r_lo, r_hi, ang0=130, half_deg=2.0, z=(10.0, 12.0)):
    yy, xx, r, ang = _grid()
    m = np.zeros((N, N, NZ), bool)
    for k in range(NZ):
        if z[0] <= k * DZ <= z[1]:
            m[..., k] = (r >= r_lo) & (r < r_hi) & (np.abs(ang - ang0) < half_deg)
    return m


def test_small_knot_pieces_along_the_bark_are_not_knot():
    lab, layer = _log()
    under = _speck(R_WOOD - 2.5, R_WOOD - 1.0)               # about 20 mm3, 1-2.5 mm under the bark
    inside = _speck(R_WOOD + 1.0, R_WOOD + 2.5, ang0=60)     # the same inside the bark layer
    lab[under | inside] = 2
    out, stub, st = knot.near_bark(lab, layer, 2, SPACING)
    assert (out[under] == 1).all()
    assert not stub[inside].any()                            # not a stub: the layer makes it Bark
    assert st["speck"] > 0


def test_knot_keeps_near_the_bark_stay():
    lab, layer = _log()
    under = _speck(R_WOOD - 2.5, R_WOOD - 1.0)
    lab[under] = 2
    out, _, st = knot.near_bark(lab, layer, 2, SPACING, protect=under)
    assert (out[under] == 2).all() and st["speck"] == 0


def test_a_branch_stub_reaching_deep_stays_knot():
    lab, layer = _log()
    k = _knot(0, radius=2.5)                                  # a branch straight out, from the pith to the surface
    lab[k] = 2
    out, stub, st = knot.near_bark(lab, layer, 2, SPACING)
    assert (out[k] == 2).all() and st["speck"] == 0


def test_a_speck_reaching_below_the_band_zone_goes_whole():
    # the review of round 5: a 1-7 mm deep speck kept its part below the 4 mm zone as Knot
    lab, layer = _log()
    sp = _speck(R_WOOD - 7.0, R_WOOD - 1.0, half_deg=1.5)
    lab[sp] = 2
    out, _, st = knot.near_bark(lab, layer, 2, SPACING)
    assert (out[sp] == 1).all() and st["speck"] == int(sp.sum())


def test_a_thin_branch_reaching_deep_is_not_a_speck():
    # deferred minor of round 5: the speck volume counts only the knot near the bark, so a thin branch that reaches
    # deep read as small; a piece with any deep voxel is a knot, not a speck
    lab, layer = _log()
    k = _knot(0, radius=1.0)
    lab[k] = 2
    out, _, st = knot.near_bark(lab, layer, 2, SPACING)
    assert st["speck"] == 0 and (out[k] == 2).mean() > 0.95


def test_old_knot_module_names_are_the_moved_modules():
    # the knot step moved into annotation/knot/ (2026-11); cluster scripts and monkeypatches use the old names
    from wood_seg.annotation import knot_commands, knot_render, knot_review
    from wood_seg.annotation.knot import commands, render, review

    assert knot_commands is commands and knot_render is render and knot_review is review
    assert review.RULINGS.name == "knot.json" and review.RULINGS.parent.name == "rulings"
