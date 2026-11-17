"""Writing the chosen bark layer into labels."""
import hashlib
import json

import nibabel as nib
import numpy as np
import pytest

pytest.importorskip("sklearn")

from bark_phantom import phantom_case, toy_result  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402
from wood_seg.annotation.bark.layer import (  # noqa: E402
    BARK, OUTSIDE, WOOD, apply_layer, chosen_depths, choose, write_gold_v2,
)
from wood_seg.annotation.bark.pipeline import sectors  # noqa: E402


def test_apply_layer_rules():
    labels = np.array([4, 4, 2, 3, 4, 1], np.uint8)
    layer = np.array([BARK, BARK, BARK, WOOD, WOOD, OUTSIDE], np.uint8)
    assert apply_layer(labels, layer).tolist() == [4, 4, 4, 3, 1, 1]
    assert apply_layer(np.array([4], np.uint8), np.array([OUTSIDE], np.uint8)).tolist() == [0]


def test_apply_rejects_layer_of_other_shape():
    with pytest.raises(ValueError, match="DUB_X"):
        apply_layer(np.zeros((4, 4, 4), np.uint8), np.zeros((4, 4, 5), np.uint8), "DUB_X")


def test_choose_precedence():
    secs = [{"id": "T:a0:z0", "options": ["D", "A"]}, {"id": "T:a1:z0", "options": ["D", "B"]},
            {"id": "T:a2:z0", "options": ["D"]}]
    agent = [{"id": "T:a0:z0", "choice": "A", "confidence": 0.9},
             {"id": "T:a1:z0", "choice": "B", "confidence": 0.5}]
    human = [{"kind": "bark", "exported_at": "2", "sectors": {"T:a1:z0": "B"}},
             {"kind": "bark", "exported_at": "1", "sectors": {"T:a0:z0": "no bark", "T:a1:z0": "A"}}]
    assert choose(secs, agent, human) == {"T:a0:z0": "no bark", "T:a1:z0": "B", "T:a2:z0": "D"}
    assert choose(secs, agent, [])["T:a0:z0"] == "A"
    assert choose(secs, [{"id": "T:a0:z0", "choice": "none", "confidence": 0.99}], [])["T:a0:z0"] == "D"
    assert choose(secs, [], [], default="A") == {"T:a0:z0": "A", "T:a1:z0": "A", "T:a2:z0": "A"}


def test_log_default_is_the_users_latest_choice_for_this_revision():
    from wood_seg.annotation.bark.layer import log_default

    docs = [{"kind": "bark", "exported_at": "1", "revs": {"T": "r1"}, "defaults": {"T": "A"}},
            {"kind": "bark", "exported_at": "2", "revs": {"T": "r1"}, "defaults": {"T": "B"}},     # not a log line
            {"kind": "bark", "exported_at": "3", "revs": {"T": "r0"}, "defaults": {"T": "D"}}]     # stale
    assert log_default(docs, "T", "D", rev="r1") == "A"
    assert log_default(docs, "T", "D", rev="r2") == "D"                 # another revision: the proposal
    assert log_default([], "T", "A") == "A"


def test_chosen_depths_follow_sector_choices():
    res = toy_result(depth_A=np.full(400, 5.0), depth_B=np.full(400, 9.0))
    secs = sectors(res, "T")
    d = chosen_depths(res, secs, {"T:a0:z0": "B", "T:a1:z0": "no bark"})
    deg = np.degrees(res.angle) % 360
    assert np.allclose(d[deg < 45], 9.0) and np.allclose(d[(deg >= 45) & (deg < 90)], 0.0)
    assert np.allclose(d[deg >= 90], 5.0)


def test_write_gold_v2_keeps_other_classes(tmp_path):
    raw = tmp_path / "labels" / "p.nii.gz"
    raw.parent.mkdir()
    lab = np.zeros((6, 6, 4), np.uint8)
    lab[1:3, 1:3] = 2                                    # a knot, inside the wood
    lab[0, :] = 4                                        # old bark along one edge
    nib.save(nib.Nifti1Image(lab, np.eye(4)), str(raw))
    before = hashlib.sha256(raw.read_bytes()).hexdigest()
    layer = np.full(lab.shape, WOOD, np.uint8)
    layer[5, :] = BARK
    out = write_gold_v2(raw, layer, np.eye(4), tmp_path / "v2")
    v2 = volumes.load(out, np.uint8).data
    assert (v2[1:3, 1:3] == 2).all() and (v2[0, :] == 1).all() and (v2[5, :] == 4).all()
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == before and out.parent == tmp_path / "v2"


def test_bark_apply_rebuilds_final(tmp_path):
    pytest.importorskip("matplotlib")
    from typer.testing import CliRunner

    from wood_seg.annotation.cli import app

    case_dir = phantom_case(tmp_path, with_annotation=True)
    runner = CliRunner()
    r = runner.invoke(app, ["bark", "--only", "T", "--cases-root", str(case_dir.parent)])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["bark-apply", "--only", "T", "--cases-root", str(case_dir.parent),
                            "--queue", str(tmp_path / "queue"), "--human", str(tmp_path / "human")])
    assert r.exit_code == 0, r.output
    final = volumes.load(case_dir / "final" / "T.nii.gz").data
    layer = volumes.load(case_dir / "bark" / "layer.nii.gz").data
    inside = layer == BARK
    assert inside.any() and ((final[inside] == 4) | (final[inside] == 7)).all()
    assert not ((final == 4) & np.isin(layer, (1, 3))).any()        # never where the layer says wood or untouched
    from scipy import ndimage as ndi

    from wood_seg.annotation.background import BUBBLE_MM3
    pieces, n = ndi.label((final == 4) & (layer == 0))             # air bubbles in the bark (`air_in_bark`) only
    vox = float(np.prod(volumes.load(case_dir / "final" / "T.nii.gz").zooms))
    assert np.bincount(pieces.ravel())[1:].max(initial=0) * vox <= BUBBLE_MM3
    status = json.loads((case_dir / "bark" / "status.json").read_text())
    assert status["approved"] is False and status["choices"][status["default"]] > 0


def test_unprocessed_slices_leave_labels_alone():
    from bark_phantom import make_log
    from wood_seg.annotation.bark.layer import UNTOUCHED, layer_volume
    from wood_seg.annotation.bark.pipeline import run_log

    log = make_log()
    res, _ = run_log(log["ct"], 2, log["spacing"], log["voters"], start=4, end=20)
    vol = layer_volume(log["ct"], res, res.depth["A"], "T")
    assert (vol[..., :4] == UNTOUCHED).all() and (vol[..., 20:] == UNTOUCHED).all()
    assert not (vol[..., 4:20] == UNTOUCHED).any()
    labels = log["voters"][0].copy()                      # old bark everywhere, also in slices 0-3
    out = apply_layer(labels, vol, "T")
    assert (out[..., :4] == labels[..., :4]).all() and (out[..., :4] == 4).any()


def test_choose_ignores_decisions_for_another_boundary():
    secs = [{"id": "T:a0:z0", "case": "T", "options": ["D", "B"]}]
    stale = [{"id": "T:a0:z0", "choice": "B", "confidence": 0.9, "rev": "old"}]
    fresh = [{"id": "T:a0:z0", "choice": "B", "confidence": 0.9, "rev": "new"}]
    assert choose(secs, stale, [], rev="new")["T:a0:z0"] == "D"
    assert choose(secs, fresh, [], rev="new")["T:a0:z0"] == "B"
    doc_old = {"kind": "bark", "exported_at": "1", "revs": {"T": "old"}, "sectors": {"T:a0:z0": "B"}}
    doc_new = dict(doc_old, revs={"T": "new"})
    assert choose(secs, [], [doc_old], rev="new")["T:a0:z0"] == "D"      # a line choice is per revision
    assert choose(secs, [], [doc_new], rev="new")["T:a0:z0"] == "B"


def test_no_bark_decisions_survive_a_new_boundary():
    secs = [{"id": "T:a0:z0", "case": "T", "options": ["D", "B"]}, {"id": "T:a1:z0", "case": "T", "options": ["D", "B"]}]
    doc_old = {"kind": "bark", "exported_at": "1", "revs": {"T": "old"},
               "sectors": {"T:a0:z0": "no bark", "T:a1:z0": "B"}}
    assert choose(secs, [], [doc_old], rev="new") == {"T:a0:z0": "no bark", "T:a1:z0": "D"}


def test_insect_crack_and_rot_win_over_bark_knots_do_not():
    # the user's priority (2026-10-11): insect > crack > rot > bark; knot labels inside the bark layer
    # are mostly the models calling bright bark "knot" (DUB_22: 43 % of its knot voxels), so bark wins
    labels = np.array([[[6, 5, 3, 2, 1, 4, 0]]], np.uint8)
    layer = np.full(labels.shape, BARK, np.uint8)
    out = apply_layer(labels, layer, "T")
    assert out.ravel().tolist() == [6, 5, 3, 4, 4, 4, 4]
