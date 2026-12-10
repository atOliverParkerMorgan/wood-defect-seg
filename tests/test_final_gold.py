"""The final gold of an annotated part: gold v2 + knot stubs + crack redraw + background/wood, nothing else."""
import json

import nibabel as nib
import numpy as np

from wood_seg.annotation import final_gold
from wood_seg.annotation.bark.layer import BARK, WOOD

SP = (0.8, 0.8, 0.4)
N, NZ = 100, 20


def _write(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(arr, np.diag([SP[0], SP[1], SP[2], 1.0])), str(path))


def test_build_part_writes_the_final_gold_and_leaves_gold_v2(tmp_path):
    yy, xx = (np.mgrid[0:N, 0:N] - N // 2) * SP[0]
    r = np.hypot(yy, xx)[..., None] * np.ones(NZ)
    ct = np.where(r < 30, 200, -1000).astype(np.int16)
    cvat = np.where(r < 27, 1, np.where(r < 30, 4, 0)).astype(np.uint8)
    cvat[:10, :10] = 1                                   # CVAT filled air as wood
    cvat[40:44, 40:44, 5:9] = 6                          # insect damage
    layer = np.where(r < 27, WOOD, np.where(r < 30, BARK, 0)).astype(np.uint8)
    code = np.zeros(ct.shape, np.uint8)
    code[50, 30:45, :] = 1                               # a redrawn crack
    for name, arr in (("images/P_0000", ct), ("labels/P", cvat), ("v2/P", cvat), ("gold_bark/P/bark/layer", layer),
                      ("gold_crack/P/crack/codes", code)):
        _write(tmp_path / f"{name}.nii.gz", arr)
    doc = final_gold.build_part("P", images=tmp_path / "images", labels=tmp_path / "labels", gold_v2=tmp_path / "v2",
                                gold_bark=tmp_path / "gold_bark", gold_crack=tmp_path / "gold_crack",
                                out=tmp_path / "final", report=tmp_path / "report")
    out = np.asarray(nib.load(str(tmp_path / "final" / "P.nii.gz")).dataobj)
    assert (out[:10, :10] == 0).all()
    assert (out[50, 30:45] == 5).all()
    assert doc["insect_same_as_v2"] and (out == 6).sum() == (cvat == 6).sum()
    assert (np.asarray(nib.load(str(tmp_path / "v2" / "P.nii.gz")).dataobj) == cvat).all()
    assert json.loads((tmp_path / "report" / "P.build.json").read_text())["changed_vs_v2"] == doc["changed_vs_v2"]


def test_summary_mean_present_skips_logs_annotated_without_the_class(tmp_path, monkeypatch):
    import json
    import math

    from wood_seg.annotation import final_gold

    monkeypatch.setattr("wood_seg.annotation.cli._log_of", lambda c: c.split("_part")[0])
    z = [0, 0, 0]

    def doc(case, insect):
        counts = {str(c): (insect if c == 6 else [10, 0, 0]) for c in range(7)}
        return {"case": case, **{v: counts for v in final_gold.VARIANTS}}

    (tmp_path / "a_part0.score.json").write_text(json.dumps(doc("a_part0", [8, 2, 0])))   # has insect: Dice 0.889
    (tmp_path / "b_part0.score.json").write_text(json.dumps(doc("b_part0", [0, 5, 0])))   # none in the reference
    s = final_gold.summary(tmp_path)["table"]["new_vs_final"]
    assert math.isclose(s["per_log"]["b"]["Insect damage"], 0.0)
    assert math.isclose(s["mean"]["Insect damage"], (16 / 18) / 2)
    assert math.isclose(s["mean_present"]["Insect damage"], 16 / 18)
    assert s["present"]["b"]["Insect damage"] is False and s["absent_fp_vox"]["b"] == {"Insect damage": 5}
    assert z == [0, 0, 0]


def test_gold_v10_spares_the_hand_annotators_insect_in_the_one_object_step(tmp_path):
    nz = 60                                              # 24 mm along the log: the joined object counts as a crack
    yy, xx = (np.mgrid[0:N, 0:N] - N // 2) * SP[0]
    r = np.hypot(yy, xx)[..., None] * np.ones(nz)
    ct = np.where(r < 30, 200, -1000).astype(np.int16)
    cvat = np.where(r < 27, 1, np.where(r < 30, 4, 0)).astype(np.uint8)
    cvat[47:50, 36:39, 10:50] = 6                        # a hand-labelled gallery touching the crack below
    ct[47:51, 30:45, :] = -900
    layer = np.where(r < 27, WOOD, np.where(r < 30, BARK, 0)).astype(np.uint8)
    code = np.zeros(ct.shape, np.uint8)
    code[50, 30:45, :] = 1                               # the redrawn crack, along the whole part
    for name, arr in (("images/P_0000", ct), ("labels/P", cvat), ("v2/P", cvat), ("gold_bark/P/bark/layer", layer),
                      ("gold_crack/P/crack/codes", code)):
        _write(tmp_path / f"{name}.nii.gz", arr)
    kw = dict(images=tmp_path / "images", labels=tmp_path / "labels", gold_v2=tmp_path / "v2",
              gold_bark=tmp_path / "gold_bark", gold_crack=tmp_path / "gold_crack")
    final_gold.build_part("P", out=tmp_path / "v9", report=tmp_path / "r9", **kw)
    doc = final_gold.build_part("P", out=tmp_path / "v10", report=tmp_path / "r10", spare_hand_insect=True, **kw)
    v9 = np.asarray(nib.load(str(tmp_path / "v9" / "P.nii.gz")).dataobj)
    v10 = np.asarray(nib.load(str(tmp_path / "v10" / "P.nii.gz")).dataobj)
    hand = cvat == 6
    assert (v9[hand] == 6).sum() < hand.sum()           # the one-object step made (part of) the gallery Crack
    assert (v10[hand] == 6).all()                        # gold v10 keeps it Insect
    assert doc["hand_insect_kept"] == doc["hand_insect_vox"] == int(hand.sum())
