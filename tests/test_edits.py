"""Claude's manual edits: exact, explicit corrections (annotation/edits.py)."""
import json

import numpy as np

from wood_seg.annotation import edits

Z = (0.8, 0.8, 0.4)


def _vol():
    lab = np.ones((40, 40, 30), np.uint8)
    lab[:, :, :2] = 7
    return lab


def test_component_relabels_only_the_piece_at_the_point_and_respects_from():
    lab = _vol()
    lab[5:8, 5:8, 10:14] = 2          # a knot piece
    lab[20:23, 20:23, 10:14] = 2      # another
    out, recs = edits.apply(lab, None, [{"id": "a", "case": "X", "op": "component", "point": [6, 6, 11],
                                         "from": ["Knot"], "to": "Healthy wood", "why": "t"}], Z)
    assert (out[5:8, 5:8, 10:14] == 1).all() and (out[20:23, 20:23, 10:14] == 2).all()
    assert recs[0]["voxels"] == 36 and recs[0]["from"] == {2: 36}


def test_component_too_big_or_off_class_is_skipped():
    lab = _vol()
    lab[:, :, 5:25] = 2
    out, recs = edits.apply(lab, None, [{"id": "a", "case": "X", "op": "component", "point": [6, 6, 11],
                                         "from": [2], "to": 1, "max_cm3": 0.001},
                                        {"id": "b", "case": "X", "op": "component", "point": [6, 6, 3],
                                         "from": [2], "to": 1}], Z)
    assert (out == lab).all()
    assert "max_cm3" in recs[0]["skipped"] and "point" in recs[1]["skipped"]


def test_box_with_ct_window_and_label7_untouched():
    lab = _vol()
    ct = np.full(lab.shape, 0.0, np.float32)
    ct[10:12, 10:12, :] = -900.0
    out, recs = edits.apply(lab, ct, [{"id": "a", "case": "X", "op": "box", "box": [[8, 14], [8, 14], [0, 29]],
                                       "from": [1], "to": "Insect damage", "ct": [-2000, -500]}], Z)
    assert (out[10:12, 10:12, 2:] == 6).all()
    assert (out[10:12, 10:12, :2] == 7).all()                 # scan ends never change
    assert (out[8:10, 8:14, :] != 6).all()
    assert recs[0]["voxels"] == 4 * 28


def test_area_fills_the_frames_and_interpolates_between_them():
    lab = _vol()
    sq = lambda a, b: [[a, a], [a, b], [b, b], [b, a]]
    e = {"id": "a", "case": "X", "op": "area", "to": "Rot", "from": ["Healthy wood"],
         "frames": [{"z": 10, "pts": sq(5, 9)}, {"z": 20, "pts": sq(5, 19)}]}
    out, recs = edits.apply(lab, None, [e], Z)
    assert (out[5:10, 5:10, 10] == 3).all() and out[5:10, 5:10, 10].size == 25 and (out[11:, :, 10] != 3).all()
    assert (out[5:20, 5:20, 20] == 3).all()
    mid = out[:, :, 15] == 3
    assert 8 <= mid.sum(axis=0).max() <= 11                   # about halfway between 5 and 15 voxels across
    assert (out[:, :, 9] != 3).all() and (out[:, :, 21] != 3).all()
    e2 = dict(e, frames=[{"z": 10, "pts": sq(5, 9)}], z_pad=2)
    out2, _ = edits.apply(lab, None, [e2], Z)
    assert (out2[5:10, 5:10, 8:13] == 3).all() and (out2[:, :, 13] != 3).all()


def test_load_reads_only_the_case(tmp_path):
    p = tmp_path / "edits.json"
    p.write_text(json.dumps({"edits": [{"case": "A", "op": "box"}, {"case": "B", "op": "box"}]}))
    assert [e["case"] for e in edits.load("A", p)] == ["A"]
    assert edits.load("A", tmp_path / "none.json") == []


def test_component_fill_holes_takes_the_enclosed_from_voxels():
    lab = _vol()
    ct = np.zeros(lab.shape, np.float32)
    ct[10:20, 10:20, 10:15] = -600.0
    ct[14, 14, 12] = -100.0                                       # a brighter speck inside the pocket
    e = {"id": "a", "case": "X", "op": "component", "point": [11, 11, 11], "from": [1], "to": 3, "ct": [-900, -450]}
    out, _ = edits.apply(lab, ct, [e], Z)
    assert out[14, 14, 12] == 1
    out2, _ = edits.apply(lab, ct, [dict(e, fill_holes=True)], Z)
    assert out2[14, 14, 12] == 3 and (out2[10:20, 10:20, 10:15] == 3).all()


def test_undone_edits_are_not_loaded_and_areas_off_the_volume_are_skipped(tmp_path):
    p = tmp_path / "edits.json"
    p.write_text(json.dumps({"undone": ["b"], "edits": [{"case": "A", "id": "a", "op": "box"},
                                                        {"case": "A", "id": "b", "op": "box"}]}))
    assert [e["id"] for e in edits.load("A", p)] == ["a"]
    lab = _vol()
    out, recs = edits.apply(lab, None, [{"id": "x", "case": "X", "op": "area", "to": 3,
                                         "frames": [{"z": 500, "pts": [[1, 1], [1, 5], [5, 5]]}]}], Z)
    assert (out == lab).all() and recs[0]["skipped"]


def test_edits_never_change_a_voxel_a_pin_set():
    lab = _vol()
    lab[5:8, 5:8, 10:14] = 2
    keep = np.zeros(lab.shape, bool)
    keep[5, 5, 10:14] = True
    out, recs = edits.apply(lab, None, [{"id": "a", "case": "X", "op": "component", "point": [6, 6, 11],
                                         "from": ["Knot"], "to": "Healthy wood"}], Z, keep=keep)
    assert (out[5, 5, 10:14] == 2).all() and (out[6:8, 6:8, 10:14] == 1).all() and recs[0]["voxels"] == 36 - 4


def test_fill_holes_takes_specks_not_the_core_a_crescent_wraps():
    lab = _vol()
    ct = np.zeros(lab.shape, np.float32)
    yy, xx = np.mgrid[:40, :40]
    r = np.hypot(yy - 20, xx - 20)
    ring = (r >= 6) & (r < 12)
    for k in range(10, 15):
        ct[..., k][ring] = -600.0
    ct[20 + 9, 20, 12] = -100.0                         # a speck inside the ring's tissue
    e = {"id": "a", "case": "X", "op": "component", "point": [20 + 8, 20, 11], "from": [1], "to": 3, "ct": [-900, -450],
         "fill_holes": True, "max_cm3": 50}
    out, _ = edits.apply(lab, ct, [e], Z)
    assert out[20 + 9, 20, 12] == 3                     # the speck: a small hole
    assert (out[20, 20, 10:15] == 1).all()              # the sound core (about 113 voxels = 72 mm2): kept


def test_the_cap_counts_only_the_voxels_that_change():
    lab = np.zeros((40, 40, 30), np.uint8)
    lab[:, :, 5:25] = 3                       # a large existing rot body
    lab[5:8, 5:8, 4] = 1                      # a little wood joined to it
    out, recs = edits.apply(lab, None, [{"id": "a", "case": "X", "op": "component", "point": [6, 6, 4],
                                         "from": ["Healthy wood", "Rot"], "to": "Rot", "conn": 6, "max_cm3": 0.01}], Z)
    assert recs[0]["skipped"] is None and (out[5:8, 5:8, 4] == 3).all()


def test_fill_holes_counts_the_class_already_there():
    # round 9 (DUB_39): wood islands inside new bark that touches old bark are bark too
    lab = _vol()
    ct = np.zeros(lab.shape, np.float32)
    lab[10:20, 10:15, 10] = 4                          # old bark, left half of a square
    ct[10:20, 15:20, 10] = -600.0                      # the new part, right half
    ct[14, 15, 10] = 0.0                               # a bright island on the seam between them
    e = {"id": "a", "case": "X", "op": "component", "point": [12, 17, 10], "from": [1], "to": 4, "ct": [-900, -175],
         "conn": 6, "fill_holes": True, "max_cm3": 1}
    lab[9, 10:20, 10] = 0; lab[20, 10:20, 10] = 0       # air around so the island is closed
    out, _ = edits.apply(lab, ct, [e], Z)
    assert out[14, 15, 10] == 4


def _voxfile(tmp_path, xyz, to, was):
    xyz = np.asarray(xyz)
    p = tmp_path / "v.npz"
    np.savez_compressed(p, x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], to=np.asarray(to, np.uint8),
                        was=np.asarray(was, np.uint8))
    return p


def test_voxels_op_changes_exactly_the_listed_voxels_that_still_hold_their_class(tmp_path):
    # round 12 (DUB_36): exact voxel lists computed on a build; a voxel the build gives another class is stale, unchanged
    lab = _vol()
    lab[3, 3, 3] = 5
    lab[4, 4, 4] = 5
    lab[5, 5, 5] = 2                                     # was 5 when the list was made: stale now
    f = _voxfile(tmp_path, [[3, 3, 3], [4, 4, 4], [5, 5, 5]], [3, 3, 3], [5, 5, 5])
    out, recs = edits.apply(lab, None, [{"id": "v", "case": "X", "op": "voxels", "file": str(f)}], Z)
    assert out[3, 3, 3] == 3 and out[4, 4, 4] == 3 and out[5, 5, 5] == 2
    assert recs[0]["voxels"] == 2 and recs[0]["stale"] == 1 and recs[0]["from"] == {5: 2}


def test_voxels_op_never_touches_label_7(tmp_path):
    lab = _vol()
    lab[2, 2, 2] = 7
    f = _voxfile(tmp_path, [[2, 2, 2]], [6], [7])
    out, recs = edits.apply(lab, None, [{"id": "v", "case": "X", "op": "voxels", "file": str(f)}], Z)
    assert out[2, 2, 2] == 7 and recs[0]["voxels"] == 0


def test_final_stage_is_loaded_apart_and_may_change_pinned_voxels(tmp_path):
    doc = {"edits": [{"id": "a", "case": "X", "op": "box", "box": [[0, 1], [0, 1], [5, 6]], "to": 3},
                     {"id": "b", "case": "X", "op": "box", "box": [[0, 1], [0, 1], [5, 6]], "to": 3, "stage": "final"}]}
    p = tmp_path / "edits.json"
    p.write_text(__import__("json").dumps(doc))
    assert [e["id"] for e in edits.load("X", p)] == ["a"]
    assert [e["id"] for e in edits.load("X", p, stage="final")] == ["b"]
    lab = _vol()
    keep = np.zeros(lab.shape, bool)
    keep[0, 0, 5] = True
    out, _ = edits.apply(lab, None, edits.load("X", p), Z, keep=keep)
    assert out[0, 0, 5] == 1 and out[1, 1, 6] == 3      # the main stage never overrides a pin
    out, _ = edits.apply(lab, None, edits.load("X", p, stage="final"), Z, keep=None)
    assert out[0, 0, 5] == 3
