"""The author's label edits from 3D Slicer (wood_seg.annotation.slicer_edits): the store, the build's apply, the
editor's piece finder."""
import json

import numpy as np
import pytest

from wood_seg.annotation import slicer_edits as se

SPACING = (0.75, 0.75, 0.4)          # x, y, z mm


def _vol(shape_xyz=(20, 18, 30), fill=1):
    """A log in file order (x, y, z) and the same voxels as Slicer and SimpleITK hold them (k, j, i = z, y, x)."""
    xyz = np.full(shape_xyz, fill, np.uint8)
    return xyz, np.ascontiguousarray(xyz.transpose(2, 1, 0))


def test_record_stores_exact_changes_in_file_order():
    xyz, rel = _vol()
    rel[5, 3, 4] = 5                                        # a crack voxel at x=4, y=3, z=5
    cur = rel.copy()
    cur[5, 3, 4] = 6                                        # the author calls it insect damage
    cur[10, 2:4, 7] = 3                                     # and paints rot on two wood voxels
    store, stats = se.record(se.empty(xyz.shape), rel, cur, {"note": "test"})
    assert stats["changed"] == 3 and stats["partial"] == 0
    got = {tuple(p): (t, w) for p, t, w in zip(store.xyz.tolist(), store.to.tolist(), store.was.tolist())}
    assert got == {(4, 3, 5): (6, 5), (7, 2, 10): (3, 1), (7, 3, 10): (3, 1)}
    assert store.sessions[-1]["changed"] == 3 and store.sessions[-1]["note"] == "test"


def test_record_air_segment_equals_background_and_partial_scan_is_kept():
    xyz, rel = _vol()
    rel[0] = 7                                              # the first slice is the partial scan
    rel[3, 0, 0] = 0                                        # air outside the log
    cur = rel.copy()
    cur[3, 0, 0] = se.AIR                                   # painted air on air: no change
    cur[4, 1, 1] = se.AIR                                   # painted air on wood: Background
    cur[0, 5, 5] = 3                                        # painted rot on the partial scan: not allowed
    store, stats = se.record(se.empty(xyz.shape), rel, cur)
    assert stats["changed"] == 1 and stats["partial"] == 1
    assert store.xyz.tolist() == [[1, 1, 4]] and store.to.tolist() == [0] and store.was.tolist() == [1]
    (k, j, i), vals = stats["restore"]
    assert (k.tolist(), j.tolist(), i.tolist(), vals.tolist()) == ([0], [5], [5], [7])


def test_record_merges_sessions_keeps_first_was_and_drops_painted_back():
    xyz, rel = _vol()
    cur = rel.copy()
    cur[2, 2, 2] = 5
    cur[3, 3, 3] = 2
    s1, _ = se.record(se.empty(xyz.shape), rel, cur)
    shown = rel.copy()
    assert se.apply_kji(shown, s1) == 2 and np.array_equal(shown, cur)      # what the editor opens next time
    shown[2, 2, 2] = 6                                      # crack -> insect in a second session
    shown[3, 3, 3] = 1                                      # knot painted back to wood: no edit left there
    s2, stats = se.record(s1, rel, shown)
    assert stats["changed"] == 2
    assert s2.xyz.tolist() == [[2, 2, 2]] and s2.to.tolist() == [6] and s2.was.tolist() == [1]
    assert len(s2.sessions) == 2
    s3, stats = se.record(s2, rel, shown)                   # nothing new: the store stays, no session added
    assert stats["changed"] == 0 and len(s3.sessions) == 2 and s3.xyz.tolist() == [[2, 2, 2]]


def test_record_keeps_an_edit_the_release_already_has():
    xyz, rel = _vol()
    cur = rel.copy()
    cur[4, 4, 4] = 3
    s1, _ = se.record(se.empty(xyz.shape), rel, cur)
    rebuilt = cur.copy()                                    # a later release built with the edit
    shown = rebuilt.copy()
    se.apply_kji(shown, s1)
    s2, stats = se.record(s1, rebuilt, shown)
    assert stats["changed"] == 0 and s2.xyz.tolist() == [[4, 4, 4]]        # still the author's word


def test_apply_in_the_build_matches_the_editor():
    xyz, rel = _vol()
    xyz[:, :, 0] = 7
    rel[0] = 7
    cur = rel.copy()
    cur[6, 1:5, 2:9] = 2
    cur[7, 1, 2] = se.AIR
    store, _ = se.record(se.empty(xyz.shape), rel, cur)
    out, stats = se.apply(xyz.copy(), store)
    want = cur.copy()
    want[want == se.AIR] = 0
    assert np.array_equal(out, want.transpose(2, 1, 0))
    assert stats == {"voxels": 29, "changed": 29, "partial": 0}
    bad, stats = se.apply(np.ones((3, 3, 3), np.uint8), store)
    assert "skipped" in stats and bad.sum() == 27


def test_apply_never_writes_over_the_partial_scan():
    xyz, rel = _vol()
    cur = rel.copy()
    cur[0, 1, 1] = 3
    store, _ = se.record(se.empty(xyz.shape), rel, cur)
    later = xyz.copy()
    later[:, :, 0] = 7                                       # a rebuild found a longer partial scan
    out, stats = se.apply(later, store)
    assert out[1, 1, 0] == 7 and stats["partial"] == 1 and stats["changed"] == 0


def test_save_load_roundtrip_and_summary(tmp_path):
    xyz, rel = _vol()
    cur = rel.copy()
    cur[3, 2:4, 2:4] = 5
    cur[25, 10, 10] = 6
    store, _ = se.record(se.empty(xyz.shape, release="2026-12-02"), rel, cur, {"note": "two fixes"})
    path = se.save("DUB_1", store, tmp_path, spacing=SPACING)
    back = se.load("DUB_1", tmp_path)
    assert np.array_equal(back.xyz, store.xyz) and np.array_equal(back.to, store.to)
    assert np.array_equal(back.was, store.was) and back.shape == xyz.shape and back.release == "2026-12-02"
    assert back.sessions == store.sessions
    doc = json.loads(path.with_suffix(".json").read_text())
    assert doc["case"] == "DUB_1" and doc["voxels"] == 5
    assert {(c["from"], c["to"]): c["voxels"] for c in doc["changes"]} == {("Healthy wood", "Crack"): 4,
                                                                           ("Healthy wood", "Insect damage"): 1}
    assert len(doc["regions"]) == 2
    assert se.load("DUB_2", tmp_path) is None


def test_regions_group_nearby_voxels_and_drop_reverts_one():
    xyz, rel = _vol((40, 40, 120))
    cur = rel.copy()
    cur[10:14, 5:8, 5:8] = 5                                 # 36 voxels of crack
    cur[100:102, 30:32, 30:32] = 2                           # 8 voxels of knot, 36 mm further along
    store, _ = se.record(se.empty(xyz.shape), rel, cur)
    regs = se.regions(store, SPACING)
    assert [r["voxels"] for r in regs] == [36, 8]
    assert regs[0]["changes"] == [[1, 5, 36]] and regs[1]["changes"] == [[1, 2, 8]]
    assert regs[0]["bbox_xyz"] == [[5, 7], [5, 7], [10, 13]]
    assert regs[0]["length_mm"] == pytest.approx(1.6)
    kept = se.drop(store, regs[1]["entries"])
    assert kept.to.tolist() == [5] * 36


def test_piece_whole_3d_component_beyond_the_first_box():
    _, lab = _vol((30, 30, 400))
    lab[20:380, 15, 15] = 5                                  # a crack 144 mm along the log, one voxel thick
    lab[200, 15, 16] = 5
    lab[50, 3, 3] = 5                                        # another crack piece, not connected
    sl, mask = se.piece(lab, (100, 15, 15), max_voxels=10_000, spacing_kji=SPACING[::-1])
    full = np.zeros(lab.shape, bool)
    full[sl] = mask
    assert full.sum() == 361 and not full[50, 3, 3] and full[200, 15, 16]


def test_piece_too_large_and_plane_only():
    _, lab = _vol((30, 30, 40))
    with pytest.raises(se.TooLarge):
        se.piece(lab, (10, 10, 10), max_voxels=500, spacing_kji=SPACING[::-1])        # the wood is the whole log
    lab[5:30, 4:9, 4:9] = 3                                  # a rot column 25 slices long
    sl, mask = se.piece(lab, (12, 6, 6), max_voxels=500, spacing_kji=SPACING[::-1], plane_axis=0)
    full = np.zeros(lab.shape, bool)
    full[sl] = mask
    assert full.sum() == 25 and full[12].sum() == 25          # this slice only


def test_piece_air_and_background_are_one_class():
    _, lab = _vol((20, 20, 20))
    lab[5, 5, 5:8] = 0
    lab[5, 5, 8:10] = se.AIR                                  # air the author painted next to a release gap
    sl, mask = se.piece(lab, (5, 5, 6), max_voxels=100, spacing_kji=SPACING[::-1])
    assert mask.sum() == 5
