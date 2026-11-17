"""Choosing a rot level per object, carrying old decisions, and writing the choice into labels."""
import json

import numpy as np

from wood_seg.annotation.rot import levels as L
from wood_seg.annotation.rot.apply_levels import apply_levels, component_overrides
from wood_seg.annotation.rot.choose import log_level, object_choices, resolve


def _rec(case, k, kinds=(), vol=None, samples=(), shell=None):
    return {"id": f"{case}:r{k}", "case": case, "k": k, "kinds": list(kinds),
            "vol_mm3": vol or {"core": 10.0, "wide": 20.0}, "samples": list(samples),
            "shell": shell or {"knot": 0.0, "wood": 1.0}, "bbox": [[0, 10], [0, 10], [0, 10]]}


def test_log_level_is_the_latest_named_level():
    docs = [{"kind": "rot", "exported_at": "1", "levels": {"dub_1": "core"}},
            {"kind": "rot", "exported_at": "2", "levels": {"dub_1": "bogus"}},
            {"kind": "rot", "exported_at": "3", "levels": {"DUB_2": "soft"}}]
    assert log_level(docs, "dub_1", "wide") == "core"
    assert log_level(docs, "DUB_9", "wide") == "wide"


def test_resolve_precedence_and_soft_fallback():
    recs = [_rec("T", 1), _rec("T", 2, kinds=["small_knot_core"]), _rec("T", 3), _rec("T", 4)]
    user = {"T:r1": "soft", "T:r3": "log"}
    over = {"T:r4": "not rot"}
    out = resolve(recs, "core", user, over)
    assert out == {"T:r1": "wide", "T:r2": "not rot", "T:r3": "core", "T:r4": "not rot"}


def test_choices_of_an_old_revision_move_by_sample_voxels(tmp_path):
    shape = (10, 10, 10)
    lab = np.zeros(shape, np.int32)
    lab[2:5, 2:5, 2:5] = 7                                   # the object is now number 7
    old_samples = np.ravel_multi_index(np.nonzero(lab == 7), shape)[:5].tolist()
    (tmp_path / "old1.json").write_text(json.dumps([_rec("T", 1, samples=old_samples)]))
    docs = [{"kind": "rot", "exported_at": "1", "revs": {"T": "old1"}, "objects": {"T:r1": "core"}},
            {"kind": "rot", "exported_at": "2", "revs": {"T": "new"}, "objects": {"T:r9": "wide"}}]
    out = object_choices("T", docs, "new", lab, tmp_path)
    assert out == {"T:r7": "core", "T:r9": "wide"}


def test_apply_grows_and_drops_but_never_touches_protected_voxels():
    final = np.ones((6, 6, 6), np.uint8)
    final[1:3, 1:3, 1:3] = 3                                 # step-1 rot = core
    levels = np.zeros(final.shape, np.uint8)
    levels[1:3, 1:3, 1:3] = L.CORE
    levels[3, 1:3, 1:3] = L.WIDE
    lab = (levels > 0).astype(np.int32)
    v0 = final.copy()
    v0[3, 1:3, 1:3] = 3
    v1 = final.copy()
    v1[3, 1:3, 1:3] = 2                                      # the other model says knot there
    rec = _rec("T", 1)
    prot = np.zeros(final.shape, bool)
    prot[3, 1, 1] = True
    wide = apply_levels(final, [v0, v1], levels, lab, [rec], {"T:r1": "wide"}, prot)
    assert wide[3, 2, 2] == 3 and wide[3, 1, 1] == 1
    gone = apply_levels(wide, [v0, v1], levels, lab, [rec], {"T:r1": "not rot"}, prot)
    assert (gone[1:3, 1:3, 1:3] == 1).all()                  # both models said rot: the shell's class, wood
    assert gone[3, 2, 2] == 2                                # one model said rot: the other one's knot


def test_component_overrides_from_earlier_decisions():
    lab = np.zeros((8, 8, 8), np.int32)
    lab[1:4, 1:4, 1:4] = 1
    lab[5:7, 5:7, 5:7] = 2
    comp = {3: np.zeros(lab.shape, np.int32), 6: np.zeros(lab.shape, np.int32)}
    comp[3][1:4, 1:4, 1:3] = 4                               # rot component 4 covers 2/3 of object 1
    comp[6][5:7, 5:7, 5:6] = 9                               # an insect component the user relabelled
    human = {"T|3|4": {"decision": "delete"}, "T|6|9": {"decision": "relabel", "cls": 3}}
    recs = [_rec("T", 1), _rec("T", 2)]
    over, prot = component_overrides(recs, lab, comp, human, "T")
    assert over == {"T:r1": "not rot"}
    assert prot[5, 5, 5] and not prot[6, 6, 6]
    assert prot[2, 2, 2] and not prot[2, 2, 3]                 # rot you deleted is never added back


def test_objects_the_filter_deleted_are_proposed_not_rot():
    from wood_seg.annotation.rot.apply_levels import deleted_by_default
    from wood_seg.annotation.rot.levels import propose_object

    lab = np.zeros((8, 8, 8), np.int32)
    lab[1:4, 1:4, 1:4] = 1
    lab[5:7, 5:7, 5:7] = 2
    lab[1:3, 5:7, 1:3] = 3
    comp = np.zeros(lab.shape, np.int32)
    comp[1:4, 1:4, 1:4] = 4                                  # filter delete
    comp[5:7, 5:7, 5:7] = 5                                  # filter keep
    comp[1:3, 5:7, 1:3] = 6                                  # your delete: handled as "earlier", not here
    decisions = {"T|3|4": {"decision": "delete", "source": "filter"}, "T|3|5": {"decision": "keep", "source": "filter"},
                 "T|3|6": {"decision": "delete", "source": "human"}}
    recs = [_rec("T", 1), _rec("T", 2), _rec("T", 3)]
    assert deleted_by_default(recs, lab, comp, decisions, "T") == {"T:r1"}
    recs[0]["kinds"].append("filter_deleted")
    assert propose_object(recs[0], "wide") == "not rot" and propose_object(recs[1], "wide") == "wide"


def test_apply_takes_crack_only_under_q3():
    final = np.ones((6, 6, 6), np.uint8)
    final[1:4, 1:4, 1:4] = 3
    final[2, 2, 1:4] = 5                                     # the old rule's crack inside the rot
    levels = np.zeros(final.shape, np.uint8)
    levels[1:4, 1:4, 1:4] = L.CORE                           # Q3 voters: all of it is rot
    lab = (levels > 0).astype(np.int32)
    v = np.where(levels > 0, 3, 1).astype(np.uint8)
    rec = _rec("T", 1)
    old = apply_levels(final, [v, v], levels, lab, [rec], {"T:r1": "core"})
    assert (old[2, 2, 1:4] == 5).all()
    q3 = apply_levels(final, [v, v], levels, lab, [rec], {"T:r1": "core"}, grow_into=(1, 2, 3, 5))
    assert (q3[1:4, 1:4, 1:4] == 3).all()


def test_merged_old_objects_take_the_choice_of_most_volume(tmp_path):
    shape = (10, 10, 10)
    lab = np.zeros(shape, np.int32)
    lab[1:9, 1:9, 1:9] = 4                                   # two old objects are now one
    flat = np.ravel_multi_index(np.nonzero(lab == 4), shape)
    old = [_rec("T", 1, samples=flat[:5].tolist(), vol={"core": 5.0, "wide": 50.0}),
           _rec("T", 2, samples=flat[-5:].tolist(), vol={"core": 5.0, "wide": 10.0})]
    (tmp_path / "old1.json").write_text(json.dumps(old))
    docs = [{"kind": "rot", "exported_at": "1", "revs": {"T": "old1"}, "objects": {"T:r1": "core", "T:r2": "not rot"}}]
    assert object_choices("T", docs, "new", lab, tmp_path) == {"T:r4": "core"}


def test_a_small_old_object_does_not_decide_a_much_bigger_new_one(tmp_path):
    # review 2 (2026-10-25): a 0.2 cm3 fragment the user called "not rot" merged into a 27 cm3 decayed-knot cavity, which
    # inherited "not rot"; an old choice carries over only when the old objects cover half of the new object
    shape = (10, 10, 10)
    lab = np.zeros(shape, np.int32)
    lab[1:9, 1:9, 1:9] = 4
    flat = np.ravel_multi_index(np.nonzero(lab == 4), shape)
    old = [_rec("T", 1, samples=flat[:5].tolist(), vol={"core": 5.0, "wide": 10.0})]
    (tmp_path / "old1.json").write_text(json.dumps(old))
    docs = [{"kind": "rot", "exported_at": "1", "revs": {"T": "old1"}, "objects": {"T:r1": "not rot"}}]
    assert object_choices("T", docs, "new", lab, tmp_path, new_wide={"T:r4": 500.0}) == {}
    assert object_choices("T", docs, "new", lab, tmp_path, new_wide={"T:r4": 15.0}) == {"T:r4": "not rot"}
    assert object_choices("T", docs, "new", lab, tmp_path) == {"T:r4": "not rot"}      # no volumes: as before
