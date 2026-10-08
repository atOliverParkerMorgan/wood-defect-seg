import json
import math

import nibabel as nib
import numpy as np
import pytest

from wood_seg.annotation import apply as apply_mod
from wood_seg.annotation import components, consensus, gold, tasks, volumes

WOOD, KNOT, ROT, BARK, CRACK, INSECT = 1, 2, 3, 4, 5, 6


def _log(shape=(24, 24, 16)):
    """A square 'log' filling the volume except a one-voxel background border."""
    v = np.zeros(shape, dtype=np.uint8)
    v[1:-1, 1:-1, :] = WOOD
    return v


def _extract(voters, cls, ct=None):
    cons, _ = consensus.majority_vote(voters, 7)
    ct = np.full(cons.shape, 100, dtype=np.int16) if ct is None else ct
    axis = volumes.infer_log_axis(cons.shape, (0.766, 0.766, 0.4))
    geom = volumes.LogGeometry.from_labels(cons, axis)
    recs, lab = components.extract("c", cls, voters, cons, ct, (0.766, 0.766, 0.4), geom, (100.0, 10.0))
    return recs, lab, cons


def test_majority_vote_ties_go_to_the_lower_class():
    a = np.array([[[1, 2, 2]]], dtype=np.uint8)
    b = np.array([[[2, 1, 2]]], dtype=np.uint8)
    c = np.array([[[2, 1, 6]]], dtype=np.uint8)
    best, agree = consensus.majority_vote([a, b], 7)
    assert best.tolist() == [[[1, 1, 2]]]
    best, agree = consensus.majority_vote([a, b, c], 7)
    assert best.tolist() == [[[2, 1, 2]]]
    assert agree.tolist() == [[[66, 66, 66]]]


def test_infer_log_axis_prefers_the_odd_dimension_then_the_finest_spacing():
    assert volumes.infer_log_axis((512, 512, 286), (0.766, 0.766, 0.4)) == 2
    assert volumes.infer_log_axis((300, 512, 512), (0.4, 0.7, 0.7)) == 0
    assert volumes.infer_log_axis((64, 64, 64), (0.7, 0.4, 0.7)) == 1


def test_components_use_the_union_of_voters_and_report_agreement():
    a, b = _log(), _log()
    a[5:9, 5:9, 4:8] = KNOT            # only voter a
    a[14:18, 14:18, 4:8] = ROT         # both voters
    b[14:18, 14:18, 4:8] = ROT
    knots, _, _ = _extract([a, b], KNOT)
    rots, _, _ = _extract([a, b], ROT)
    assert len(knots) == 1 and len(rots) == 1
    assert knots[0]["vote_mean"] == pytest.approx(0.5)
    assert knots[0]["core_frac"] == 0.0
    assert rots[0]["vote_mean"] == pytest.approx(1.0)
    assert rots[0]["core_frac"] == 1.0
    assert rots[0]["n_vox"] == 64
    assert rots[0]["vol_mm3"] == pytest.approx(64 * 0.766 * 0.766 * 0.4)
    assert rots[0]["shell_wood"] == pytest.approx(1.0)


def test_bark_shell_is_marked_main_and_specks_are_not():
    v = _log()
    v[1, 1:-1, :] = BARK               # one face of the log: the "shell"
    v[12, 12, 8] = BARK                # a speck inside
    recs, _, _ = _extract([v, v.copy()], BARK)
    by_size = sorted(recs, key=lambda r: r["n_vox"])
    assert [r["is_main"] for r in by_size] == [False, True]


def test_gold_match_gives_keep_relabel_and_delete_targets():
    pred = _log()
    pred[3:7, 3:7, 3:7] = KNOT         # gold knot here -> keep
    pred[10:14, 10:14, 3:7] = KNOT     # gold rot here -> relabel to rot
    pred[16:20, 16:20, 3:7] = KNOT     # gold wood here -> delete
    ref = _log()
    ref[3:7, 3:7, 3:7] = KNOT
    ref[10:14, 10:14, 3:7] = ROT
    recs, lab, _ = _extract([pred, pred.copy()], KNOT)
    gold.match(recs, lab, ref, KNOT, voxel_mm3=1.0)
    targets = {tuple(r["bbox"][0]): r["target"] for r in recs}
    assert targets == {(3, 7): "keep", (10, 14): "relabel:3", (16, 20): "delete"}


def test_gold_match_counts_reference_components_no_voter_touched():
    pred = _log()
    ref = _log()
    ref[3:7, 3:7, 3:7] = INSECT
    recs, lab, _ = _extract([pred, pred.copy()], INSECT)
    stats = gold.match(recs, lab, ref, INSECT, voxel_mm3=1.0)
    assert stats["gold_components"] == 1 and stats["missed_components"] == 1
    assert stats["missed_mm3"] == 64


def _rec(i, cls=KNOT, vol=10.0, core=1.0):
    return {"id": f"c|{cls}|{i}", "case": "c", "cls": cls, "cls_name": "Knot", "k": i, "vol_mm3": vol,
            "log_vol": math.log10(vol), "along_log_mm": 1.0, "cross_mm": 1.0, "r_norm": 0.5,
            "core_frac": core, "is_main": False}


def test_select_defaults_queue_the_uncertain_and_audit_the_confident():
    recs = [_rec(1, vol=0.2), _rec(2), _rec(3), _rec(4)] + [_rec(10 + i) for i in range(10)]
    probs = {"c|2|2": 0.95, "c|2|3": 0.05, "c|2|4": 0.5}
    probs.update({f"c|2|{10 + i}": 0.99 for i in range(10)})
    task_list, defaults, summary = tasks.select(recs, probs, audit_min=2, audit_rate=0.0)
    assert defaults["c|2|1"] == {"decision": "delete", "source": "too-small"}
    assert defaults["c|2|2"]["decision"] == "keep"
    assert defaults["c|2|3"]["decision"] == "delete"
    whys = {t["id"]: t["why"] for t in task_list}
    assert whys["c|2|4"] == "uncertain"
    assert sum(1 for w in whys.values() if w == "audit") == 2
    assert summary["per_class"]["2"]["queued_uncertain"] == 1


def test_select_without_a_filter_falls_back_to_the_majority_vote_and_queues_everything():
    recs = [_rec(1, core=0.0), _rec(2, core=0.5)]
    task_list, defaults, _ = tasks.select(recs, None)
    assert defaults["c|2|1"]["decision"] == "delete"
    assert defaults["c|2|2"]["decision"] == "keep"
    assert {t["why"] for t in task_list} == {"uncertain"}


def test_select_policy_uses_the_majority_vote_for_classes_the_filter_did_not_earn():
    knot, crack = _rec(1, cls=KNOT, core=0.0), _rec(2, cls=CRACK, core=0.0)
    probs = {knot["id"]: 0.97, crack["id"]: 0.97}
    task_list, defaults, _ = tasks.select([knot, crack], probs, policy={KNOT: True, CRACK: False})
    assert defaults[knot["id"]]["source"] == "filter" and defaults[knot["id"]]["decision"] == "keep"
    assert defaults[crack["id"]]["source"] == "majority" and defaults[crack["id"]]["decision"] == "delete"
    assert [t["id"] for t in task_list if t["why"] == "uncertain"] == [crack["id"]]


def test_select_queues_only_review_classes_but_audits_every_class():
    recs = [_rec(i, cls=KNOT) for i in range(1, 6)] + [_rec(i, cls=INSECT) for i in range(6, 9)]
    task_list, defaults, summary = tasks.select(recs, None, review_classes=[INSECT], audit_min=1, audit_rate=0.0)
    by = {(t["cls"], t["why"]) for t in task_list}
    assert (INSECT, "uncertain") in by and (KNOT, "uncertain") not in by
    assert sum(1 for t in task_list if t["cls"] == KNOT and t["why"] == "audit") == 1
    assert all(r["id"] in defaults for r in recs)


def test_use_filter_requires_beating_the_majority_vote():
    from wood_seg.annotation.classifier import use_filter_for

    good = {"n": 100, "auc": 0.9, "accuracy": 0.83, "majority_vote_accuracy": 0.79}
    assert use_filter_for(good)
    assert not use_filter_for({**good, "accuracy": 0.70})
    assert not use_filter_for({**good, "auc": 0.3})
    assert not use_filter_for({**good, "n": 10})


def test_merge_precedence_and_conflicts_with_a_confident_filter():
    defaults = {
        "a": {"decision": "keep", "source": "filter", "p_keep": 0.5},
        "b": {"decision": "keep", "source": "filter", "p_keep": 0.95},
        "c": {"decision": "delete", "source": "filter", "p_keep": 0.4},
    }
    agent = [
        {"id": "a", "verdict": "delete", "confidence": 0.9, "backend": "claude"},
        {"id": "b", "verdict": "delete", "confidence": 0.9, "backend": "claude"},
        {"id": "c", "verdict": "keep", "confidence": 0.3, "backend": "claude"},
    ]
    human = {"c": {"decision": "relabel", "cls": ROT}}
    out = apply_mod.merge(defaults, agent, human)
    assert out["a"]["decision"] == "delete" and out["a"]["source"] == "agent:claude"
    assert out["b"]["decision"] == "keep" and out["b"]["conflict"] == "delete"
    assert out["c"] == {"decision": "relabel", "cls": ROT, "source": "human"}


def test_build_keeps_minority_components_deletes_to_wood_and_relabels():
    a, b = _log(), _log()
    a[3:7, 3:7, 3:7] = KNOT            # minority knot, will be kept
    a[10:14, 10:14, 3:7] = KNOT        # majority knot, will be deleted
    b[10:14, 10:14, 3:7] = KNOT
    a[16:20, 16:20, 3:7] = CRACK       # majority crack, will become rot
    b[16:20, 16:20, 3:7] = CRACK
    voters = [a, b]
    cons, _ = consensus.majority_vote(voters, 7)
    recs = _extract(voters, KNOT)[0] + _extract(voters, CRACK)[0]
    decisions = {}
    for r in recs:
        start = r["bbox"][0][0]
        decisions[r["id"]] = ({"decision": "keep"} if start == 3 else
                              {"decision": "delete"} if start == 10 else {"decision": "relabel", "cls": ROT})
    final, prov = apply_mod.build(voters, cons, recs, decisions)
    assert (final[3:7, 3:7, 3:7] == KNOT).all()
    assert (final[10:14, 10:14, 3:7] == WOOD).all()
    assert (final[16:20, 16:20, 3:7] == ROT).all()
    assert final[0, 0, 0] == 0
    assert sum(p["components"] for p in prov) == 3


def test_render_writes_an_image(tmp_path):
    pytest.importorskip("matplotlib")
    from wood_seg.annotation import render

    a = _log()
    a[8:12, 8:12, 5:9] = INSECT
    ct = np.random.default_rng(0).normal(100, 10, a.shape).astype(np.float32)
    recs, lab, cons = _extract([a, a.copy()], INSECT, ct=ct)
    out = render.render(ct, cons, lab, recs[0], (0.766, 0.766, 0.4), 2, (60.0, 140.0),
                        tmp_path / render.image_name(recs[0]))
    assert out.exists() and out.stat().st_size > 1000


def test_case_and_apply_commands_end_to_end(tmp_path):
    pytest.importorskip("matplotlib")
    from typer.testing import CliRunner

    from wood_seg.annotation.cli import app

    teacher, student = _log(), _log()
    teacher[5:9, 5:9, 4:8] = KNOT
    student[5:9, 5:9, 4:8] = KNOT
    student[14:18, 14:18, 4:8] = INSECT
    ct = np.random.default_rng(1).normal(100, 10, teacher.shape).astype(np.int16)
    paths = {}
    for name, arr in (("teacher", teacher), ("student", student), ("ct", ct)):
        paths[name] = tmp_path / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(arr, np.diag([0.766, 0.766, 0.4, 1.0])), str(paths[name]))
    out = tmp_path / "cases"
    r = CliRunner().invoke(app, ["case", "--case", "T", "--voter", str(paths["teacher"]), "--voter",
                                 str(paths["student"]), "--ct", str(paths["ct"]), "--out", str(out),
                                 "--filter", str(tmp_path / "missing.joblib")])
    assert r.exit_code == 0, r.output
    case_dir = out / "T"
    doc = json.loads((case_dir / "tasks.json").read_text())
    assert {t["cls"] for t in doc["tasks"]} == {KNOT, INSECT}
    assert all((case_dir / t["image"]).exists() for t in doc["tasks"])
    first = volumes.load(case_dir / "final" / "T.nii.gz").data
    assert (first[14:18, 14:18, 4:8] == WOOD).all()          # minority insect deleted by default

    insect = next(t for t in doc["tasks"] if t["cls"] == INSECT)
    (case_dir / "human.json").write_text(json.dumps({"decisions": {insect["id"]: {"decision": "keep"}}}))
    r = CliRunner().invoke(app, ["apply", str(case_dir), "--human", str(case_dir / "human.json")])
    assert r.exit_code == 0, r.output
    final = volumes.load(case_dir / "final" / "T.nii.gz").data
    assert (final[14:18, 14:18, 4:8] == INSECT).all()        # a human keep restores it
    assert (case_dir / "final" / "T.seg.nrrd").exists()

    r = CliRunner().invoke(app, ["review-queue", "--cases-root", str(out), "--out", str(tmp_path / "review")])
    assert r.exit_code == 0, r.output
    page = (tmp_path / "review" / "tasks.js").read_text()
    assert page.startswith("window.REVIEW = ") and "no agent decision" in page

    r = CliRunner().invoke(app, ["review-queue", "--cases-root", str(out), "--out", str(tmp_path / "rv2"),
                                 "--classes", "Insect damage"])
    assert r.exit_code == 0, r.output
    kept = json.loads((tmp_path / "rv2" / "tasks.js").read_text()[len("window.REVIEW = "):].rstrip().rstrip(";"))
    assert {(t["cls"], t["why"]) for t in kept["tasks"]} <= {(INSECT, "uncertain"), (KNOT, "audit")}
    assert any(t["cls"] == INSECT for t in kept["tasks"])


def _case_fixture(tmp_path):
    """The synthetic log of the end-to-end test, run through `case`; returns (runner, app, case_dir)."""
    from typer.testing import CliRunner

    from wood_seg.annotation.cli import app

    teacher, student = _log(), _log()
    teacher[5:9, 5:9, 4:8] = KNOT
    student[5:9, 5:9, 4:8] = KNOT
    student[14:18, 14:18, 4:8] = INSECT
    ct = np.random.default_rng(1).normal(100, 10, teacher.shape).astype(np.int16)
    paths = {}
    for name, arr in (("teacher", teacher), ("student", student), ("ct", ct)):
        paths[name] = tmp_path / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(arr, np.diag([0.766, 0.766, 0.4, 1.0])), str(paths[name]))
    runner = CliRunner()
    r = runner.invoke(app, ["case", "--case", "T", "--voter", str(paths["teacher"]), "--voter",
                            str(paths["student"]), "--ct", str(paths["ct"]), "--out", str(tmp_path / "cases"),
                            "--filter", str(tmp_path / "missing.joblib")])
    assert r.exit_code == 0, r.output
    return runner, app, tmp_path / "cases" / "T"


def test_final_labels_get_ignore_outside_valid_range(tmp_path):
    pytest.importorskip("matplotlib")
    runner, app, case_dir = _case_fixture(tmp_path)
    (case_dir / "valid_range.json").write_text(json.dumps({"axis": 2, "n_slices": 16, "start": 3, "end": 13}))
    r = runner.invoke(app, ["apply", str(case_dir)])
    assert r.exit_code == 0, r.output
    final = volumes.load(case_dir / "final" / "T.nii.gz").data
    assert (final[..., :3] == 7).all() and (final[..., 13:] == 7).all()
    assert not (final[..., 3:13] == 7).any()
    prov = json.loads((case_dir / "final" / "provenance.json").read_text())
    assert prov["class_volume_mm3"]["Ignore (partial scan)"] > 0


def test_review_queue_skips_items_outside_range(tmp_path):
    pytest.importorskip("matplotlib")
    runner, app, case_dir = _case_fixture(tmp_path)
    # the insect and knot components span z 4:8; a range starting at 10 puts them all outside
    (case_dir / "valid_range.json").write_text(json.dumps({"axis": 2, "n_slices": 16, "start": 10, "end": 16}))
    out = tmp_path / "review"
    r = runner.invoke(app, ["review-queue", "--cases-root", str(case_dir.parent), "--out", str(out)])
    assert r.exit_code == 0, r.output
    page = json.loads((out / "tasks.js").read_text()[len("window.REVIEW = "):].rstrip().rstrip(";"))
    assert page["tasks"] == []
    # positive control: a range that contains the components keeps them
    (case_dir / "valid_range.json").write_text(json.dumps({"axis": 2, "n_slices": 16, "start": 2, "end": 14}))
    r = runner.invoke(app, ["review-queue", "--cases-root", str(case_dir.parent), "--out", str(out)])
    page = json.loads((out / "tasks.js").read_text()[len("window.REVIEW = "):].rstrip().rstrip(";"))
    assert {t["cls"] for t in page["tasks"]} >= {INSECT}


def test_apply_reads_a_case_local_human_file(tmp_path):
    pytest.importorskip("matplotlib")
    runner, app, case_dir = _case_fixture(tmp_path)
    tasks_doc = json.loads((case_dir / "tasks.json").read_text())
    insect = next(t for t in tasks_doc["tasks"] if t["cls"] == INSECT)
    (case_dir / "human_decisions.json").write_text(json.dumps({"decisions": {insect["id"]: {"decision": "keep"}}}))
    r = runner.invoke(app, ["apply", str(case_dir)])
    assert r.exit_code == 0, r.output
    final = volumes.load(case_dir / "final" / "T.nii.gz").data
    assert (final[14:18, 14:18, 4:8] == INSECT).all()
