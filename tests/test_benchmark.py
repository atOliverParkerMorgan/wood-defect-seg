"""Benchmark folds, scoring and the architecture option for experiments."""
import math

import numpy as np
import pytest

from wood_seg.data.splits import build_benchmark_splits
from wood_seg.evaluation import benchmark as bm


def test_benchmark_splits_hold_out_one_gold_log_then_train_on_logs_only():
    ids = ["DUB_10", "DUB_12", "dub_1_part0", "dub_1_part1", "dub_37_part0"]
    s = build_benchmark_splits(ids)
    assert len(s) == 3
    assert s[0] == {"train": ["DUB_10", "DUB_12", "dub_37_part0"], "val": ["dub_1_part0", "dub_1_part1"]}
    assert s[1]["val"] == ["dub_37_part0"] and "DUB_10" in s[1]["train"] and "dub_1_part0" in s[1]["train"]
    assert s[2] == {"train": ["DUB_10", "DUB_12"], "val": ["dub_1_part0", "dub_1_part1", "dub_37_part0"]}
    with pytest.raises(ValueError):
        build_benchmark_splits(["DUB_10"])


def _vols():
    gold = np.zeros((40, 40, 20), np.uint8)
    gold[5:35, 5:35] = 1
    gold[10:20, 10:20, 5:15] = 2                     # a knot
    gold[25:27, 10:30, 2:18] = 5                     # a crack sheet
    gold[30, 30, 5:10] = 6                           # a gallery
    return gold


def test_score_case_counts_and_detection():
    gold = _vols()
    pred = gold.copy()
    pred[10:20, 10:15, 5:15] = 1                     # half the knot missed
    pred[5, 5, 5:12] = 6                             # a false gallery
    s = bm.score_case(pred, gold, (0.8, 0.8, 0.4), 2)
    tp, fp, fn = s["2"]["dice"]
    assert tp == 10 * 5 * 10 and fp == 0 and fn == 10 * 5 * 10
    assert s["5"]["dice"] == [2 * 20 * 16, 0, 0] and s["5"]["cl"][1] > 0
    assert s["detect"] == {"gold": 1, "found": 1, "pred": 2, "true": 1}


def test_summary_pools_parts_and_keeps_absent_classes_out_of_mean_present():
    gold = _vols()
    no_insect = gold.copy()
    no_insect[no_insect == 6] = 1
    pred_b = no_insect.copy()
    pred_b[6, 6, 6:12] = 6                           # insect predicted where the gold has none
    cases = {"a_part0": bm.score_case(gold, gold, (0.8, 0.8, 0.4), 2),
             "a_part1": bm.score_case(gold, gold, (0.8, 0.8, 0.4), 2),
             "b_part0": bm.score_case(pred_b, no_insect, (0.8, 0.8, 0.4), 2)}
    s = bm.summarize(cases)
    assert s["logs"] == ["a", "b"]
    assert s["per_log"]["a"]["Knot"]["dice"] == 1.0
    assert s["per_log"]["b"]["Insect damage"]["dice"] == 0.0 and not s["per_log"]["b"]["Insect damage"]["present"]
    assert s["mean"]["Insect damage"]["dice"] == 0.5 and s["mean_present"]["Insect damage"]["dice"] == 1.0
    assert s["absent_fp_vox"]["Insect damage"] == {"b": 6}
    assert s["insect_detection_pooled"]["recall"] == 1.0 and s["insect_detection_pooled"]["precision"] == 2 / 3
    assert "| a" not in bm.table({"m": {"summary": s}}) and "| m |" in bm.table({"m": {"summary": s}})


def test_bootstrap_interval_brackets_the_mean():
    lo, hi = bm.bootstrap([0.6, 0.7, 0.8, 0.9, 1.0])
    assert lo < 0.8 < hi
    assert all(math.isnan(x) for x in bm.bootstrap([0.5]))


def test_evaluate_in_parallel_matches_serial(tmp_path):
    import nibabel as nib

    gold = _vols()
    pred = gold.copy()
    pred[10:20, 10:15, 5:15] = 1
    for d in ("gold", "pred"):
        (tmp_path / d).mkdir()
    for case, p in (("a_part0", gold), ("a_part1", pred), ("b_part0", pred)):
        for d, v in (("gold", gold), ("pred", p)):
            nib.save(nib.Nifti1Image(v, np.diag([0.8, 0.8, 0.4, 1.0])), str(tmp_path / d / f"{case}.nii.gz"))
    serial = bm.evaluate(tmp_path / "pred", tmp_path / "gold")
    parallel = bm.evaluate(tmp_path / "pred", tmp_path / "gold", workers=2)
    assert list(parallel["cases"]) == ["a_part0", "a_part1", "b_part0"]
    assert parallel["cases"] == serial["cases"] and parallel["summary"]["logs"] == ["a", "b"]


def _result(knot, gold="gold_v8", logs=("a", "b", "c")):
    per_log = {lg: {c: {"dice": 0.9, "present": True} for c in bm.CLASSES.values()} for lg in logs}
    for lg, d in knot.items():
        per_log[lg]["Knot"]["dice"] = d
    per_log["c"]["Insect damage"]["present"] = False           # a log without insect damage in the gold
    return {"gold_dir": gold, "summary": {"logs": sorted(per_log), "per_log": per_log}}


def test_paired_differences_are_per_log_signed_and_over_common_logs():
    base = _result({"a": 0.5, "b": 0.6, "c": 0.7, "d": 0.1}, logs=("a", "b", "c", "d"))
    other = _result({"a": 0.6, "b": 0.7, "c": 0.65})
    p = bm.paired(base, other)
    assert p["logs"] == ["a", "b", "c"]                         # d was scored for one model only
    k = p["classes"]["Knot"]
    assert k["diff"] == pytest.approx({"a": 0.1, "b": 0.1, "c": -0.05})
    assert k["mean"] == pytest.approx(0.05) and (k["better"], k["worse"]) == (2, 1)
    assert k["ci95"][0] <= k["mean"] <= k["ci95"][1]
    assert sorted(p["classes"]["Insect damage"]["diff"]) == ["a", "b"]   # c has none in the gold
    m = p["mean_1_6"]["diff"]
    assert m["a"] == pytest.approx(0.1 / 6) and m["c"] == pytest.approx(-0.05 / 5)


def test_paired_refuses_results_scored_against_different_golds():
    with pytest.raises(ValueError, match="gold"):
        bm.paired(_result({"a": 0.5}), _result({"a": 0.6}, gold="hand"))


def test_compare_table_rows_are_other_minus_base():
    t = bm.compare_table("b01", _result({"a": 0.5, "b": 0.6, "c": 0.7}),
                         {"b05": _result({"a": 0.6, "b": 0.7, "c": 0.65})})
    row = [r for r in t.splitlines() if r.startswith("| b05 - b01 |")][0]
    assert "+0.050" in row and "2/1" in row


def test_architecture_setting_and_alias_source(tmp_path, monkeypatch):
    from wood_seg import config
    from wood_seg.training import register

    (tmp_path / "training.yaml").write_text("architecture: primus_v2m\nnum_epochs: 2\n")
    monkeypatch.setenv("WOODSEG_CONFIG_DIR", str(tmp_path))
    assert config.load_settings().train.architecture == "primus_v2m"
    assert register.base_class_for("resenc") == ("nnUNetTrainerWoodDefect", "nnUNetTrainerWoodDefect")
    assert register.base_class_for("primus_v2m") == ("nnUNetTrainerWoodDefectArch", "nnUNetTrainerWoodDefectPrimusV2M")
    with pytest.raises(ValueError):
        register.base_class_for("swin")
    src = register.alias_source("nnUNetTrainerWoodDefect_b03", "nnUNetTrainerWoodDefectArch", "nnUNetTrainerWoodDefectPrimusV2M")
    assert "from nnunetv2.training.nnUNetTrainer.variants.nnUNetTrainerWoodDefectArch import nnUNetTrainerWoodDefectPrimusV2M" in src
    assert "class nnUNetTrainerWoodDefect_b03(nnUNetTrainerWoodDefectPrimusV2M):" in src
    # the alias of a ResEnc experiment is byte-identical to the one written before architectures existed
    old = ('"""Auto-generated wood-seg experiment alias — do not edit by hand."""\n'
           "from nnunetv2.training.nnUNetTrainer.variants.nnUNetTrainerWoodDefect import nnUNetTrainerWoodDefect\n\n\n"
           "class nnUNetTrainerWoodDefect_e02_baseline(nnUNetTrainerWoodDefect):\n    pass\n")
    assert register.alias_source("nnUNetTrainerWoodDefect_e02_baseline", "nnUNetTrainerWoodDefect", "nnUNetTrainerWoodDefect") == old


def _barked():
    """A log in a box: bark ring (4) round wood (1), a gallery at the cambium and one deep in the wood."""
    gold = np.zeros((60, 60, 10), np.uint8)
    yy, xx = np.mgrid[:60, :60]
    r = np.hypot(yy - 30, xx - 30)
    gold[r <= 25] = 4
    gold[r <= 21] = 1
    gold[48:50, 29:31, 2:8] = 6                      # at the bark/wood boundary (r ~ 18-20 voxels: inside 5 mm)
    gold[29:31, 29:31, 2:8] = 6                      # at the centre: in the wood
    return gold


def test_ignore_mask_and_label_7_leave_every_count():
    gold = _vols()
    pred = gold.copy()
    pred[10:20, 10:20, 5:15] = 1                     # the whole knot missed ...
    ign = np.zeros(gold.shape, bool)
    ign[10:20, 10:20, 5:15] = True                   # ... but it lies under the ignore mask
    s = bm.score_case(pred, gold, (0.8, 0.8, 0.4), 2, ign)
    assert s["2"]["dice"] == [0, 0, 0] and s["ignored_vox"] == 1000
    g7 = gold.copy()
    g7[:, :, 18:] = 7                                # partial scan end in a log's labels
    p7 = gold.copy()
    p7[:, :, 18:] = 2                                # whatever the model says there does not count
    s7 = bm.score_case(p7, g7, (0.8, 0.8, 0.4), 2)
    assert s7["2"]["dice"][1] == 0 and s7["ignored_vox"] == 40 * 40 * 2


def test_bark_tolerance_forgives_an_inner_bark_offset_that_nsd1_does_not():
    gold = _barked()
    pred = gold.copy()
    yy, xx = np.mgrid[:60, :60]
    r = np.hypot(yy - 30, xx - 30)
    pred[(r > 17) & (r <= 21)] = 4                   # bark line 4 voxels (3.2 mm) deeper, as on a 'deeper' log
    s = bm.summarize({"x_part0": bm.score_case(pred, gold, (0.8, 0.8, 0.8), 2)})
    lg = s["per_log"]["x"]["Bark"]
    assert lg["nsd_tol"] > 0.99 and lg["nsd1"] < 0.8
    assert s["bark_nsd_tol"] == lg["nsd_tol"]


def test_insect_split_by_distance_to_the_bark():
    gold = _barked()
    pred = gold.copy()
    pred[29:31, 29:31, 2:8] = 1                      # the deep gallery missed, the cambium one found
    s = bm.summarize({"x_part0": bm.score_case(pred, gold, (0.8, 0.8, 0.8), 2)})
    row = s["per_log"]["x"]
    assert row["Insect (cambium)"]["dice"] == 1.0 and row["Insect (wood)"]["dice"] == 0.0
    assert row["Insect (cambium)"]["detection"]["recall"] == 1.0
    assert row["Insect (wood)"]["detection"]["gold"] == 1 and row["Insect (wood)"]["detection"]["found"] == 0
    assert s["insect_split"]["Insect (wood)"]["dice"] == 0.0
    t = bm.table({"m": {"summary": s}})
    assert "insect cambium" in t and "| m |" in t


def test_older_results_without_the_new_counts_still_summarise():
    gold = _vols()
    s = bm.score_case(gold, gold, (0.8, 0.8, 0.4), 2)
    for k in ("6c", "6w", "detect_split"):
        s.pop(k)
    s["4"].pop("nsd_tol")
    out = bm.summarize({"a_part0": s})
    assert "insect_split" not in out and math.isnan(out["bark_nsd_tol"])
