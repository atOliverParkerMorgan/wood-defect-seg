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
