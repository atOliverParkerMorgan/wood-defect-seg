"""Dataset v1.0 scripts (scripts/release_v1): the standalone evaluator agrees with bench-eval, the audit statistics,
the conventions notes."""
import importlib.util
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np

from wood_seg.evaluation import benchmark as bm

R = Path(__file__).resolve().parents[1] / "scripts" / "release_v1"


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, R / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _log(seed):
    rng = np.random.default_rng(seed)
    g = np.zeros((50, 50, 12), np.uint8)
    yy, xx = np.mgrid[:50, :50]
    r = np.hypot(yy - 25, xx - 25)
    g[r <= 22] = 4
    g[r <= 18] = 1
    g[20:26, 20:26, 3:9] = 2
    g[10:12, 24:26, 2:10] = 6
    g[24:26, 30:32, 2:10] = 6
    p = g.copy()
    flip = rng.random(g.shape) < 0.03
    p[flip] = rng.integers(1, 7, flip.sum())
    return p, g


def test_standalone_evaluator_matches_bench_eval():
    ev = _mod("evaluate")
    zooms = (0.8, 0.8, 0.5)
    cases_bm, cases_ev = {}, {}
    for i, name in enumerate(("a_part0", "a_part1", "b_part0")):
        p, g = _log(i)
        cases_bm[name] = bm.score_case(p, g, zooms, 2)
        cases_ev[name] = ev.score_case(p, g, zooms)
    s_bm, s_ev = bm.summarize(cases_bm), ev.summarize(cases_ev)
    for c in ("Healthy wood", "Knot", "Bark", "Insect damage"):
        cev = "Insect galleries" if c == "Insect damage" else c
        assert math.isclose(s_bm["mean_present"][c]["dice"], s_ev["classes"][cev]["dice"], rel_tol=1e-9)
        assert math.isclose(s_bm["mean_present"][c]["nsd1"], s_ev["classes"][cev]["nsd1"], rel_tol=1e-9)
    assert math.isclose(s_bm["bark_nsd_tol"], s_ev["classes"]["Bark"]["nsd_4.5mm"], rel_tol=1e-9)
    assert math.isclose(s_bm["insect_detection_pooled"]["f1"], s_ev["insect_detection"]["f1"], rel_tol=1e-9)
    for k in ("Insect (cambium)", "Insect (wood)"):
        assert math.isclose(s_bm["insect_split"][k]["dice"], s_ev["classes"][k]["dice"], rel_tol=1e-9)


def test_audit_statistics():
    an = _mod("audit_analyze")
    assert an.wilson(0, 0) == [math.nan, math.nan] or all(math.isnan(x) for x in an.wilson(0, 0))
    lo, hi = an.wilson(90, 100)
    assert 0.82 < lo < 0.84 and 0.94 < hi < 0.95
    assert an.kappa([(1, 1), (2, 2), (1, 1), (2, 2)]) == 1.0
    # perfect answers: overall accuracy and every recall 1
    rows = [(h, h) for h in an.CLS for _ in range(10)]
    w = {h: 1 / 6 for h in an.CLS}
    s = an.stratified(rows, w, True)
    assert s["overall_accuracy"] == 1.0 and all(v["value"] == 1.0 for v in s["recall"].values())
    # one wood point in ten answered Rot: rot recall falls because wood carries most of the weight
    rows = [(1, 3 if i == 0 else 1) for i in range(10)] + [(h, h) for h in (2, 3, 4, 5, 6) for _ in range(10)]
    w = {1: 0.9, 2: 0.02, 3: 0.02, 4: 0.02, 5: 0.02, 6: 0.02}
    s = an.stratified(rows, w, True)
    assert math.isclose(s["overall_accuracy"], 0.91, abs_tol=1e-9)
    assert math.isclose(s["recall"]["Rot"]["value"], 0.02 / (0.02 + 0.09), abs_tol=1e-4)


def test_audit_analyze_end_to_end():
    an = _mod("audit_analyze")
    key = {"strata": {"log:1": {"N_vox": 900, "n": 2}, "log:2": {"N_vox": 100, "n": 2}, "gold:1": {"N_vox": 5, "n": 1}},
           "points": {"p001": {"kind": "log", "label": 1, "hand": None, "repeat": True},
                      "p002": {"kind": "log", "label": 1, "hand": None, "repeat": False},
                      "p003": {"kind": "log", "label": 2, "hand": None, "repeat": False},
                      "p004": {"kind": "log", "label": 2, "hand": None, "repeat": False},
                      "p005": {"kind": "gold", "label": 1, "hand": 2, "repeat": False}}}
    ans = {("p001", 1): {"answer": 1, "ms": 3000}, ("p002", 1): {"answer": "unsure", "ms": 4000},
           ("p003", 1): {"answer": 2, "ms": 5000}, ("p004", 1): {"answer": 1, "ms": 2000},
           ("p005", 1): {"answer": 1, "ms": 1000}, ("p001", 2): {"answer": 1, "ms": 1000}}
    r = an.analyze(key, ans)
    p = r["logs"]["precision"]
    assert p["Healthy wood"]["n"] == 2 and p["Healthy wood"]["unsure"] == 1 and p["Healthy wood"]["precision_sure"] == 1.0
    assert p["Knot"]["agree"] == 1 and p["Knot"]["precision_sure"] == 0.5
    assert r["gold"]["agree_v9"] == 1 and r["gold"]["agree_hand"] == 0
    assert r["repeat"]["n"] == 1 and r["repeat"]["same"] == 1
    assert "Point audit" in an.markdown(r)


def test_convention_notes():
    cv = _mod("conventions")
    n = cv.notes([{"log": "DUB_23", "inner_bark_offset_mm": 3.0, "seam_class": "Background (air)", "bark_rule": "default",
                   "family": "dried sapwood band"},
                  {"log": "DUB_16", "inner_bark_offset_mm": 0.0, "seam_class": "Insect damage", "bark_rule": "default",
                   "family": "ordinary"},
                  {"log": "DUB_10", "inner_bark_offset_mm": 0.0, "seam_class": "Background (air)", "bark_rule": "default",
                   "family": "ordinary"}])
    assert "inner bark included (3 mm" in n["DUB_23"] and "band is wood" in n["DUB_23"]
    assert n["DUB_16"] == "bark/wood seam = Insect gallery" and n["DUB_10"] == ""


def test_convention_mask_inner_bark_band_and_seam(tmp_path):
    import nibabel as nib

    cv = _mod("conventions")
    yy, xx = np.mgrid[:80, :80]
    r = np.hypot(yy - 40, xx - 40)
    zooms = (0.8, 0.8, 0.8)
    aff = np.diag(list(zooms) + [1.0])
    # DUB_23 (bark.json: deeper_mm 3.0): a bark ring 10 voxels thick over wood
    L = np.zeros((80, 80, 6), np.uint8)
    L[r <= 30] = 4
    L[r <= 20] = 1
    nib.save(nib.Nifti1Image(L, aff), str(tmp_path / "DUB_23.nii.gz"))
    s = cv.mask("DUB_23", tmp_path / "DUB_23.nii.gz", tmp_path / "m")
    m = np.asarray(nib.load(str(tmp_path / "m" / "DUB_23.nii.gz")).dataobj)
    band = (m & cv.INNER) > 0
    assert band.any() and not (band & (L != 4)).any()
    assert r[band[:, :, 3]].max() <= 20 + 3.0 / 0.8 + 1 and s["inner_bark_band_cm3"] > 0 and s["seam_cm3"] == 0
    # DUB_16 (seam.json: Insect damage): a one-voxel seam of insect between the wood and the bark on one side
    L2 = np.zeros((80, 80, 6), np.uint8)
    L2[r <= 30] = 4
    L2[r <= 21] = 6
    L2[r <= 20] = 1
    L2[:, :40][(r[:, :40] > 20) & (r[:, :40] <= 21)] = 4     # the seam only on one half
    nib.save(nib.Nifti1Image(L2, aff), str(tmp_path / "DUB_16.nii.gz"))
    s2 = cv.mask("DUB_16", tmp_path / "DUB_16.nii.gz", tmp_path / "m")
    m2 = np.asarray(nib.load(str(tmp_path / "m" / "DUB_16.nii.gz")).dataobj)
    seam = (m2 & cv.SEAM) > 0
    assert seam.any() and not (seam & (L2 != 6)).any() and s2["seam_cm3"] > 0 and s2["inner_bark_band_cm3"] == 0


def _package(tmp_path, cases):
    """A package-shaped gold/ folder (<part>/labels.nii.gz) and a flat prediction folder."""
    import nibabel as nib
    gold, pred = tmp_path / "gold", tmp_path / "pred"
    pred.mkdir()
    for i, c in enumerate(cases):
        p, g = _log(i)
        (gold / c).mkdir(parents=True)
        aff = np.diag([0.8, 0.8, 0.5, 1.0])
        nib.save(nib.Nifti1Image(g, aff), str(gold / c / "labels.nii.gz"))
        nib.save(nib.Nifti1Image(p, aff), str(pred / f"{c}.nii.gz"))
    return gold, pred


def _run_eval(*args):
    import subprocess
    import sys
    return subprocess.run([sys.executable, str(R / "evaluate.py"), *map(str, args)], capture_output=True, text=True)


def test_evaluate_cli_reads_the_package_layout_and_refuses_missing_predictions(tmp_path):
    import json
    cases = ["a_part0", "a_part1", "b_part0"]
    gold, pred = _package(tmp_path, cases)
    split = tmp_path / "splits.json"
    split.write_text(json.dumps({"test": cases, "cv_stems": [{"fold": 0, "test": ["a"], "train": ["b"]}]}))
    out = tmp_path / "r.json"
    r = _run_eval("--pred", pred, "--ref", gold, "--split", split, "--set", "test", "--out", out)
    assert r.returncode == 0, r.stderr
    assert json.loads(out.read_text())["summary"]["logs"] == ["a", "b"]
    r = _run_eval("--pred", pred, "--ref", gold, "--split", split, "--set", "cv_stems")
    assert r.returncode != 0 and "--fold" in r.stderr
    r = _run_eval("--pred", pred, "--ref", gold, "--split", split, "--set", "cv_stems", "--fold", "0", "--out", out)
    assert r.returncode == 0, r.stderr
    assert sorted(json.loads(out.read_text())["cases"]) == ["a_part0", "a_part1"]
    (pred / "b_part0.nii.gz").unlink()
    r = _run_eval("--pred", pred, "--ref", gold, "--split", split, "--set", "test")
    assert r.returncode != 0 and "b_part0" in r.stderr
    r = _run_eval("--pred", pred, "--ref", gold, "--split", split, "--set", "test", "--allow-missing")
    assert r.returncode == 0 and "WARNING" in r.stdout


def test_mean_dice_interval_belongs_to_the_estimate():
    """5 logs, every class 0.9, Rot present on one log only at 0.1: the class mean is 0.767; the interval of the
    per-log mean (0.84-0.9) used to be printed next to it."""
    ev = _mod("evaluate")
    per_log = {}
    for i in range(5):
        row = {c: {"dice": 0.9, "present": True} for c in ev.CLASSES.values()}
        row["Rot"] = {"dice": 0.1, "present": i == 0}
        per_log[f"L{i}"] = row
    names = sorted(per_log)
    est = ev.class_mean(per_log, names)
    lo, hi = ev.bootstrap_stat(names, lambda ns: ev.class_mean(per_log, ns))
    assert math.isclose(est, (0.9 * 5 + 0.1) / 6)
    assert lo <= est <= hi


def test_log_numbers_are_1_to_31_for_the_whole_logs_and_32_to_36_for_the_gold_logs():
    import json
    d = json.loads((R.parents[1] / "configs" / "log_numbers.json").read_text())["numbers"]
    whole = sorted((k for k in d if k.startswith("DUB_")), key=lambda k: int(k.split("_")[1]))
    gold = sorted((k for k in d if k.startswith("dub_")), key=lambda k: int(k.split("_")[1]))
    assert [d[k] for k in whole] == list(range(1, 32))       # scan order, no gaps
    assert [d[k] for k in gold] == list(range(32, 37))


def test_renumber_text_maps_ids_parts_and_slash_lists_and_leaves_unknown_ids():
    pk = _mod("package")
    ids = {"DUB_2": "log_01", "DUB_4": "log_02", "DUB_10": "log_06", "DUB_16": "log_13", "DUB_17": "log_14",
           "dub_1": "log_32"}
    t = pk.renumber_text
    assert t("logs/DUB_10/ct.nii.gz", ids) == "logs/log_06/ct.nii.gz"
    assert t("dub_1_part0.nii.gz", ids) == "log_32_part0.nii.gz"
    assert t("Insect on DUB_16/17, air elsewhere", ids) == "Insect on log_13/14, air elsewhere"
    assert t("DUB_2/4 and DUB_1 and DUB_100 and DUB_32", ids) == "DUB_2/4 and DUB_1 and DUB_100 and DUB_32".replace(
        "DUB_2/4", "log_01/02")
    assert t("DUB_16/99", ids) == "DUB_16/99"                 # one unknown number: the list stays as written
    assert t("Dataset010 DUB_n", ids) == "Dataset010 DUB_n"


def test_renumber_renames_folders_rewrites_text_and_never_writes_through_a_hard_link(tmp_path):
    import csv
    import json
    pk = _mod("package")
    ids = {"DUB_10": "log_06", "dub_1": "log_32"}
    rel = tmp_path / "release.md"
    rel.write_text("DUB_10 stays in the release")
    out = tmp_path / "pkg"
    (out / "logs" / "DUB_10").mkdir(parents=True)
    (out / "logs" / "DUB_10" / "ct.nii.gz").write_bytes(b"x")
    (out / "gold" / "dub_1_part0").mkdir(parents=True)
    (out / "provenance").mkdir()
    (out / "provenance" / "DUB_10.json").write_text(json.dumps({"case": "DUB_10"}))
    (out / "LABELLING.md").hardlink_to(rel)
    (out / "splits.json").write_text(json.dumps({"train": ["DUB_10"], "test": ["dub_1_part0"]}))
    pk.renumber(out, ids, {"stems": {"S6": ["DUB_10", "dub_1"]}})
    assert (out / "logs" / "log_06" / "ct.nii.gz").read_bytes() == b"x" and not (out / "logs" / "DUB_10").exists()
    assert (out / "gold" / "log_32_part0").is_dir()
    assert json.loads((out / "provenance" / "log_06.json").read_text()) == {"case": "log_06"}
    assert json.loads((out / "splits.json").read_text()) == {"train": ["log_06"], "test": ["log_32_part0"]}
    assert (out / "LABELLING.md").read_text() == "log_06 stays in the release"
    assert rel.read_text() == "DUB_10 stays in the release"      # the release file behind the hard link is untouched
    rows = list(csv.DictReader(open(out / "metadata" / "log_ids.csv")))
    assert rows == [{"log": "log_06", "scan_id": "DUB_10", "kind": "log", "stem": "S6"},
                    {"log": "log_32", "scan_id": "dub_1", "kind": "gold", "stem": "S6"}]
    pk.renumber(out, ids)                                          # again over a renumbered package: no change
    assert (out / "logs" / "log_06" / "ct.nii.gz").exists()


def test_volume_rows_reads_both_layouts():
    pk = _mod("package")
    new = [{"set": "logs", "case": "DUB_2", "Healthy wood (cm3)": "5.0", "Insect damage (cm3)": "1.5", "Ignore (partial scan) (cm3)": "2"},
           {"set": "gold", "case": "dub_1_part0", "Healthy wood (cm3)": "1.0", "Insect damage (cm3)": "0", "Ignore (partial scan) (cm3)": "0"}]
    rows = pk.volume_rows(new)
    assert [(r["name"], r["kind"]) for r in rows] == [("DUB_2", "log"), ("dub_1_part0", "gold")]
    assert rows[0]["Healthy wood"] == "5.0" and rows[0]["Ignore (partial scan)"] == "2"
    old = [{"name": "DUB_2", "kind": "log", "Healthy wood": "5.0"}]
    assert pk.volume_rows(old) is old and pk.volume_rows([]) == []
    assert pk.volumes_table(rows).count("\n") == 3       # header, rule, logs, gold


def test_package_ships_the_benchmark_labels_beside_the_labels(tmp_path, monkeypatch):
    """--benchmark-release: labels.nii.gz comes from --release, labels_benchmark.nii.gz, provenance and the conventions
    text from the earlier release, and evaluate.py --ref-name scores against either."""
    import subprocess
    import sys

    pk = _mod("package")

    def vol(p, a):
        p.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(a.astype(np.uint8), np.eye(4)), p)

    base = np.ones((6, 6, 6), np.uint8)
    best = base.copy()
    best[2:4, 2:4, 2:4] = 5
    monkeypatch.chdir(tmp_path)
    logs = [k for k in json.loads(pk.LOG_NUMBERS.read_text())["numbers"] if k.startswith("DUB_")]
    parts = [f"{g}_part0" for g in pk.GOLD_LOGS]
    for rel, a in (("new", best), ("old", base)):
        for c in logs:
            vol(tmp_path / rel / "logs" / f"{c}.nii.gz", a)
        for p in parts:
            vol(tmp_path / rel / "gold" / f"{p}.nii.gz", base)
    (tmp_path / "old" / "provenance" / "DUB_2").mkdir(parents=True)
    (tmp_path / "old" / "provenance" / "DUB_2" / "pins.json").write_text("{}")
    (tmp_path / "old" / "README.md").write_text("# Release old\n\nBark on DUB_2.\n")
    (tmp_path / "new" / "README.md").write_text("internal notes\n")
    for c in logs:
        vol(tmp_path / "ct" / f"{c}.nii.gz", base)
        d = tmp_path / "data" / "annotation" / "cases" / c
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"ct": str(tmp_path / "ct" / f"{c}.nii.gz")}))
    for p in parts:
        vol(tmp_path / "data" / "raw" / "images" / f"{p}_0000.nii.gz", base)
    (tmp_path / "changes.csv").write_text("log,from,to,cm3\nDUB_2,Healthy wood,Crack,0.008\n")
    out = tmp_path / "pkg"
    monkeypatch.setattr(sys, "argv", ["package.py", str(out), "--release", "new", "--benchmark-release", "old",
                                      "--changes", "changes.csv", "--version", "1.0.0", "--zenodo"])
    pk.main()
    n1 = lambda f: int((np.asarray(nib.load(out / "logs" / "log_01" / f).dataobj) == 5).sum())  # noqa: E731
    assert n1("labels.nii.gz") == 8 and n1("labels_benchmark.nii.gz") == 0
    assert (out / "provenance" / "log_01" / "pins.json").exists()
    t = (out / "LABELLING.md").read_text()
    assert "Corrections after release" in t and "# Release old" in t and "internal notes" not in t and "DUB_" not in t
    assert "log_01,Healthy wood,Crack" in (out / "changes.csv").read_text()
    ds = json.loads((out / "dataset.json").read_text())
    assert ds["source_release"] == "new" and ds["benchmark_labels"]["source_release"] == "old"
    assert "`old`" in (out / "README.md").read_text() and "{BENCH" not in (out / "CHANGELOG.md").read_text()
    pred = tmp_path / "pred"
    for c in ds["logs"]:
        vol(pred / f"{c}.nii.gz", best)
    for name, want in (("labels", 1.0), ("labels_benchmark", float("nan"))):
        r = tmp_path / f"{name}.json"
        subprocess.run([sys.executable, str(out / "evaluate.py"), "--pred", str(pred), "--ref", str(out / "logs"), "--split",
                        str(out / "splits.json"), "--set", "cv_stems", "--fold", "0", "--ref-name", name, "--out", str(r)],
                       check=True, capture_output=True)
        got = json.loads(r.read_text())["summary"]["classes"]["Crack"]
        assert got["dice"] == want if want == want else got["logs"] == 0
