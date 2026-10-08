import numpy as np
import pytest

from wood_seg.annotation.scan_range import (
    apply_ignore,
    cross_section_areas,
    effective_range,
    outside_fraction,
    valid_range,
)


def _log_profile(n=200, full=1000.0, ramp=12):
    a = np.full(n, full)
    a[:ramp] = np.linspace(50, 0.75 * full, ramp)
    a[-ramp:] = np.linspace(0.75 * full, 50, ramp)
    return a


def test_valid_range_cuts_partial_ends_plus_margin():
    # slice_mm=0.74 -> a 5 mm margin is 7 slices
    assert valid_range(_log_profile(), slice_mm=0.74) == (12 + 7, 200 - 12 - 7)


def test_valid_range_keeps_clean_ends_measured_on_annotated_logs():
    # lowest CT-area ratios seen on the clean ends of the annotated logs (dub_11 start, dub_5 end)
    a = np.full(300, 1000.0)
    a[:5] = [856, 882, 901, 920, 933]
    a[-5:] = [939, 935, 930, 917, 874]
    assert valid_range(a, slice_mm=0.4) == (0, 300)


def test_valid_range_full_ends_untouched():
    assert valid_range(np.full(150, 900.0), slice_mm=0.4) == (0, 150)


def test_valid_range_ignores_taper():
    # 30 % linear taper, no partial ends
    assert valid_range(np.linspace(1000, 700, 300), slice_mm=0.5) == (0, 300)


def test_valid_range_ignores_interior_dip():
    a = np.full(120, 800.0)
    a[60] = 100.0
    assert valid_range(a, slice_mm=0.5) == (0, 120)


def test_areas_constant_volume():
    ct = np.full((20, 20, 10), 5, np.int16)
    areas = cross_section_areas(ct, 2)
    assert areas.shape == (10,)
    assert valid_range(areas, slice_mm=0.5) == (0, 10)


def test_areas_count_only_the_largest_region():
    ct = np.zeros((40, 40, 6), np.int16)
    ct[5:25, 5:25, :] = 1000
    ct[35:38, 35:38, :] = 1000
    assert np.all(cross_section_areas(ct, 2) == 400)


def test_effective_range_uses_override_and_rejects_bad_override():
    doc = {"n_slices": 100, "start": 5, "end": 95}
    assert effective_range(doc) == (5, 95)
    assert effective_range({**doc, "override": {"start": 10, "end": 90}}) == (10, 90)
    for bad in ({"start": 50, "end": 50}, {"start": -1, "end": 90}, {"start": 0, "end": 101}):
        with pytest.raises(ValueError, match="DUB_X"):
            effective_range({**doc, "override": bad}, case="DUB_X")


def test_apply_ignore_and_outside_fraction():
    lab = np.ones((4, 4, 10), np.uint8)
    out = apply_ignore(lab, 2, 2, 8)
    assert (out[..., :2] == 7).all() and (out[..., 8:] == 7).all() and (out[..., 2:8] == 1).all()
    assert (lab == 1).all()
    assert outside_fraction([[0, 4], [0, 4], [0, 4]], 2, 2, 8) == 0.5


def test_range_doc_warns_when_an_end_reference_looks_partial():
    from wood_seg.annotation.scan_range import range_doc

    a = np.full(100, 1000.0)
    a[:30] = np.linspace(100, 700, 30)          # a long oblique entry reaching into the 10-25 % window
    doc = range_doc(a, slice_mm=0.5, axis=2, margin_mm=0.5)
    assert "start" in doc["warn"] and "end" not in doc["warn"]


def _case_with_partial_ends(tmp_path, n=40, ramp=3):
    import nibabel as nib
    from typer.testing import CliRunner

    from wood_seg.annotation.cli import app

    lab = np.zeros((24, 24, n), np.uint8)
    lab[2:22, 2:22, :] = 1
    lab[6:10, 6:10, 15:20] = 2
    ct = np.zeros((24, 24, n), np.int16)
    ct[2:22, 2:22, :] = 1000
    for z in list(range(ramp)) + list(range(n - ramp, n)):
        ct[..., z] = 0
        ct[6:17, 6:17, z] = 1000                 # ~30 % of the full 20x20 cross-section
    affine = np.diag([0.766, 0.766, 0.4, 1.0])
    paths = {}
    for name, arr in (("teacher", lab), ("student", lab), ("ct", ct)):
        paths[name] = tmp_path / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(arr, affine), str(paths[name]))
    runner = CliRunner()
    r = runner.invoke(app, ["case", "--case", "T", "--voter", str(paths["teacher"]), "--voter",
                            str(paths["student"]), "--ct", str(paths["ct"]), "--out", str(tmp_path / "cases"),
                            "--filter", str(tmp_path / "missing.joblib")])
    assert r.exit_code == 0, r.output
    return runner, app, tmp_path / "cases"


def test_scan_range_command_end_to_end(tmp_path):
    pytest.importorskip("matplotlib")
    import json

    from wood_seg.annotation import volumes

    runner, app, cases = _case_with_partial_ends(tmp_path)
    r = runner.invoke(app, ["scan-range", "--only", "T", "--cases-root", str(cases), "--margin-mm", "0.4"])
    assert r.exit_code == 0, r.output
    doc = json.loads((cases / "T" / "valid_range.json").read_text())
    assert (doc["start"], doc["end"]) == (3 + 1, 40 - 3 - 1)
    assert (cases / "T" / "qa" / "scan_range.png").stat().st_size > 1000
    final = volumes.load(cases / "T" / "final" / "T.nii.gz").data
    assert (final[..., 0] == 7).all() and not (final[..., 4:36] == 7).any()

    out = tmp_path / "report"
    r = runner.invoke(app, ["scan-range-report", "--cases-root", str(cases), "--out", str(out)])
    assert r.exit_code == 0, r.output
    html = (out / "index.html").read_text()
    assert "T" in html and (out / "img" / "T.png").exists()

    doc["override"] = {"start": 6, "end": 30}
    (cases / "T" / "valid_range.json").write_text(json.dumps(doc))
    r = runner.invoke(app, ["scan-range", "--only", "T", "--cases-root", str(cases), "--margin-mm", "0.4"])
    assert r.exit_code == 0, r.output
    doc2 = json.loads((cases / "T" / "valid_range.json").read_text())
    assert doc2["override"] == {"start": 6, "end": 30}
    final = volumes.load(cases / "T" / "final" / "T.nii.gz").data
    assert (final[..., 5] == 7).all() and not (final[..., 6:30] == 7).any()


def test_qa_picks_never_call_a_kept_slice_ignored():
    from wood_seg.annotation.scan_range import qa_picks

    assert qa_picks(3, 8, 10) == [(2, "ignored"), (3, "kept"), (7, "kept"), (8, "ignored")]
    assert qa_picks(0, 10, 10) == [(0, "kept, start not cut"), (9, "kept, end not cut")]
    assert qa_picks(0, 7, 10) == [(0, "kept, start not cut"), (6, "kept"), (7, "ignored")]


def test_load_doc_names_the_log_on_broken_json(tmp_path):
    from wood_seg.annotation.scan_range import load_doc

    d = tmp_path / "DUB_X"
    d.mkdir()
    (d / "valid_range.json").write_text('{"start": 3, "end": ')
    with pytest.raises(ValueError, match="DUB_X"):
        load_doc(d)


def test_effective_range_names_the_log_on_incomplete_override():
    with pytest.raises(ValueError, match="DUB_X"):
        effective_range({"n_slices": 100, "start": 5, "end": 95, "override": {"start": 10}}, case="DUB_X")


def test_check_shape_rejects_a_stale_range():
    from wood_seg.annotation.scan_range import check_shape

    check_shape({"axis": 2, "n_slices": 10}, (4, 4, 10), "DUB_X")
    with pytest.raises(ValueError, match="DUB_X"):
        check_shape({"axis": 2, "n_slices": 12}, (4, 4, 10), "DUB_X")
