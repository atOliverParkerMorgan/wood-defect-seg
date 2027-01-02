"""scripts/paper: the generated numbers always define every macro, knots are pooled over the 21 parts, the LaTeX check
finds what it claims to find."""
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

R = Path(__file__).resolve().parents[1]
P = R / "scripts" / "paper"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, P / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def mt():
    pytest.importorskip("scipy")
    return _load("make_tables")


def macros(text):
    return set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", text))


def test_sgn_has_no_negative_zero(mt):
    assert mt.sgn(-0.0001) == "$+$0.000"
    assert mt.sgn(-0.0123) == "$-$0.012"
    assert mt.sgn(float("nan")) == "--"


def test_no_results_defines_every_macro_as_pending(mt, tmp_path, monkeypatch):
    out = tmp_path / "gen"
    monkeypatch.setattr(sys, "argv", ["make_tables.py", str(tmp_path / "empty"), "--out", str(out)])
    mt.main()
    text = (out / "numbers.tex").read_text()
    assert macros(text) >= macros((R / "docs/paper/v1/generated/numbers.tex").read_text())
    for line in text.splitlines()[1:]:
        assert line.endswith(r"{\pending}"), line
    assert r"\pending" in (out / "tab_bench.tex").read_text()


def _knot_case(ref, matched, mae):
    errs = {"d_max_mm": {"mae": mae, "bias": 0.0}}
    return {"knot_ge10": {"ref": ref, "pred": ref, "matched": matched, "errors": errs},
            "knot_all": {"ref": ref, "pred": ref, "matched": matched, "errors": errs}}


def test_knot_match_pools_over_21_parts(mt, tmp_path):
    for i in range(21):
        (tmp_path / f"dub_{i}_part0.json").write_text(json.dumps(_knot_case(10, 9 if i else 0, 2.0 if i else None)))
    k = mt.knot_match(tmp_path)
    assert k["ref"] == 210
    assert k["found"] == pytest.approx(180 / 210)
    assert k["mae"] == pytest.approx(2.0)          # the part without matches carries no weight
    (tmp_path / "dub_0_part0.json").unlink()
    assert mt.knot_match(tmp_path) is None        # an incomplete set is pending, not a smaller number
    assert mt.knot_match(tmp_path / "absent") is None


DOC = r"""\documentclass{article}
\begin{document}
\section{A}\label{sec.a}
See Section~\ref{sec.a} and \cite{k1}.
\begin{tabular}{@{}lr@{}}
x & 1 \\
\end{tabular}
\end{document}
"""


def _check(tmp_path, text):
    (tmp_path / "refs.bib").write_text("@article{k1,\n title={T}}\n")
    (tmp_path / "main.tex").write_text(text)
    return subprocess.run([sys.executable, str(P / "check_tex.py"), str(tmp_path / "main.tex")],
                          capture_output=True, text=True)


def test_check_tex_passes_a_clean_document(tmp_path):
    r = _check(tmp_path, DOC)
    assert r.returncode == 0, r.stdout
    assert r.stdout.startswith("0 problems")


@pytest.mark.parametrize("bad, msg", [
    (DOC.replace(r"\ref{sec.a}", r"\ref{sec.b}"), r"\ref{sec.b} has no \label"),
    (DOC.replace(r"\cite{k1}", r"\cite{k2}"), "k2 not in refs.bib"),
    (DOC.replace("x & 1", "x & 1 & 2"), "tabular row has 3 cells"),
    (DOC.replace(r"\section{A}", r"\section{A"), "unclosed"),
    (DOC.replace("See Section", r"\undefinedmacro See Section"), r"unknown command \undefinedmacro"),
    (DOC.replace("See Section", "a_b See Section"), "unescaped _"),
])
def test_check_tex_finds_planted_errors(tmp_path, bad, msg):
    r = _check(tmp_path, bad)
    assert r.returncode == 1
    assert msg in r.stdout, r.stdout


@pytest.fixture(scope="module")
def mf():
    pytest.importorskip("matplotlib")
    pytest.importorskip("nibabel")
    return _load("make_figures")


def test_variety_prefers_every_defect_class_and_skips_the_ignore_label(mf):
    import numpy as np
    lab = np.ones((20, 20, 16), np.uint8, order="F")
    lab[:, :, 0][:12, :12] = 5              # slice 0: a large crack only
    for i, c in enumerate((2, 3, 5, 6)):     # slice 4: ten voxels of every defect class
        lab[:, :, 4][i, :10] = c
    lab[:, :, 8][:, :] = 6
    lab[:, :, 8][0, 0] = 7                  # slice 8: insect everywhere, but the scan end
    sc = mf.variety_scores(lab, 2)
    assert sc[8] == 0
    assert sc.argmax() == 4
    assert mf.slice_scores(lab, 2).argmax() == 0   # the volume rule of the other figures picks the big crack


def test_fig_pred_one_row_per_log(mf, tmp_path, monkeypatch):
    import nibabel as nib
    import numpy as np
    monkeypatch.chdir(tmp_path)
    for d in ("data/raw/images", "data/raw/labels", "gold", "pred"):
        (tmp_path / d).mkdir(parents=True)
    aff = np.diag([0.4, 0.4, 0.6, 1])
    for log, n in (("dub_1", 1), ("dub_3", 3), ("dub_11", 2)):
        for k in range(2):
            lab = np.ones((24, 24, 40), np.uint8)
            lab[2:2 + n * (k + 1), 2, 12] = 5   # sampled slices are every 4th
            lab[5, 5:5 + n, 12] = 6
            part = f"{log}_part{k}"
            nib.save(nib.Nifti1Image(lab.astype(np.int16) * 300, aff), f"data/raw/images/{part}_0000.nii.gz")
            for d in ("data/raw/labels", "gold", "pred"):
                nib.save(nib.Nifti1Image(lab, aff), f"{d}/{part}.nii.gz")
    rows = mf.fig_pred(Path("gold"), Path("pred"), tmp_path / "fig_pred.pdf", rows=2)
    assert (tmp_path / "fig_pred.pdf").stat().st_size > 0
    assert [r["part"] for r in rows] == ["dub_3_part1", "dub_11_part1"]   # the two richest logs, their richer part


def test_parse_log(mf):
    assert mf.parse_log("DUB_36") == ("DUB_36", None, 0.0)
    assert mf.parse_log("DUB_36:1350") == ("DUB_36", 1350, 0.0)
    assert mf.parse_log("DUB_36:1350:100") == ("DUB_36", 1350, 100.0)


def test_plane_along_follows_its_angle_in_true_millimetres(mf):
    import numpy as np
    v = np.zeros((100, 100, 5), np.uint8)
    v[50, :, 2] = 1                                # a horizontal line of the cross-section's picture
    v[:, 50, 2] = 2                                # a vertical one (it covers up to 3 steps of the first)
    for deg, c in ((0, 1), (90, 2)):
        p, ok = mf.plane_along(v, 2, (50, 50), deg, (0.5, 1.0), half=20)
        assert p.shape == (80, 5) and ok.all()
        assert (p[:, 2] == c).sum() >= 77 and not p[:, [0, 1, 3, 4]].any()
    p, ok = mf.plane_along(v, 2, (50, 50), 90, (0.5, 1.0), half=40)
    assert ok.sum() == 100                         # 100 voxels of 0.5 mm lie inside the scan, the rest is empty
    assert not p[~ok].any()


def test_window_keeps_positions_and_fills_outside_the_scan(mf):
    import numpy as np
    v = np.arange(100, dtype=np.int16).reshape(10, 10)
    w = mf.window(v, (1.0, 1.0), (1, 5), 6, 4, -1024)
    assert w.shape == (6, 4)
    assert (w[:2] == -1024).all() and (w[2:] == v[0:4, 3:7]).all()


def test_fade_leaves_the_log_and_removes_the_table(mf):
    import numpy as np
    ct = np.full((60, 60), 300, np.int16)
    log = np.zeros((60, 60), bool)
    log[20:40, 5:15] = True
    f = mf.fade_surroundings(ct, log, (1.0, 1.0))
    assert (f[log] == 300).all() and f[30, 24] == 300   # 10 mm from the log: unchanged
    assert (f[:, 40:] == -1024).all()


def test_overlay_keeps_the_scan_visible_in_wood_and_blank_where_unlabelled(mf):
    import numpy as np
    ct = np.array([[-1024, 400, 400]], np.int16)
    rgb = mf.overlay(ct, np.array([[0, 0, 1]], np.uint8))
    assert rgb[0, 0].max() == 0 and rgb[0, 1].min() == 1
    assert rgb[0, 2].min() > 0.8


def test_fig_logs_from_a_local_release(mf, tmp_path, monkeypatch):
    import nibabel as nib
    import numpy as np
    nrrd = pytest.importorskip("nrrd")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/release_ct").mkdir(parents=True)
    (tmp_path / "rel/logs").mkdir(parents=True)
    lab = np.zeros((40, 40, 60), np.uint8)
    lab[5:35, 5:35] = 1
    lab[10:20, 18:22, 24] = 5
    lab[..., :4] = 7
    nib.save(nib.Nifti1Image(np.where(lab > 0, 200, -1000).astype(np.int16), np.diag([0.8, 0.8, 0.4, 1])),
             "data/release_ct/DUB_1_0000.nii.gz")
    nrrd.write("rel/logs/DUB_1.seg.nrrd", lab, index_order="F")
    got = mf.fig_logs(Path("rel"), ["DUB_1", "DUB_1:30:45"], tmp_path / "fig_logs.pdf")
    assert got == [{"case": "DUB_1", "z": 24, "deg": 0.0}, {"case": "DUB_1", "z": 30, "deg": 45.0}]
    assert (tmp_path / "fig_logs.pdf").stat().st_size > 0
    nrrd.write("rel/logs/DUB_1.seg.nrrd", lab[:-1], index_order="F")
    with pytest.raises(ValueError, match="labels"):
        mf.load_log(Path("rel"), "DUB_1")
