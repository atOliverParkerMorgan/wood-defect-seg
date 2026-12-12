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
