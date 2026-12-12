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
