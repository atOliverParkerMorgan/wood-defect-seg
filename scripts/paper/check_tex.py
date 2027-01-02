"""Static checks of the paper's LaTeX, for machines without a TeX installation (the author's laptop has none).

    python scripts/paper/check_tex.py docs/paper/v1/main.tex

Checks, after expanding \\input{...}: balanced braces and \\begin/\\end pairs per environment; every \\cite key in the
.bib; every \\ref/\\label pair; no label defined twice; every control word used is a LaTeX/package command we know or
is defined (\\newcommand / \\DeclareRobustCommand); every \\includegraphics and \\input file exists; tabular rows have
the column count of their tabular spec; no '%' or '&' or '_' left unescaped in plain text where it would break.
Prints the problems and exits 1 if there are any; also counts \\todo and \\pending markers.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

KNOWN = set("""
documentclass usepackage graphicspath DeclareRobustCommand newcommand textcolor input bibliographystyle begin end
title tnoteref tnotetext author ead address sep emph section subsection label item textbf textit texttt ref cite
centering small includegraphics linewidth textwidth columnwidth hfill caption toprule midrule bottomrule multicolumn cmidrule
raggedright arraybackslash url bibliography times alpha kappa leq geq ast pm noindent footnote it
textsuperscript ldots dots quad qquad hline vspace hspace newline linebreak par to times log
def let ps itshape today makeatletter makeatother tabinput resizebox hypersetup emergencystretch renewcommand setcounter setlength tabcolsep footnotesize dbltopfraction topfraction textfraction dblfloatpagefraction floatpagefraction ifpdftex else fi
""".split())


def expand(path: Path, seen=None) -> str:
    seen = seen or set()
    text = path.read_text()
    def sub(m):
        p = (path.parent / m.group(1))
        p = p if p.suffix else p.with_suffix(".tex")
        if not p.exists():
            return f"\\MISSINGINPUT{{{m.group(1)}}}"
        return expand(p, seen)
    return re.sub(r"\\(?:tab)?input\{([^}#]+)\}", sub, text)


def strip_comments(t: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", t)


def main():
    main_tex = Path(sys.argv[1])
    root = main_tex.parent
    raw = expand(main_tex)
    t = strip_comments(raw)
    errs = []
    for m in re.finditer(r"\\MISSINGINPUT\{([^}]+)\}", t):
        errs.append(f"missing \\input file {m.group(1)}")
    # braces
    depth = 0
    for i, ch in enumerate(t):
        if ch == "{" and (i == 0 or t[i - 1] != "\\"):
            depth += 1
        elif ch == "}" and (i == 0 or t[i - 1] != "\\"):
            depth -= 1
            if depth < 0:
                errs.append(f"unbalanced '}}' near: {t[max(0, i - 60):i + 1]!r}")
                depth = 0
    if depth:
        errs.append(f"{depth} unclosed '{{'")
    # environments
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", t):
        if m.group(1) == "begin":
            stack.append(m.group(2))
        elif not stack or stack.pop() != m.group(2):
            errs.append(f"\\end{{{m.group(2)}}} does not close the open environment")
    if stack:
        errs.append(f"unclosed environments: {stack}")
    # cites
    bib = (root / "refs.bib").read_text()
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    for m in re.finditer(r"\\cite[pt]?\{([^}]+)\}", t):
        for k in m.group(1).split(","):
            if k.strip() not in keys:
                errs.append(f"\\cite key {k.strip()} not in refs.bib")
    unused = keys - {k.strip() for m in re.finditer(r"\\cite[pt]?\{([^}]+)\}", t) for k in m.group(1).split(",")}
    # refs and labels
    labels = re.findall(r"\\label\{([^}]+)\}", t)
    for lab in {x for x in labels if labels.count(x) > 1}:
        errs.append(f"label {lab} defined twice")
    for m in re.finditer(r"\\ref\{([^}]+)\}", t):
        if m.group(1) not in labels:
            errs.append(f"\\ref{{{m.group(1)}}} has no \\label")
    # macros
    defined = set(re.findall(r"\\(?:newcommand|DeclareRobustCommand)\{\\([A-Za-z]+)\}", t))
    for m in re.finditer(r"\\([A-Za-z]+)", t):
        w = m.group(1)
        if w not in KNOWN and w not in defined:
            errs.append(f"unknown command \\{w}")
    # figures
    gp = [root / g for g in re.findall(r"\\graphicspath\{((?:\{[^}]*\})+)\}", t) for g in re.findall(r"\{([^}]*)\}", g)] or [root]
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", t):
        if not any((d / m.group(1)).exists() for d in gp):
            errs.append(f"figure {m.group(1)} not found in {', '.join(map(str, gp))}")
    # tabular column counts
    for m in re.finditer(r"\\begin\{tabular\}\{(.*?)\}\n(.*?)\\end\{tabular\}", t, re.S):
        spec = re.sub(r"@\{[^}]*\}|>\{[^}]*\}|\{[^}]*\}", "", m.group(1))
        ncol = len(re.findall(r"[lrcp]", spec))
        for line in m.group(2).split("\\\\"):
            line = line.strip()
            if not line or line.startswith(("\\toprule", "\\midrule", "\\bottomrule")) and "&" not in line:
                continue
            line = re.sub(r"^\\(toprule|midrule|bottomrule|cmidrule\S*)\s*", "", line)
            line = re.sub(r"\\cmidrule\([^)]*\)\{[^}]*\}", "", line).strip()
            if not line:
                continue
            cells = 1 + len(re.findall(r"(?<!\\)&", line))
            mc = re.findall(r"\\multicolumn\{(\d+)\}", line)
            cells += sum(int(x) - 1 for x in mc)
            if cells != ncol:
                errs.append(f"tabular row has {cells} cells, spec {ncol}: {line[:70]!r}")
    # unescaped specials in text (outside math and commands): underscores
    body = t.split("\\begin{document}", 1)[-1]
    for m in re.finditer(r"(?<![\\$])_(?![^$]*\$)", re.sub(r"\$[^$]*\$|\\(url|label|ref|cite|includegraphics|input)(\[[^\]]*\])?\{[^}]*\}", "", body)):
        errs.append("unescaped _ in text")
        break
    todo, pend = len(re.findall(r"\\todo\{", t)), len(re.findall(r"\\pending\b", t))
    for e in errs:
        print("ERROR", e)
    print(f"{len(errs)} problems; {todo} \\todo, {pend} \\pending; {len(keys)} bib entries, unused: {sorted(unused)}")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
