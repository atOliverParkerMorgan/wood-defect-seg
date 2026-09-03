# Research proposal: improving CT wood defect segmentation

Standalone research document for the VýLeT 2026 programme at FIT CTU. Surveys published
methods that could improve on the segmentation results of the author's bachelor thesis,
and states what each would cost and what it would be expected to change.

## Build

```bash
make            # -> main.pdf
make manual     # if latexmk is unavailable
make clean      # remove build artefacts, keep the PDF
```

Needs `elsarticle` (ships with both MiKTeX and TeX Live) and `bibtex`. If `make` is not
installed, run the same thing directly:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Current build: 12 pages, no errors, no undefined citations, no overfull lines. The `cmap`
and `lmodern` packages in the preamble are what make the Czech characters (ČSN, Thákurova,
VýLeT) survive copy-paste out of the PDF; without them they print correctly but extract as
mojibake.

## Contents

| file | purpose |
|---|---|
| `main.tex` | the document; self-contained, no `\input` of anything outside this directory |
| `refs.bib` | bibliography; every entry verified against a primary source |
| `Makefile` | build targets |

## Citation verification

Each entry in `refs.bib` carries a comment recording how far it was verified:

- `conf=CONFIRMED` — title, full author list, venue, year and identifier were all read from
  a primary source (publisher page, DOI landing page, arXiv abstract page, or proceedings
  record).
- `conf=PARTIAL` — at least one field could not be confirmed. The comment names which field.
  These works are described as preprints in the text.

A second marker records how strong the evidence is *for this project*, which is not the same
as how good the paper is:

- `evid=STRONG` — the reported effect was measured in a setting close enough to transfer.
- `evid=MODERATE` — measured, but in a different modality, architecture or data scale.
- `evid=WEAK` — cited for a mechanism or a framing only. No effect size should be quoted.

Entries whose comments say a specific number must not be quoted are marked as such. Those
numbers were traced to secondary renderings and could not be confirmed in the paper itself.
