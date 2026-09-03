# Research for a Wood CT Defect Segmentation Benchmark

Checkpoint submission for the VýLeT 2026 programme at FIT CTU. Surveys published methods
relevant to segmenting internal defects in X-ray CT scans of logs under extreme class
imbalance: loss functions, augmentation, use of unannotated volumes, and evaluation.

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

Current build: 10 pages, no errors, no undefined citations, no overfull lines.

## Structure

| section | content |
|---|---|
| 1 | Introduction (short) |
| 2 | Class distribution, defect geometry, voxel grid, framework, prior experiments on annotated subsets |
| 3 | Loss functions, by family: region-based, compound, instance-aware, calibration-aware, weighting and sampling |
| 4 | Augmentation: instance pasting, geometric priors, patch curricula |
| 5 | Learning from unannotated volumes: partial labels, soft targets, uncertainty, pretraining, inference |
| 6 | Evaluation: instance metrics, small and empty references, annotation ceiling, statistical power |
| 7 | Summary |

Style follows the Research chapter of the bachelor thesis this work extends: one short
paragraph per study, led by the **citation number rather than by author names**, stating what
was done and what was achieved, closing with a single sentence on relevance. Paragraph
openings are deliberately varied; no entry begins with "In [n]".

Measured against the thesis: paragraph length mean 106 words, median 112, longest 158,
against the thesis's 106-word reference. No `et al.` and no author surnames appear in prose.

## A note on the preamble

`\usepackage{lmodern}` is load-bearing and `cmap` is deliberately absent. Tested on this
document:

| packages | Czech text extracts | math extracts |
|---|---|---|
| `cmap` only | broken | ok |
| `cmap` + `lmodern` | ok | broken |
| **`lmodern` only** | **ok** | **ok** |
| neither | broken | ok |

Without `lmodern`, ČSN / Thákurova / VýLeT print correctly but extract as mojibake when
copy-pasted out of the PDF. Adding `cmap` fixes those same characters but breaks the
ToUnicode mapping of the math fonts, so `$L_1$` and `$F_1$` then extract as garbage. Do not
add it back.

## Citation verification

Each entry in `refs.bib` carries a comment recording how far it was verified:

- `conf=CONFIRMED` — title, full author list, venue, year and identifier all read from a
  primary source (publisher page, DOI landing page, arXiv abstract page, proceedings record).
- `conf=PARTIAL` — at least one field could not be confirmed. The comment names it. These
  works are described as preprints in the text.
- `conf=CARRIED` — carried over from the bibliography of the bachelor thesis or its
  companion paper, and not re-verified in this pass.

A second marker records how strong the evidence is *for this project*, which is not the same
as how good the paper is:

- `evid=STRONG` — effect measured in a setting close enough to transfer.
- `evid=MODERATE` — measured, but in a different modality, architecture or data scale.
- `evid=WEAK` — cited for a mechanism or framing only. No effect size should be quoted.

Several entries carry a note that a specific figure must not be quoted. Those figures were
traced to secondary renderings and could not be confirmed in the paper itself.

## Not covered

Generative synthesis of rare-class instances (diffusion-based lesion inpainting and
similar) was not surveyed to the same standard as the rest and is recorded as open in
Section 4.4. A review of wood and industrial CT datasets is also absent; this document is
scoped to methods.
