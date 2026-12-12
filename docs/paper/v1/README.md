# Paper v1: data descriptor + benchmark

`main.tex` (elsarticle, 5p) with `refs.bib`, `figures/` (rendered from the volumes) and `generated/` (tables, numbers
and charts from the benchmark scores). Nothing in `generated/` is edited by hand.

## Build

No LaTeX is installed on the author's laptop. Upload this folder to Overleaf (or any TeX Live with `elsarticle`) and
compile `main.tex` (pdfLaTeX, BibTeX).

## Refresh the numbers

When the cluster's scoring job has written `results/bench/phase1/Dataset016_WoodFinal_2026-12-02/`:

    rsync -a cluster:wood-defect-seg/results/bench/{v10,hand_v1,phase1} RESULTS/
    rsync -a cluster:val/saw/knot_match_b01/ RESULTS/knot_match/b01/; rsync -a cluster:val/saw/knot_match_v1/ RESULTS/knot_match/fin/
    PYTHONPATH=src python scripts/paper/make_tables.py RESULTS --out docs/paper/v1/generated
    PYTHONPATH=src python scripts/paper/make_plots.py  RESULTS --out docs/paper/v1/generated     # --png: previews
    python scripts/paper/check_tex.py docs/paper/v1/main.tex

A result that does not exist yet is printed as a red **[pending]**; author-only items are red **[TODO: ...]**.
`check_tex.py` counts both.

## Data figures

    sbatch: PYTHONPATH=<code>/src python scripts/paper/make_figures.py OUT [--logs DUB_36 DUB_16 DUB_13] [--part dub_37_part2]

The baseline's predictions (`fig_pred.pdf`, after its fold has finished; about 20 s on the cpu partition):

    PYTHONPATH=<code>/src python scripts/paper/make_figures.py OUT --figs pred \
        --pred data/nnUNet_results/Dataset016_WoodFinal/<trainer>__<plans>__3d_fullres/fold_5/validation

`figures/figures.json` records the slices shown; `figures/paper_facts.json` the gold geometry and the label changes
between releases quoted in the text.
