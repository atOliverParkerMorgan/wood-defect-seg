# Labelling records

What each step of the labelling pipeline did to each log. You do not need these files to use the dataset. They are here so that a
label can be traced back to the step that set it. The files were written by the code at {REPO_URL}; their field names are the code's.
They describe the labels up to {BENCH_DATE} (`labels_benchmark.nii.gz`).

`train/<log>/`

| file | step |
|---|---|
| `meta.json` | the two model predictions that voted, and the size of the volume |
| `valid_range.json` | where the scan is complete; the slices outside became class 7 |
| `provenance.json` | the pieces the models found and what was decided for each |
| `rot_status.json` | the outline chosen for each region of rot |
| `crack_stats.json`, `crack_status.json` | the cracks redrawn from the CT, with volumes before and after |
| `knot_applied.json` | false knots removed along the bark |
| `bark_status.json`, `bark_refine.json` | the author's approval of the bark line, and its later refinement |
| `background.json` | background, healthy wood, and the air inside the log |
| `pins.json` | every review drawing on the log and whether it holds (one log has none) |

`test/<part>.build.json` records how `labels.nii.gz` was made from `labels_hand.nii.gz`. `qa_summary.json` holds the automatic checks of the
release. `history_{BENCH_DATE}.md` is the full labelling document of that release, kept as it was written: its folder names `logs/` and `gold/` are
`train/` and `test/` here, it calls the test labels *gold*, and class 6 *Insect damage*.
