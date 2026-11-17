# The review run (2026-10-18/19)

Scripts of the run that reviewed the 2026-10-13 release, fixed it on branch `review-fixes` and built the release
`data/release/final_labels_2026-10-19`. On the cluster they live in `~/review_fix/` (logs, QA, backups) and
`~/review_probe/`; code runs from the worktree `~/wood-defect-seg-review` (`PYTHONPATH`), data from `~/wood-defect-seg`.
Progress record: `docs/superpowers/plans/2026-10-18-review-fixes.md`.

1. Probes (read-only): `void_probe.*` (air inside the log per case), `code_insect_probe*.py` (insect from the crack
   codes, and whether it sits in a crack that runs on along the log), `void_dry.*` (the void step on the released
   labels).
2. `amd_all.sh` (one job on the single amd node; two jobs of the user on one node kill each other): gold crack codes
   (`gold_crack_v2.py` → `data/annotation/gold_crack_v2`), gold v2 (`final-gold --gold-crack`) and its score, in
   parallel with the 31 logs (`rv_one.sh`: crack rerun on the logs with insect codes, then `rv_apply.py` = backup to
   `~/review_fix/final_before`, `_apply_case`, diff; `insect_check.py`).
3. `amd_post.sh`: the logs where the old void rot rule fired (`rv_rebuild_one.sh`), gold again, `review_render.py`
   (review page images), `audit.py` (blind audit: components, sample 30 per class, cards), QA
   (`scripts/final_labels/qa_log.py` with `FINAL_RUN_HOME=~/review_fix GOLD_FINAL=… GOLD_PREV=… GOLD_CRACK=…`),
   `qa_summary.py`, `human_diff.py`, `crack-report`.
4. `release.sh`: `scripts/final_labels/build_release.py` with the 2026-10-19 README (`scripts/final_review/release_readme.py`).
The review page is built locally by `scripts/final_review/build.py` (+ `findings.py`), the report by `report.py`.
