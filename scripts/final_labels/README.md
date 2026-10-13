# The final-labels run (2026-10-13)

Scripts of the run that built the released labels. On the cluster they live in `~/final_run/` (logs, QA, backups,
report images) and run from the data repo `~/wood-defect-seg`. The progress record is
`docs/superpowers/plans/2026-10-13-final-labels.md`.

1. `bg_probe.py`, `frag_probe.py`: measurements before the background/wood step (per log and gold part: wood off
   the log, background on material, voids, specks; material pieces off the envelope).
2. `final_apply.sh` → `final_apply.py <i>`: per log, back up `final/` and `meta.json` to `~/final_run/final_before/`,
   `crack-apply --no-rebuild`, then `_apply_case` (all steps), then an insect check against the backup.
3. `final_gold.sh`: `CMD=final-gold` (data/raw/labels_final) and `CMD=final-score` (zero labour vs final gold).
4. `qa.sh` (array 0-51: logs 0-30, gold parts 31-51) → `qa_log.py log|gold <i>`, then `qa_summary.py`: values, shapes, affines, seg.nrrd, human decisions, volumes,
   overview images. `cavity_crops.py`: crops of the cavities made Background.
   Follow-ups: `human_diff.py` (human decisions not reflected: labels before vs after), `human_crops.py` (crops of
   the changed relabels), `interior_bg.py` (background enclosed in the log), `fix_crack.sh` (array over the logs
   whose dropped crack relabels needed 26c2bf6: crack rerun, apply, QA again).
5. `build_release.py <out> <sha>` with `RELEASE_README.md`: the release folder with checksums.
