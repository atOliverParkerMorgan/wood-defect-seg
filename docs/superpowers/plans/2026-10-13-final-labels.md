# Final labels: progress (2026-10-13)

The task is in the user's final-run prompt (copied in the session's first message; the decisions
are in memory `project_final_run.md`). This file is the resume point after a compaction or restart.
Cluster working dir for this run: `~/final_run/` (scripts, logs, snapshots). Integration branch: `final-labels`.

## Sessions (2026-10-13)
- wood-defect-seg-4d = rot-levels (head 0b54be4). The user told it to finish rot: **it runs GPU stage 2**
  and the `annotate rot` rerun (enclosed). It fixes: stored-voter keys in apply_case_levels/run_job, 1b growing
  into crack, insect check. It will report job ids, then when the branch is final.
- wood-defect-seg-fd = crack-labels (head 3b02fdf; Phase 2 + crack-report DONE 03:22, 75 candidates). Phase 2 array 14493 via ~/crack_diag/phase2.sh (ends with
  crack-report → crack_review/). Then, from the merged branch: `crack-apply --index i --no-rebuild` (31), then my apply.
  Gold: labels_crack_v2 done; for labels_final apply gold_crack/<part>/crack/codes.nii.gz with rules.apply_codes AFTER knot-gold.
- wood-defect-seg-8a = knot-bark: FINAL ad3e417 (code = 72326f4); knot_review rebuilt (14717). 14500/14501 write only */knot/ reports, then
  knot-report → knot_review/. After merge: apply-all runs the knot gate (effective(): DUB_14/17/18/22/39/40 leave, rest apply);
  `knot-gold --gold-v2 data/raw/labels_final` after the bark layer is in labels_final.
- GPU stage 2: array 14541 (rot session), outputs data/annotation/rot_stage2/<d2|d11>/<case>.nii.gz, then rot-stage2-finish
  sets meta["raw_voters"] and reruns `annotate rot`.
- Integrated `_apply_case` order: `_decided` = build → 1b rot → crack codes (apply_if_ready); then knot near_bark +
  apply_layer(keep=stub) → background/wood step → _write_final (label 7).
- Final gold (agreed with crack session): data/raw/labels_final/ = copy labels_bark_v2 (has Q5 fix) → knot-gold → crack codes → bg/wood.

## Steps
- [x] 0. Inventory: `~/final_run/inventory_before.json` (status files, final class volumes per log, meta wood stats).
      Branch heads: master cc8adc4, rot-levels 0b54be4, knot-bark bd5ff77, crack-labels 704ac46.
- [x] 1. GPU stage 2 (rot session): 14541 + resubmit 14679 done, s2check 14686 ok, raw_voters on 31 meta.json.
      rot-levels abffafc has 5a/5b fixes; `annotate rot` rerun 14719 (31/31, convention enclosed), dry run 14784
      (~/rot_diag/dryrun/, nothing under final/ written): insect identical 31/31; rot 750.7 → 1326.1 cm³, crack
      8896.1 → 8340.7 cm³; user choices carried on all logs except DUB_27 (9 of 10). rot-report 14848 done 14:19.
      Crack candidate refresh 14797 (CANDS, 7fd289a) done 14:08; crack-report 14847: 18 candidates, 3 logs relabel to insect.
      Resumed 16:20 by session wood-defect-seg-27 (the rot/crack/knot sessions have ended; their heads are all in final-labels).
- [x] 2. Background / healthy-wood step (ACCEPTED 11:25): `annotation/background.py` + hook `_background_step` in `_apply_case` (final-labels d92cf2e),
      13 tests. Params: CLOSE 5 mm, PIECE 1000 mm2 within 10 mm joined to the log, SPLIT 5000 mm2 restore, CAVITY 6 mm,
      SPECK 1 mm3, ROT_SHELL 0.5. Gold check v1 (no restore, PIECE 200): vs gold v2 bg 0.9851→0.9856, wood 0.9787→0.9791
      (no log drops); vs corrected gold bg 0.9980→0.9985, wood 0.9898→0.9902. Re-score with final params: job 14732.
- [x] 3. Merge rot-levels, knot-bark, crack-labels + step into `final-labels`; full tests; merge to master; push; cluster checkout.
      All three final heads (rot abffafc, knot ad3e417, crack 7fd289a) are in final-labels cbf72e3. Tests at cbf72e3:
      local 279 passed (torch files ignored); cluster (poetry env) 293 passed, 1 skipped. The nnU-Net smoke test
      (1 epoch on CPU) hit a 40 min srun limit (14851) with the venv bin on PATH; without it, it fails on the missing
      nnUNetv2_plan_and_preprocess.
      Ruling: the smoke test is not a merge gate here. It runs prepare/train/predict/export, which the branch does not
      change; the one change outside annotation/ (postprocessing/rules.py, rot_convention) is additive, keeps the old
      default and is covered by test_rules.py and test_rot_stage2.py. Cost if wrong: a training-pipeline break that only
      the smoke test would catch; the labels are unaffected.
      Ruling: no new gold dry run before the merge. The only code change since 14750 is 7fd289a (crack candidates),
      and candidates reach labels only when a review keeps one (none exists). Cost if wrong: the gold scores in step 4 differ from the dry run.
      Ruling: master gets a --no-ff merge of final-labels (as e3cd97c did for bark); later doc commits go on final-labels
      and are merged again at step 6. Cost if wrong: one extra merge commit.
      Done 17:05: master f9cae75 (--no-ff merge of final-labels 0db8ae4), pushed; cluster ~/wood-defect-seg on master f9cae75
      (poetry env imports its src). ~/final_run scripts identical to scripts/final_labels/.
- [x] 4. Final rebuild once from master: 31 logs (APPLY arrays, --exclusive), gold for 21 parts in `data/raw/labels_final/`, scoring.
      Submitted 17:10 from ~/final_run: apply 14855 (final_apply.sh, 0-30%8; backups → ~/final_run/final_before,
      insect check → ~/final_run/qa/<log>.insect.json), gold 14856 (CMD=final-gold, 0-20%4), score 14857
      (CMD=final-score, afterany gold), report 14858 (final-score-report, afterany score). Logs ~/final_run/logs/.
      Gold 14856: 21/21 COMPLETED (1.3–3.2 min each); every part's build line is identical to the dry run 14750.
      data/raw/labels_final/ has 21 files. Insect changed only on dub_37_part1 (+884 vx = the crack codes' to_insect)
      and dub_37_part4 (0 → 28,485 vx, CVAT crack that is a transverse network); additions only, from crack Q4.
      Apply 14855: DUB_10 done in 10 min, insect identical (113), rot 8.2k → 30.0k vx, crack 576k → 485k vx.
      By 19:50, 26 logs: no insect voxel lost, all additions crack-coded insect (DUB_14 +8476, DUB_17 +7934,
      DUB_18 +37453, DUB_22 +11679, DUB_23 +1083). DUB_22's codes say 13621: apply_codes turns only Wood or Crack into
      Insect, and after the rot rerun ~1.9k of those voxels are Rot (air enclosed in rot), so they stay Rot (~0.5 cm³).
      Gold QA 14908 (qa.sh 31-51) submitted early; parts take ~10 s each. 21/21 ok (values 0-6, shape, affine, insect
      none lost, additions crack-coded). Gold v2 → final cm³: crack 2018 → 1403, wood 133472 → 130744, bark 12183 → 11962,
      insect 21.4 → 26.7, background +3561, knot and rot unchanged.
      Score 14857 21/21, report 14858 (data/annotation/final_gold/summary.json): identical to the dry run. Mean over 5
      logs, classes 1-6: old_vs_cvat 0.709, new_vs_final 0.797 (wood .991 knot .803 rot .763 bark .996 crack .871
      insect .359). Crack new vs final: Dice 0.871, NSD 1 mm 0.893, clDice 0.871 (old: 0.691 / 0.811 / 0.826).
      Apply 14855: 31/31 COMPLETED 0:0 (10–54 min each), 17:10–20:40. Insect over 31 logs: 0 voxels lost, 87,999 added,
      all crack-coded (DUB_36 +6495, DUB_40 +14879 below their codes for the same rot reason as DUB_22).
- [x] 5. QA (labels 0–7, shapes/affines, seg.nrrd, insect identical, human decisions, volumes, overview images).
      Gold QA 14908 21/21, log QA 14952 31/31; qa_summary.py → ~/final_run/qa_summary.json: FAIL list empty.
      Human component decisions: 1,004 (keep ok 867, delete ok 33, relabel ok 30; keep not 51, relabel not 23).
      Of the 74 not reflected, most became label 7 (scan ends); 7 are the crack Q4 reversals to insect (DUB_18/36/40);
      9 insect→crack relabels became wood/background; 3 knot keeps became bark on knot "leave" logs (DUB_17/22/40);
      the rest are small bark/crack keeps (≤ 816 vx). human_diff.py (jobs 14983-14985) compares backup vs final per item:
      44 were already so before this run (scan ends, bark layer, knot keeps on knot "leave" logs DUB_17/22/40); 21 changed
      as designed (7 Q4 reversals, crack width); 9 insect→crack relabels (DUB_16 ×2, 17, 18 ×2, 20, 36, 40 ×2) lost all
      crack: their AIR became Background inside the wood and their margin wood (crops ~/final_run/report/human/, 14986).
      Cause: under 15 mm across (not transverse → no insect code) and under 10 mm along the log (size rules drop them);
      codes() makes removed non-material Background. Not shown on the crack page (reversal needs ≥ 50 % insect code).
      Scale check (interior_bg.py, 14987): background enclosed in the logs 1,243 cm³, 609 near bark; 93-99 % of it was
      background before this run (the models' air pockets); crack codes add 29 cm³ on logs, 3.6 on gold (short model
      cracks dropped by design). Only the user's relabels are wrong.
      Also found: a later crack review (kept candidate / rejected reversal) reruns log_job, which read final/, i.e. the
      applied redraw, so its codes would be applied to the pre-crack labels and bring the old band back; a rejected
      reversal never kept the relabels as crack (size rules); a flag after an apply did nothing.
      Ruling: fix in crack (a4e8e68, TDD, 4 tests): reverse_dropped (a relabel the redraw keeps < 50 % of → Insect, a
      reversal on the page), reject spares the size rules too, log_job on an applied log starts from _decided(crack=False),
      flag undoes an earlier apply. Why: Background inside wood where the user said crack is wrong under every
      convention; insect follows their Q4 answer and matches the 7 sibling reversals, and the page can reject it.
      Cost if wrong: 9 components (~3.2 cm³) insect where the user might want crack; one click on the page reverses it.
      Ruling: merge the fix into master and rebuild only the 6 affected logs (crack rerun → apply → QA), not all 31;
      gold is untouched (no relabels, keep_crack never set). Cost if wrong: the other 25 logs keep codes made before the
      rot rerun (as validated), so they differ from what a full rerun would give by the crack→rot voxels only.
      Fix chain 15040 (fix_crack.sh on DUB_16/17/18/20/36/40, master 26c2bf6; old crack/ in ~/final_run/crack_before):
      6/6 COMPLETED. 18 reversals (7 earlier + 9 dropped + 2 in the scan ends); all 16 relabels outside the ends are
      Insect; insect lost 0, all additions crack-coded; QA ok. Volumes vs the first build within ±1.3 cm³ except DUB_36
      crack 899.4 → 888.6 (the rerun starts from labels with the rot rerun). crack-report 15046.
      QA summary again: FAIL []; bark approved 31/31, crack applied 31/31, knot applied 25 (6 leave). Human decisions:
      1,004, 930 hold; 74 not: 44 scan ends / superseded before (bark layer, knot leave), 16 gallery relabels → Insect,
      14 crack outlines redrawn.
- [x] 5. QA done.
- [x] 6. Release: build_release.py → ~/wood-defect-seg/data/release/final_labels_2026-10-13 (job 15047, sha 26c2bf6).
- [ ] 5. QA (labels 0–7, shapes/affines, seg.nrrd, insect identical, human decisions, volumes, overview images).
- [x] 6. Release folder, docs, memory, final report artifact: https://claude.ai/artifact/621j1QY4EZj8ijxqdMDppp (run finished 2026-10-13 ~23:45).

## Notes
- Knot gold (14500, bd5ff77 params): mean knot Dice vs CVAT+stubs 0.7605 → 0.7598 (dub_11_part4 0.823→0.825,
  dub_37_part3 0.754→0.737: two CVAT "knot" pieces along a radial crack under the bark removed, likely frost-crack
  callus; a judgment call to report). 26.4 % of CVAT in-bark knot kept as stub.
- Step 2 findings so far (probe `~/final_run/bg_probe.py`, results `~/final_run/bg_probe/`):
  - Logs: the models label AIR in the image corners / around the scanner tube as Healthy wood: DUB_13 4.2 L, DUB_14 7.1 L,
    DUB_15 2.8 L, DUB_16 3.0 L, DUB_18 8.8 L, DUB_17 0.85 L (more to come; DUB_24/28 known ≈ 32/39 L).
  - Gold v2 dub_5_part0/1: whole slice runs where CVAT filled all the air as wood (0.98 L, 2.3 L). Gold error; the final
    gold gets the step. Held-out pred on the 21 parts: 1-voxel wood rim outside the surface (3–15 cm³/part), bg on material 1–6 cm³.
  - The per-slice envelope (largest material piece, bark's `_envelope`) fails where cracks split the section: gold dub_37_part2
    z≈34–104, DUB_13 z≈1533 (there the split half became a bark-layer "fragment" → whole wood piece labelled Bark).
    The step needs a split-robust log mask; frag probe (`frag_probe.py`, jobs 14570/14571) measures pieces off the envelope.
- Integration (2026-10-13 ~11:00): final-labels = master + bg step + knot-bark ad3e417 + rot-levels abffafc + crack-labels
  3b02fdf; 292 tests pass (incl. step-order test). New: `annotate final-gold`, `final-score`, `final-score-report`
  (annotation/final_gold.py). Re-merge rot/crack final heads when the sessions report (crack expected 271ba6e).
- Insect check definition: no insect voxel lost; insect added only where crack codes say Insect (user's crack Q4:
  transverse networks are insect). Crack to_insect_vox: DUB_14 8476, DUB_17 7934, DUB_18 37453, DUB_22 13621, DUB_23 1083,
  DUB_36 6582, DUB_40 15411. Reversed user insect→crack relabels (default "accept", crack page can reject):
  DUB_18 2 comps 6055 vx, DUB_36 4 / 4600, DUB_40 1 / 5370. Report as an override the user may want.
- Step 2 gold check, final params (job 14732, ~/final_run/score_bg, table ~/final_run/score_bg_table.json), mean over 5 logs:
  vs gold v2: bg 0.9851→0.9856, wood 0.9787→0.9783, bark 0.9965→0.9782; vs corrected gold (G2 = step on gold v2,
  before=CVAT): bg 0.9980→0.9985, wood 0.9889→0.9903, bark 0.9781→0.9960. The only drops vs gold v2 are dub_37_part4,
  where gold v2 labels a whole sector (39 slices z=123–219, 1.19 M vx, CVAT wood, log grey) Bark: the bark layer's
  fragment rule took a crack-split sector (evidence ~/final_run/report/g37p4_split.png). Without the restore (run v1)
  wood vs gold v2 rose 0.9787→0.9791. Other classes unchanged. Cavities > 6 mm: none on the 21 parts.
  Step on gold: 17.9 M vx off-log wood → bg (dub_5_part0/1 CVAT air fill: 17.3 M), 1.19 M split restore.
- Dry run of final-gold + final-score (integration code, ~/final_run/dry, job 14750), mean over 5 logs, classes 1–6:
  old_vs_cvat 0.709 (= the documented zero labour: wood .971 knot .802 rot .699 bark .811 crack .688 insect .282);
  new_vs_final 0.797 (wood .991 knot .803 rot .763 bark .996 crack .871 insect .359); old_vs_final 0.701;
  new_vs_cvat 0.684. Caveat: bark and crack (and crack-coded insect) in the final gold come from the same
  procedures as the prediction, so their agreement partly measures procedure consistency.
- Release built 15047: data/release/final_labels_2026-10-13 (453 files, 539 MB, SHA256SUMS verified on the cluster and
  on the laptop copy). crack_review rebuilt (15046: 29 candidates, 6 logs with relabels back to insect) and pulled.
  master 33d0f0a (docs merged). Crops after the fix: ~/final_run/report/human/ (first run: report/human_firstrun/).
- Final review: self-review (this session's instructions do not allow spawning a reviewer). No critical/important.
  Final: minor (deferred): a log flagged with `crack-apply --no-rebuild` and reviewed again before any rebuild reruns
  log_job from final/ that still holds the redraw (status gone, so F1 does not trigger).
  Final: minor (deferred): a rerun's review images draw the labels before the bark layer (the codes are unaffected).
