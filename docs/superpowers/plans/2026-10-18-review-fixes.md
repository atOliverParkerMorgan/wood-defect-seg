# Review page and label fixes: progress (2026-10-18/19)

The user asked (2026-10-18 evening): a review page of all labelled logs to skim, review of the work and results,
improvements, small annotation fixes; then "continue, use as much Claude limit as you need, fix issues, do not ask,
use the cluster". Merges into master stay the user's decision. This file is the resume point.

Branch: `review-fixes` (from final-labels d04be9b = master 7f86eeb + slicer script). Cluster probe dir: `~/review_probe/`.
Release 2026-10-13 is not touched; fixed labels go to a new release folder.

## Findings (evidence in ~/review_probe/out, scratch crops)
- F1 DUB_39 knot step "leave" (user export 2026-10-12 22:25, made on images fixed after it, a0948f0) keeps the
  bright stripe under the bark as Knot: 366 cm3 = 21 % of its knot. The user ruled the stripe wood on DUB_2/29/35/39
  (2026-10-13); DUB_2/29/35 have it removed. The other 5 leave logs (DUB_14/17/18/22/40) have 1-10 cm3 bands; 3 of
  the user's knot keeps became Bark there (leave skips the stub protection).
- F2 Air inside defects is Background: DUB_36 a 109 cm3 lattice of cube-shaped voids 60x60x185 mm near the pith
  (brown cubical heart rot by appearance; walls labelled wood, 19 % crack shell); DUB_14 insect tunnels along the
  grain partly Insect, partly Background; dub_37_part4 (gold) wide crack air split Crack 728 / Background 1022 px.
  Rulings Q1/Q3/Q4 (rot), crack = gap + margin say these are defects, not background.
- F3 Speckled Background (CT about -650, not air) in the dried band under the bark on stored logs (DUB_16 111 cm3 at
  >= 3 mm depth, 368 voids; DUB_4/23/40/22/17/18/14 similar).
- F4 Reporting: insect mean 0.359 averages Dice 0 on dub_11 and dub_5, whose gold has no insect. Over dub_1/3/37: 0.598.
- Checked OK: dub_5 parts 0-3 have no crack in gold (CVAT's crack there was the gap under lifting bark).
- Scan ends: label 7 covers 5-19 % of slices; at most 45 slices (18 mm) of full cross-section per log. Fine.

## Steps
- [x] 1. Probes: void_probe (15297/15349, ~/review_probe/out), labels_probe (scratch). Big voids >= 1 cm3: 58 on 16
      cases; real air ones only DUB_36 (299 hollow knot, 109 lattice), DUB_23 8, a few 1-4 cm3; the rest speckle bands.
- [x] 2. Fixes on review-fixes: f43b87f (voids step, rulings, insect mean_present), 4cedb39 (near-surface sheets stay
      background; knot keeps survive the layer on leave logs). Local tests 298 passed.
      Local prototype (release labels, bark-label proxy for the layer): DUB_36 rulings -> Rot 299 + 122 cm3 (walls 12);
      DUB_16 speckle -> wood; gold: dub_37_part2 near_surface 15 cm3 kept, dub_37_part4 crack air 14 cm3, insect 1 cm3.
      Rejected along the way: speckle by 3x3x3 mean alone (moved the bark/air edge by 5-56 cm3 per gold part); speckle
      before the component rules (bark-gap rims); "any outside contact = surface" (DUB_36 hollow knot open at one end).
- [ ] 3. Cluster (worktree ~/wood-defect-seg-review at 4cedb39, data ~/wood-defect-seg): gold v2 15391 ->
      data/raw/labels_final_v2 (labels_final untouched), score 15392 -> data/annotation/final_gold_v2; logs rebuild 15393
      (~/review_fix/rv_apply.py: backup to ~/review_fix/final_before, _apply_case, diff -> ~/review_fix/qa/<log>.diff.json);
      renders 15394 (~/review_fix/review_render.py -> ~/review_fix/page). Then QA (human_diff), release folder.
- [ ] 4. Review page (data/annotation/final_review + artifact), report artifact, memory, notes.
