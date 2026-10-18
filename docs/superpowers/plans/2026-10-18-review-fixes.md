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
- [x] 3. Cluster runs. The first rebuild (15393) and dry runs were cancelled when two more problems surfaced:
      F5 (found 2026-10-18 night) the crack transverse rule (Q4) turned thin pieces of real radial checks into insect
      slabs: gold dub_37_part4 28,485 vx (all of its insect codes), DUB_18 end checks; my first void step then filled
      the whole check's air with insect. Fixes: 54b152a/a472c10 crack `transverse(seeds=...)` keeps a piece whose crack
      runs on along the log (and spares it from the size rules); voids: a deep air sheet is crack before the insect rule.
      F6 the void rot rule (rot >= 20 % of the shell) made a crack's air rot (dub_37_part3 prediction, 6.3 cm3); f784b5d:
      rot only when enclosed (>= 50 %) or inside a decayed knot.
      The cpu partition was down 04:05-~12:00 (all 10 nodes), so everything ran on the single amd node as ONE job each
      (two jobs of the user on one node kill each other): ~/review_fix/amd_all.sh (15526: gold crack v2 -> gold v2 ->
      score; 31 logs with crack rerun on DUB_14/16/17/18/20/22/23/36/40), then amd_post.sh (15527: the 13 logs where
      the old rot rule fired, gold again, renders, audit, QA, human diff, crack-report). amd's MaxTime is 14 days now.
      Insect per log vs 2026-10-13: no voxel lost except the slabs (DUB_18 21,541 -> crack/wood) and DUB_22 25 vx.
- [x] 4. Final (2026-10-18 ~14:30): gold v2 + scores (mean 0.784; 0.815 with insect over the 3 logs that have it; rot
      dub_37 0.644 as before after the f784b5d fix); QA: 933/1004 human decisions hold (+3 knot keeps), the only flags
      are the insect check on DUB_18/22/23 = the false slabs returning (all old crack code 2). Release
      `data/release/final_labels_2026-10-19` (454 files, 532 MB, checksums ok; job 15528, code 66ab464), crack review
      page rebuilt (31 candidates). Review page https://claude.ai/artifact/3D6AP6A6XjQo9x74CNxaX7 (db `reviews`,
      `audit`; local copy data/annotation/final_review/index.html), report https://claude.ai/artifact/U1dvkcKPZ5coKJQomSLk7T.
      Next: read the user's decisions from the artifact db, apply reverts (2026-10-13 labels on that change's voxels,
      or drop a ruling), rebuild those logs, rescore, rebuild the release; merge only on the user's word.
