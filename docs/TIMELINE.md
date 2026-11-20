# Timeline and review

The project from its first commit (2026-07-15) to round 7 of the label review (2026-11-20): what was built, what
was decided, and what came out of it. A review of where the project stands and what to do next follows. The versions
named here (releases, gold, tags) are listed in [VERSIONS.md](VERSIONS.md). The lessons behind each step are in
[AGENT_NOTES.md](AGENT_NOTES.md).

## At a glance

| period | phase | outcome |
|---|---|---|
| 2026-07-15 – 09-05 | nnU-Net pipeline, loss experiments, thesis text | `wood-seg` CLI; ResEnc-L wood-defect trainer; research proposal |
| 09-24 – 09-30 | Self-training | teacher (Dataset002) → pseudo-labels on 31 logs → student (Dataset011): mean fg Dice 0.666 → 0.703 |
| 09-30 – 10-06 | Agent-reviewed labelling | `wood-seg annotate`; zero-labour labels score 0.709 vs CVAT; an agent test used up a week of one subscription |
| 10-07 – 10-11 | Scan ends, bark as a layer | label 7 for partial scans; bark relabelled on all 52 volumes, approved by the author on 10-11 |
| 10-11 – 10-13 | Crack, rot and knot studies, final run | **release 2026-10-13**, gold v1; pipeline vs gold 0.797 |
| 10-18 – 10-19 | Claude's review of the release | void step, rulings, audit page; **release 2026-10-19**, gold v2 |
| 10-25 – 10-29 | Review 2, rounds 1-3 (notes, 504 pins, 226 drawings) | pins as local fixes, drawn lines and areas; **releases 10-26, 10-27, 10-29** |
| 11-08 – 11-15 | Rounds 4-5 (117 + 106 drawings) | planes along the log; bark learned from drawings; **releases 11-12, 11-14** |
| 11-17 – 11-18 | Round 6 (271 drawings), GPU benchmark | galleries, inner bark; **release 11-18**, gold v8; Dataset012 and arms b01/b02/b05/b05c start |
| 11-19 – 11-20 | Round 7 (227 drawings), gold v9 | seam, rot zone; gold bark audit approved; b05 scored 0.776; **release 11-20 in progress** |

## Phases

### 1. The segmentation pipeline (2026-07-15 – 09-05)

- 07-15: project set up as a clean nnU-Net v2 pipeline (`wood-seg prepare / plan / train / predict`, 3D Slicer
  export). 07-18/20: per-experiment config overrides with aliased trainers; boundary, blob and focal Tversky losses;
  pseudo-labelling and self-training commands.
- 08-03: prediction hardened against CPU-RAM OOM on whole logs; cluster data prep; the ClusterFIT partition table
  (now in `CLAUDE.md`). 08-07: thesis chapters (introduction, state of the art, results). 08-15/18: post-processing
  rules (largest wood component, morphological opening). 08-31: BlobLoss fixed.
- 09-03/05: research proposal (losses, augmentation, unlabelled data, evaluation); checkpoint cleanup per fold.
- Data: 21 annotated parts of 5 logs (CVAT, `data/raw/labels`) and 32 unannotated logs (DUB_32's zip is truncated, so
  31 are used).

### 2. Self-training (09-24 – 09-30)

- Teacher `d2:e02_baseline`: Dataset002, 5-fold leave-one-log-out over the 5 gold logs. Round-1 pseudo-labels on 31
  logs; student `d11:e02_baseline` on Dataset011 (21 parts + 31 pseudo logs), folds 31-35 hold out the gold logs.
- Teacher → student mean fg Dice 0.666 → 0.703: bark +0.10, crack +0.07, insect +0.10 (almost all dub_37), healthy
  wood -0.05. Both models put insect damage on dub_11/dub_5, which have none. Fold 0 of Dataset011 is circular.
- These two models are still the voters of the labelling pipeline.

### 3. Agent-reviewed labelling (09-30 – 10-06)

- `wood-seg annotate`: consensus of the two models, component candidates, review tasks, crops, a review page with
  2,173 items; agents reviewing the queue in Claude Code (laptop, then cloud sessions from 10-04).
- On the 5 gold logs: zero labour 0.709, perfect review of the rot+insect queue 0.771, of everything 0.780.
- Agent test on 255 gold items: 84 % agreement when it commits, 43 % commit rate. It exhausted one subscription's
  weekly limit, so agent runs now need the author's go with an item count.

### 4. Scan ends and bark as a layer (10-07 – 10-11)

- 10-07: partial scans at the log ends get label 7 (ignore).
- 10-08 – 10-11: the author judged CVAT's bark wrong, so bark became a layer from the surface to the cambium.
  Branches `bark-layer` (geometry), `bark-model` (the models' inner edge), `bark-polar` (candidate D: one depth per
  angle under a smoothed outline, below the furrows), with a per-log choice of D or the models' line.
- 10-11: the author reviewed and approved all 52 volumes; merged into master (e3cd97c); gold v2 bark in
  `data/raw/labels_bark_v2`.

### 5. Crack, rot and knot studies, and the final run (10-11 – 10-13)

Three sessions in parallel, each with the author's answers to a short list of convention questions:

- **Cracks** (`crack-labels`): the error is mostly width; cracks redrawn from the CT with one voxel of margin; the gap
  under lifting bark is background; transverse branched networks are insect galleries.
- **Rot** (`rot-levels`): rot only where the CT shows decay (Q1-Q6); levels core/wide per object on a review page
  (371 object choices); GPU stage 2 re-predicted the 31 logs without the rot-to-crack rule (~50 GPU-h, approved).
- **Knots** (`knot-bark`): knot bands under the bark become wood unless they reach 10 mm deep; the bright stripe on
  DUB_2/29/35/39 is a growth ring (wood).
- **Background and healthy wood**: the models call air "Healthy wood" by the litre; `annotation/background.py`
  fixes it from the CT.
- 10-13: the three branches merged into master, final labels built once: **release 2026-10-13** (26c2bf6), gold v1
  (`labels_final`), pipeline vs gold 0.797, crack 0.871. QA against every human decision found 9 relabels the crack
  redraw had turned into air; fixed the same night.

### 6. Claude's review of the release (10-18 – 10-19, `review-fixes`)

- Air inside the log takes the defect it belongs to (`annotation/voids.py`); rulings for decisions taken while the
  author was away (`configs/rulings/`); speckle fix; a blind audit of 120 items on a review page.
- **Release 2026-10-19** (1d4a431), gold v2 0.784 (the earlier 0.797 counted an artefact both sides shared).
- The benchmark was prepared (Dataset012 plan, arms b01-b04, 2-epoch smoke runs) and held for the author's go.

### 7. Review 2, rounds 1-3 (10-25 – 10-29, `review-2`)

| round | input | release | what changed |
|---|---|---|---|
| 1 | the author's notes on 11 logs | 2026-10-26 (gold v3) | `reconcile`: insect and crack that touch are one object; rot vs crack by the tissue around the air; bark trim |
| 2 | 504 pins on 28 logs (page TsXb) | 2026-10-27 (gold v4) | pins as local fixes (`pins.py`), all 491 targeted pins hold; bark refine replaces the ray trim; insect holes |
| 3 | 226 drawings, 200 of them areas | 2026-10-29 (gold v5) | areas read by class, never painted; lines as traces; dim tissue split; air bubbles in bark; 4,239/4,428 records hold |

`review-2` was last pushed after round 3 (7670ea0). Everything since is on this laptop only.

### 8. Rounds 4-5, the page draws along the log (11-08 – 11-15)

- 11-08: the page takes drawings on 16 radial planes through the log's axis (19 % of the author's pins repeated one
  fix over 3+ frames). A non-breaking tidy branch (`tidy-2026-11`): shared helpers, knot subpackage, README and indexes.
- Round 4 (117 drawings, DUB_4 mostly): bark presence learned per log from the drawings (0.958 held out on DUB_4);
  crack mouths at the surface are Crack. **Release 2026-11-12** (47e82d4), gold v6.
- Round 5 (106 drawings on DUB_36/40/39): calibrate on the drawings before coding a rule; closed pockets are a
  defect; crack within 2 mm of rot is rot; knot specks; stripe-log knot zone. **Release 2026-11-14** (74db461), gold v7.
- 11-17: with the author's go, `review-2` (rounds 1-5) merged into master locally (e777836, not pushed).

### 9. Round 6 and the GPU benchmark (11-17 – 11-19)

- 271 drawings on 11 logs. Insect galleries cut across the log (`voids.galleries`), the inner bark as a per-log
  offset (`deeper_mm` on six logs), bark on bare sides gated by a presence model pooled over logs and the models'
  consensus, tissue specks. An audit of all 31 logs, not just the drawn ones, found bark bands on bare wood on
  DUB_8/9/20. A first build had 8,109 insect pieces under 5 mm³ and was rebuilt with a 3-D size filter.
- **Release 2026-11-18** (62b6e9e), gold v8: pipeline vs gold 0.831, insect 0.569 (was 0.340, because gold insect
  now follows the same rules; insect vs the hand labels is 0.215).
- Benchmark: Dataset012_WoodBench (release 2026-11-18 + gold v8, code `bench/2026-11-18`). Arms: b01 ResEnc-L + wood
  recipe, b02 vanilla ResEnc-L, b05 nnFoundationCNN fine-tuned, b05c the same network from scratch. b01 first ran out
  of memory (6 preprocessing workers > 60 GB); b05 needed nnU-Net master's sampling-location step.

### 10. Round 7 and gold v9 (11-19 – 11-20)

- b05 scored: vs gold v8 mean 0.776 (teacher 0.683, student 0.687; +0.09 paired, 5/5 logs); vs the hand labels
  knot 0.822 and rot 0.758, the best of all models.
- Gold v8 still had bark over bare wood on dub_11/dub_37/dub_3; `bark-refine --gold --gold-gate` removes it. **The
  author approved gold v9 bark** (11-20).
- 227 new drawings on 19 logs, plus Claude's manual review of the logs the author did not draw on (Claude pins
  with a z range). New rules: the thin air seam between attached bark and wood (`seam.py`, per log); fissure networks
  in DUB_36's decayed heartwood are rot (`rot_zone.py`, DUB_36 only); galleries reach the inner-bark offset.
- A code review of rounds 6-7 (this session) found that 21 earlier insect line points and one Background area no
  longer held. The round-7 session fixed all five findings before the release.
- **Release 2026-11-20 in progress** (gold v9), to be built from the commit after those fixes.

## Review (2026-11-20)

### What is in good shape

- **Every release can be traced.** Each README names its commit, the folder has `SHA256SUMS`, `qa.json` and per-log
  provenance, and the gold is rescored each round. Each release now also has a git tag (`labels/<date>`), the
  registry (`configs/versions.json`) and, from the next release on, `release.json`.
- **The process converged on something that works:** read a batch of drawings as one idea, calibrate on them, write
  a rule with tests, dry-run it on all logs, look at crops of random hits, pilot, then rebuild. Most rounds found
  their biggest problem through crops, not totals.
- **Tests and notes:** about 400 unit tests (no GPU needed); `AGENT_NOTES.md` records the failures, so later sessions
  don't repeat them.
- **The models:** the first benchmark arm trained on the corrected labels (b05) beats both earlier voters on all
  5 gold logs.

### Risks and problems

1. **Nothing since 2026-10-29 is backed up off this laptop.** Master's merge of rounds 1-5, `review-2` (rounds 4-7),
   `tidy-2026-11`, the cleanup branch and all the tags exist in one place. The cluster holds tarballs, not history.
   This is the most urgent item. Pushing is the author's call.
2. **The gold moves with the rules.** v1 → v9 in five weeks. Since v8, insect in the gold follows the same rules as
   the logs, so "pipeline vs gold" partly measures self-agreement (insect 0.569 vs gold, 0.215 vs the hand labels).
   Scores are comparable only within one gold version. The thesis needs one frozen gold for the benchmark, with
   the hand-label comparison as the independent check for knot, rot and insect.
3. **There is no stopping rule for the labels.** Seven review rounds, each adding per-log rulings (bark `deeper_mm`
   on 8 logs, seam on 7, rot zone on 1, learned presence on DUB_4). Each one fixes what the author saw, but together
   they weaken "the procedure generalises" and make every rebuild slower to check. A dataset freeze date is needed.
4. **Regressions between rounds are found by hand.** The round-7 regression (earlier drawings no longer holding)
   was found by comparing `pins.json` files manually. The release script should fail when a pin that held in the
   previous release stops holding without a later pin over it.
5. **Branches.** `review-2` has been the working trunk for four weeks, with master behind it (rounds 6-7 unmerged).
   `tidy-2026-11` and `cleanup-2026-11-20` sit beside it. Ten merged branches and three worktrees are still around
   (`crack-labels`, `knot-bark`, `rot-levels` worktrees); `bark-exp2` and `trial-merge` hold one unmerged commit each.
6. **The big modules keep growing.** `annotation/pins.py` (900+ lines), `voids.py` (650+), `annotation/cli.py` (940+).
   Their module docstrings serve as changelogs, dated by round. They work, but each round's rule meets every earlier
   rule only in the pins step, and that is where the regressions appear.
7. **The review page lives on two claude.ai accounts** (round 1 on one, rounds 2-7 on the other). A session signed in
   to the wrong one sees nothing.

### Recommendations, in order

1. Push `master`, `review-2`, `tidy-2026-11`, `cleanup-2026-11-20` and the tags (`git push origin --all &&
   git push origin --tags`), after the 2026-11-20 release.
2. After that release: merge `review-2` into master, then `cleanup-2026-11-20` (it already contains `tidy-2026-11`).
   From then on, one short branch per round off master, merged at its release.
3. Declare a dataset freeze (e.g. release 2026-11-20 = dataset v1.0, gold v9; tag `dataset/v1.0`) and run the
   benchmark arms against it. Further rounds become v1.1 with their own gold version, rescored separately. The
   research session's `docs/NEXT_PHASE.md` (2026-11-20) plans the freeze for about 1 December, with a stop rule for
   label rounds and the per-log conventions to harmonise first.
4. Add the "held before, not now" pin check to the release script as a gate, and the code version to each log's
   `provenance.json`.
5. Delete the merged branches and worktrees once pushed (list below). This needs the author's go, though everything
   there is merged and on origin.
6. Next phase: `docs/NEXT_PHASE.md` (dataset v1.0, benchmark, voxels to sawmill decisions). Benchmark questions open: b01 (wood recipe) vs b05
   (pretrained), b05 vs b05c (what pretraining buys), b02 (what the recipe buys).

Merged and safe to delete after pushing: `agentic-annotation`, `scan-ends`, `bark-layer`, `bark-model`, `bark-polar`,
`crack-labels`, `knot-bark`, `rot-levels`, `final-labels`, `review-fixes` (worktrees `../wood-defect-seg-crack`,
`-knot`, `-rot`). `bark-exp2` holds one unmerged experiment (2026-10-09, inner-bark class) and `trial-merge` one local trial merge
(2026-10-13). Keep them or drop them.
