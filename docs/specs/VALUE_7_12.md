# Spec: value items 7-12 (knot objects, sound/dead knots, sapwood, scanner resolution, scaling, second annotator)

Written 2026-11-27 on branch `value-7-12` (off `dataset-v1` c2c45b4) for a later session. It turns rows 7-12 of
the value table into work packages. Read first: `CLAUDE.md`, `docs/AGENT_NOTES.md`, `docs/NEXT_PHASE.md` (Phase 1
and 2: this spec refines 2.1-2.3, 1.4-1.5 and the second annotator), `docs/DEFECT_ANNOTATION_GUIDE.md`.

## Ground rules for the session that implements this

- **The released labels do not change.** Every package here adds *new* layers or tables next to the 8-class label
  maps (`<log>.nii.gz` with 0-7). A heartwood/sapwood volume, a knot instance volume and a knot attribute table are
  separate files. The benchmarks and the v1.0 package keep working unchanged.
- **The labels to build on:** the latest release on the cluster (`data/release/final_labels_<date>`, round 8 is
  `final_labels_2026-11-26`) and gold v10 (`data/raw/labels_final_v10`). Read the release date from
  `configs/versions.json`, never hard-code it.
- **Ask the user before:** GPU training (give GPU-h), any agent run on the subscription (give the item count),
  any page that asks for clicks (give the click count and minutes), merging into `master`.
- **Heavy work through `sbatch`** (CLAUDE.md partitions; `--exclusive` for arrays; avoid node cf-prod-node-038).
- **Measure on real crops first**, then write the rule (the skill `improving-defect-annotations`). Pilot on 3 logs
  before any 31-log run.
- **Tests:** each new module gets synthetic tests in `tests/` (scratch venv, CLAUDE.md command).

## Status (2026-11-29, branches value-7-12 and sawmill-layers)

| Item | State | Where |
|---|---|---|
| 7.1 pith | done: refined on ring centres, eye check of all 52 cases (`configs/rulings/pith.json`) | `pith.refine_line`, `scripts/value/pith_check.py` |
| 7.2 pieces | done: kinds knot / trace (+ shoot) / speck / edge, steep flag | `knots.kind` |
| 7.3 instances | done on release 2026-11-26: splits of merged knots, joins of fragments | `data/derived/knots/2026-11-26/` |
| 7.4 spot check | done: the user's 40 answers (2026-11-29) drove the fixes; Claude's blind 40 on table v2: 37/40 | sawmill page |
| 7.5 model vs gold | done for b01 (held-out fold 5 on the 21 gold parts) | `scripts/value/knot_match.py` |
| 8 sound / dead | proposal per knot; Claude's blind check 39/40 sound vs not; click page optional | `knot_state`, `data/derived/knot_state/` |
| 9 sapwood | 9a: not visible except a dry outer band on 8 logs; 9b: kept as a dry band (user's decision) | `data/derived/dry_band/` |
| 10a coarse copies | done: CT Log and TreeTrace grids, what-survives table | `data/derived/coarse/2026-11-26/` |
| 10b, 11 | not started: GPU training, ask first | |
| 12 second annotator | not started: needs a person | |

## Order and dependencies

```
7 knot instances ──► 8 sound/dead per knot ──► (Phase 2.2 grading engine)
9 sapwood layer (independent; 3-log feasibility first)
10 coarse copies: 10a "what survives" table (CPU) ──► 10b model at coarse resolution (GPU)
11 CV + scaling (running in Phase 1) ──► report
12 second annotator: needs a person; Claude prepares the kit
```

Suggested sequence: 9a feasibility (1 day, decides whether 9 goes ahead) → 7 → 10a → 8 → 9 → 10b → 11 report.
12 runs whenever the annotator is available.

| # | item | Claude | user | compute |
|---|---|---|---|---|
| 7 | knot instances + pith line | 4-7 days (half exists) | ~1 h spot checks | CPU, ~31 × 15 min |
| 8 | sound vs dead per knot | ~1 week | 2-3 h clicks (a few hundred knots) | CPU |
| 9 | heartwood/sapwood layer | 1 day feasibility, then 1-2 weeks | 1-2 h line approval | CPU |
| 10 | coarse-resolution copies + table | ~1 week | reading results | 10a CPU; 10b ~50 GPU-h |
| 11 | CV + scaling curve | 3-4 days of analysis | reading results | already granted in Phase 1 |
| 12 | second annotator | 1-2 days (kit + analysis) | find the annotator | annotator: ~1-2 h per sub-volume |

---

## 7. Knot instances and the pith line

**Why:** wood science and grading count knots and measure their diameter, angle and length. Plain connected
components merge knots at the pith (DUB_10's 249 mm "knot").

**What exists (dataset-v1):**
- `src/wood_seg/analysis/pith.py`: pith line by gradient voting every 8 slices, then median-smoothed and interpolated.
- `src/wood_seg/analysis/knots.py`: `instances()` splits knot voxels outside a 20 mm core round the pith into
  components (≥ 50 mm³) and gives the core voxels to the knot they connect to; `measure()` (azimuth, insertion,
  inclination, radial extent, diameter across the knot's own axis, short axis, surface, rot share, volume); `match()`
  compares two knot tables.
- `scripts/release_v1/knot_table.py`: runs it per log. Tried on DUB_10/15/27 (17/123/80 knots).

**To do:**
1. **Check the pith line.** There is no ground truth. Render, per log, 6 cross-sections with the pith marked and
   one longitudinal plane through it (`bark.pipeline.slice_of`, never `np.take`). Acceptance: on all 31 logs, within
   ~5 mm of the ring centre by eye; flag the logs where it fails (star shakes, off-centre pith, rot at the centre).
   A tracked fallback for those logs: the centre of the fitted ring ellipses.
2. **Fragments vs pin knots.** DUB_15's 123 knots are mostly 5-20 mm across. Decide whether the small pieces are
   pin knots or fragments of one knot cut by a crack or a label gap: merge pieces whose axes are collinear (same
   azimuth ±10°, consecutive radial ranges, gap ≤ 10 mm) before measuring. Show the merge on a few logs.
3. **Write the instance volume** `knots/<log>.nii.gz` (int32, 0 = none, the knot id) and `knots/<log>.csv` (one
   row per knot, the `measure()` columns plus `pith_ok`). Run on the 31 logs and the gold parts (sbatch array,
   `--exclusive`).
4. **Spot-check page** (artifact, the audit page pattern of `scripts/release_v1/audit_page.html`): 40 random knots,
   stratified by size; per knot a cross-section at insertion, a plane along its axis, the instance outline; the user
   answers "one knot / several knots merged / a fragment / not a knot". About 15-20 min. Acceptance: ≥ 85 % "one
   knot" (Johansson et al. 2013 found 88-94 %); otherwise fix the split and repeat.
5. **Model vs labels per knot** with `match()` on the gold (and on the CV out-of-fold predictions once 11 is done):
   detection rate, diameter error (compare with the published 3.4-5.1 mm), angle and insertion errors.

**Risks:** knots that cross a crack or rot get split; whorls with several knots at one height can merge outside the
core. Both show on the spot-check page.

## 8. Sound vs dead knot, per knot instance

**Why:** EN 1316-1 and EN 975-1 both grade sound and unsound (dead, loose, rotten) knots differently. It is the
biggest attribute the dataset lacks. It is a property of a knot, not a voxel class, so the label maps do not change.

**Physics to check on crops first:** a dead knot is a branch that died and was overgrown. In CT that can show as a
dark ring (bark encased round the knot: the "bark rim" the conventions already label Knot), a dark or hollow core,
rot in contact, lower density than the sound knot part, and a knot that stops short of the surface (overgrown).
A sound (intergrown) knot is bright and continuous with the wood round it. Check which of these shows on oak at
this resolution on 20 knots before choosing features.

**To do:**
1. **Features per knot** (on top of `measure()`): rot share of the rim (exists), dark-core share (CT below the
   knot's median by a margin, inside the knot), dark-ring share (a thin dark shell between knot and wood), density
   contrast knot vs ring of wood round it, reaches_surface, and where along the knot these start (a knot often
   is sound near the pith and dead farther out: store `dead_from_r_mm`, not just a yes/no).
2. **Proposal:** a simple rule or a logistic model on the features gives sound / dead / unsure per knot.
3. **Click page** (artifact with the `db` capability; the `artifact-capabilities` skill): one card per knot with
   ≥ 10 mm diameter (smaller knots do not change an EN 1316-1 class; check the count first, expected a few hundred
   over 31 logs), 3 views, the proposal preselected; buttons sound / dead / partly dead (from radius …) / not a knot
   / unsure. Order by the proposal's uncertainty so the user can stop early. Bind decisions to the knot table's
   revision (a hash of the instance volume).
4. **Learn from the clicks:** refit the proposal on the clicked knots with log-grouped cross-validation; report
   accuracy. If ≥ 90 %, the rest of the knots take the proposal; else the page shows more.
5. **Output:** columns `state` (sound/dead/partly), `dead_from_r_mm`, `state_source` (click/model) in
   `knots/<log>.csv`.

**Do not:** paint dead knots as a new voxel class or change Knot/Rot labels from this.

## 9. Heartwood/sapwood boundary as a layer

**Why:** oak sapwood is not durable and is often cut away, so its width matters for oak in particular. TreeTrace
labels heartwood and sapwood too.

**Key observation from the label work:** the "dark, dried band under the bark" on DUB_14/16/17/18/22/23/36/40 is
very likely the sapwood of stored logs (sapwood dries faster and loses density in CT; heartwood with tyloses keeps
its moisture and extractives). On those logs the contrast should be strong. On the others it may be weak.

**9a. Feasibility, 1 day, before anything else.** Three logs: DUB_14 (dark band), DUB_10 (no band), and one gold
part. Unwrap each into the polar frame of the bark line (`bark.polar.frame`/`unwrap`, rows = depth below the
inner bark line, columns = angle), look for a grey step parallel to the rings 5-60 mm below the bark, and measure
its contrast against ring-to-ring variation. Decision: go ahead on logs where the step is visible; for the rest,
report "not visible in this CT" rather than guessing. Show the user the three strips before 9b.

**9b. The layer.**
1. Boundary as one depth per angle per slice by dynamic programming (`bark.solve.solve_closed`, max jump between
   angles, `z_prior` along the log), cost from the grey step and ring parallelism, measured from the bark's inner
   edge (the released bark layer).
2. Output `sapwood/<log>.nii.gz`: 0 outside the wood, 1 heartwood, 2 sapwood (Bark, Background and label 7 stay
   0). Never written into the 8-class map. Plus `sapwood/<log>.json`: width per angle sector (mm), mean, and the
   number of rings in the sapwood if the rings are countable (oak sapwood is commonly about 10-30 rings).
3. **Approval page** like the bark approval of October: per log, 8 sector strips with the line; the user approves,
   moves it with a few points, or marks "not visible". About 1-2 h for 31 logs.
4. Check against the literature range for oak sapwood width, and, if ČZU has heartwood measurements, against them.

**Risk:** fresh logs may show no contrast at all. 9a decides; do not build 9b on the dark-band logs alone and call
it general.

**Outcome (2026-11-27, the user's decision).**
- **9a:** the step is visible only on the dark-band logs. On DUB_10 and the gold part the grey rises smoothly with
  depth, so the other 23 logs are reported as "not visible in this CT".
- **9b found the band's foot,** 13–17 mm under the inner bark edge on all 8 dark-band logs, but it is not read as
  the sapwood boundary:
  - the band holds only 3–7 rings, against 10–30 for oak sapwood;
  - it is nearly equally wide on all 8 logs;
  - a search 25–95 mm deep finds no further step.
- **Decision:** the layer is kept as a *dry outer band* (probably the dried outer part of the sapwood, a storage
  effect), with no approval page. Code: `scripts/value/dry_band_layer.py`; output:
  `data/derived/dry_band/<release>/<log>.nii.gz` (0 outside, 1 wood below the band, 2 the band) with `.json` and
  `.png`.
- **Not done:** the true heartwood/sapwood boundary (it does not show in this CT), and the ČZU comparison.

## 10. Coarse-resolution copies (industrial scanner) and the results table

**Why:** answers "what survives at scanner resolution", the industrial partner's first question.

**Two target grids:** 1 × 1 × 10 mm (MiCROTEC CT Log: in-plane × in-plane × along the log) and 1.1 × 1.1 × 5 mm
(TreeTrace).

**10a. Degraded copies and a "what survives" table (CPU, no training).**
1. **CT:** average over the target voxel (block averaging along the log over 10 or 5 mm, area averaging in-plane),
   not nearest-neighbour, which a real detector does not do. Add noise at 2-3 levels, because the CT Log noise for oak is
   unpublished; report results per level.
2. **Labels:** per target voxel, the class fractions (stored as a 7-channel uint8 fraction map) and a hard label
   by majority with the priority order insect > crack > rot > bark > knot > wood. Keep both: small defects vanish in
   the majority label but not in the fractions.
3. **Table per class and log:** share of volume kept by the majority label, objects (connected components, knot
   instances from 7) that keep ≥ 1 voxel, and knot diameter error measured on the coarse labels against the
   full-resolution instances. Prediction to test: knots ≥ 10 mm, rot and bark survive at 1 × 1 × 10 mm; cracks
   and galleries do not.
4. Store the coarse copies under `data/derived/coarse_<grid>/` on the cluster (not in the v1 package unless the
   user wants them there; size about 1/10 to 1/20 of the full data).

**10b. Models at coarse resolution (about 50 GPU-h, ask first).**
1. The current best model on the coarse CT upsampled back to full resolution: expected to fail; one number.
2. Retrain the workhorse recipe (b05 settings) on the coarse copies of the training logs, test on the gold's
   coarse copies. One run per grid.
3. Per class: Dice, object detection, knot diameter error, against full resolution. This is the paper table.

## 11. Cross-validation and the scaling curve

**Status:** running in Phase 1 (`scripts/release_v1/phase1/`: `splits.py`, `build.sh`, `train.sh`; Dataset012 with
folds 6-15; scoring job pending on 2026-11-27). Do not resubmit; read `docs/NEXT_PHASE.md` "Status" and the memory
note `project_next_phase` for the job ids.

**To do when the runs finish:**
1. **Trees vs logs** (decision 8 of NEXT_PHASE): if several sections come from one tree, regroup the splits by tree
   before reporting; ask the user if unknown.
2. **CV report:** per log and per class, out-of-fold Dice against (a) the labels, (b) the user's pins on that log,
   (c) the audit points on it; intervals by bootstrap over logs.
3. **Scaling curve:** fit D(n) = D_max − (D_max − D_0)·e^(−kn) per class on the nested subsets; report the 16 → 31
   gain per class and the predicted gain from 31 → 62 logs. The decision rule of 1.5 (under 0.01: label quality,
   not more logs).
4. The out-of-fold predictions feed 7.5 (knot matching on 31 logs instead of 5) and the label-error triage (1.8).

## 12. A second annotator

**Why:** an independent number for label quality (RQ1) and for the methods paper (RQ5): nobody but the author has
judged these labels from scratch.

**Claude's part (1-2 days):**
1. **Sampling:** 4-6 sub-volumes, about 64 × 64 × 64 mm, random over the 31 logs but stratified so that each class
   appears in at least two (fixed seed; written to `configs/second_annotator.json`). Exclude label 7 and the
   drawn frames of the review page (so the annotator does not label what the user already decided).
2. **Kit:** CT crops as NIfTI + an empty segmentation with the 7 named segments for 3D Slicer, a one-page
   instruction sheet (the conventions from the release README, shortened), and a timing sheet (minutes per
   sub-volume, per class).
3. **Analysis:** per class Dice, surface Dice at 1 mm, and object F1 between the annotator and (a) the released
   labels, (b) the gold procedure; the annotator's time against the user's drawing time (the effort ledger).

**The user's part:** find the annotator (the earlier CVAT annotator is the natural choice), agree on the time (about
1-2 h per sub-volume), send the kit. Nothing here spends Claude quota.

---

## Starting prompt for the implementing session

> Read `docs/specs/VALUE_7_12.md` on branch `value-7-12` (worktree `~/wood-defect-seg-value`). Start with 9a (the
> sapwood feasibility on DUB_14, DUB_10 and one gold part) and show me the strips; then item 7. Follow the ground
> rules at the top of the spec.
