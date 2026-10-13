# Knot labels near the bark (design)

## Problem
Measured on 2026-10-11 (held-out folds, 2-model vote with the bark layer, against gold v2, 20 of the
21 annotated parts; findings page https://claude.ai/artifact/FMG5xT6qgyX7duPRhYS955):

- Knot Dice is 0.786. About 96 % of the error is outline, misses are 1.9 %, false knots 2.4 %. The
  models' knot volume is 0.99× CVAT's. CVAT's outlines carry drawing artifacts (boxes, stripes,
  bridges, a hollow knot), and on 109 real knots a knot-axis frame solver (CT edge, smoothing) lost to
  the plain model outline (median polar Dice 0.63 / 0.72 vs 0.74). Knot outlines away from the bark
  stay as the models draw them.
- **False knot bands under the bark.** On DUB_2/39/35/22, 10–20 % of the final Knot voxels lie
  0–3 mm below the bark layer (gold: 6 %). They are flat strips, about 3 mm thick, parallel to the
  bark, and on DUB_2 they chain dozens of real knots into one 878 cm³ component.
- **Real branch stubs become Bark.** Since 2026-10-11 knots do not keep their label inside the bark
  layer (the models call bright bark "knot", 43 % of DUB_22's knot voxels). That also turns real stubs
  that cross the bark into Bark (dub_37_part1 #43) and overrides four of the user's knot keeps
  completely (DUB_4|2|174, DUB_17|2|692, DUB_22|2|779, DUB_40|2|712) and DUB_36|2|693 half.

## Decisions (user, 2026-10-11)
- One Knot class: sound and dead knots are not told apart (no bark ring is resolvable at
  0.6–0.8 mm in about 130 inspected knots).
- A dead knot's bark rim, where visible, is Knot.
- A branch stub crossing the bark layer is Knot inside the layer only where it continues below the
  bark/wood boundary. Bright bark that the models call knot stays Bark.
- A knot ends at the end of its bright core (the models' extent), not CVAT's narrow trace to the
  surface.
- Approach: a path-to-depth rule below the bark (below). No outline solver, no retraining.

## Definitions (go into docs/ANNOTATION_GUIDELINE.md and DEFECT_ANNOTATION_GUIDE.md)
- Knot: the dense branch wood, from the pith to the end of its bright core, including a dead knot's
  bark rim and a stub that sticks out through the bark.
- A thin bright band parallel to the bark, directly below it, is wood, not knot.

## Design
CPU only, one log (or annotated part) per Slurm array task. Slices without a bark boundary
(layer code UNTOUCHED, outside the valid scan range) are left alone.

### 1. Depth below the bark (`annotation/knot.py`)
- Per slice, from the bark layer: signed depth `s` in mm below the bark/wood boundary, or below the
  bare surface where there is no bark. It is measured inside the log's envelope (closed with a 5 mm
  disc, holes filled) minus the bark, so air inside the log (cracks, cavities, coded OUTSIDE in the
  layer) does not count. Bark and air have `s <= 0`.

### 2. A path to depth, in 3-D
Knot voxels from the air down to `D_KEEP_MM + 2` form a graph (26-neighbours). A step may get at most
`TOL_MM` = 0.5 mm shallower and costs its length minus the depth it gains, so going straight down is
nearly free and moving sideways along the bark costs its full length. A voxel **reaches depth d** when
a path from it to a knot voxel at least d mm deep costs at most `COST_MM` = 6 mm.

Tested on real data (2026-10-12). A ray in one slice along the inward normal, the first version,
removed 30–97 % of CVAT's knot near the bark on the annotated parts: many knots near the surface run
tilted along the log, and a single slice cuts them short. A path with no cost limit kept almost every
band on DUB_2, because bands touch the knot network. With the cost limit the bands go (85–90 % of the
knot 0–4 mm under the bark on DUB_2/35/39/22/40) and real knots stay.

### 3. Rules
- **Band**: a Knot voxel with `0 < s <= Z_BAND_MM` (4 mm), within 5 mm of bark, that does not reach
  `D_KEEP_MM` (10 mm), becomes Healthy wood, unless its connected piece of such voxels is at most
  `SMALL_MM` = 12 mm along and across the log. Bands are sheets: on DUB_2/35/39 the removed pieces run
  hundreds of millimetres along the log, and pieces of 12 mm or less hold under 1 % of their volume.
  Small compact pieces stay Knot: oak's epicormic knots are real, shallow and a few millimetres across.
- **Ring rim**: a removed band also takes the knot below it, down to `RIM_MM` = 8 mm, that does not
  reach 10 mm. The bright ring under the bark the bands come from is up to 7 mm thick where the boundary
  undulates; with the 4 mm zone alone its lower rim stayed Knot (the user's review, 2026-10-13: "the
  ring under the bark as knot as well"; DUB_39 slab: 14,631 rim voxels, now 27). An 8 mm zone instead
  removed real compact knots 4–12 mm under the bark on dub_37 whose deep end lies outside the part; the
  rim rule only reaches knot that touches a band.
- **Stub**: a Knot voxel in the bark layer is in the stub mask, and keeps Knot inside the layer, when a
  path through knot goes straight out to it from at least `D_STUB_MM` (6 mm) below the bark/wood
  boundary, every step losing at least `OUTWARD` = 0.9 mm of depth per mm of path (about 25° off the
  depth direction, 26-neighbour steps). Earlier versions leaked bright bark (DUB_18/22/40), which the user
  saw as "bark taken as knot" (2026-10-13): a cost-limited path into the bark kept 25–40 mm wide strips, a
  40° cone kept bark 6 mm beside a stub, and free steps along the log spread a stub 30 mm along it
  (DUB_22). A stub tilted along the log keeps only part of its bark section (66 % at 15°, 21 % at 30°);
  the rule errs toward Bark. 26 % of CVAT's knot inside the layer on the annotated parts passes.
- **Human keeps win**: voxels of components the user kept as Knot (the same voxels `apply.build`
  writes for a keep) are never bands and are always in the stub mask. Consensus and component ids do
  not change, so all 1,004 human decisions stay keyed as they are.
- The thresholds are recorded in `knot/report.json` and in the revision.

### 4. Assembly order
1. Component decisions (human > agent > default), as now.
2. Knot near-bark step (only for logs whose knot review is approved, section 5): bands become
   Healthy wood; the stub mask is computed.
3. Bark layer: inside the layer, insect, crack and rot keep their label as now, and Knot keeps its
   label where the stub mask is set. Everything else becomes Bark.
4. Label 7 outside the valid range.

`apply_layer` gets an optional keep mask. The knot step lives in its own module with one hook in
`_apply_case`, so the crack and rot branches, which change other parts of the assembly, merge
cleanly.

### 5. Outputs and review
- `wood-seg annotate knot [--gold] [--index i | --only CASE]` writes per log `knot/report.json`
  (thresholds, revision, voxels removed and kept by depth, the overridden human keeps restored) and
  images: unwrapped bark-frame strips at six positions along the log with removed bands and kept
  stubs drawn in, and up to four spot checks (the largest removed bands and kept stubs).
- `wood-seg annotate knot-report` builds `data/annotation/knot_review/index.html` (same pattern as
  the bark page): per log the proposal "apply", the strips and spot checks, and two buttons, apply or
  leave as is. Export file `kind: "knot"`, pushed with `scripts/annotation_sync.sh push-knot FILE` to
  `data/annotation/human_knot/`. About 31 decisions plus spot checks.
- Decisions are bound to a revision: sha1 of the thresholds and the log's `bark/layer.nii.gz`. In `apply`
  the user's decision on the current revision counts, else their latest one on an earlier revision, else
  the proposal, apply (the user, 2026-10-13: not reviewed means proposed; exports already made stand). The
  page proposes the earlier decision and has "Accept all proposals".
- The images draw only knot that stays Knot. Drawing all model knot showed bright bark inside the layer,
  which becomes Bark, as if it were kept (the user's review, 2026-10-13).
- Gold v2 (the annotated parts): the stub rule only, applied to the CVAT knot (CVAT has no bands).
  `wood-seg annotate knot-gold` patches gold v2 in place (only CVAT knot in the layer that is Bark in
  gold v2 and on a stub), because gold v2 also carries later fixes (the rot fix on dub_37, 2026-10-12)
  that a rebuild from CVAT would undo. `write_gold_v2` applies the same rule when gold v2 is rebuilt.
  About 0.13 % of the gold knot volume changes back to Knot.

### 6. Validation before the 31 logs
- Annotated parts, held-out predictions: knot Dice against gold v2 (with stubs) with and without the
  rules; the share of CVAT knot volume 0–4 mm under the bark that the band rule would remove (target
  at most 5 %). This sets the thresholds. Measured before the size rule (COST_MM 6): mean knot Dice
  0.7610 → 0.7598; 8.5 % of CVAT's near-bark knot removed, 69 % of that in two CVAT sheets on
  dub_37_part3 (38–40 mm long, about 1.7 mm thick: bands by the definition above), 0–1 % on 18 of the
  21 parts.
- DUB_2, DUB_13, DUB_22, DUB_35, DUB_39: volumes removed and kept, and the images, shown to the user
  before the other logs run.
- Result of the final rule (2026-10-13): on the 31 logs 1,390 cm³ of band and ring rim go (5.1 % of all
  knot), almost all on DUB_2 (23 % of its knot), DUB_29 (26 %), DUB_39 (21 %) and DUB_35 (15 %); 17 logs
  lose under 0.1 %. Stubs kept in the bark: 30 cm³ in all, at most 6 cm³ per log.
- On DUB_2/29/35/39 the band is a continuous bright stripe 3–4 mm thick directly under the bark layer,
  about 200 HU above the wood. Rings cannot be resolved in it even in 31-slice averages. The user's
  answer (2026-10-13): it is wood (a growth ring), which is what the step makes it.
- Final rule on the 21 parts (2026-10-13): mean knot Dice 0.7605 → 0.7598. The only drop is dub_37_part3
  (0.754 → 0.737), where CVAT draws as knot two pieces running along the log on both sides of a radial
  crack directly under the bark (likely frost-crack callus, not branch knots); the rule removes them.

### 7. Testing
Synthetic volumes: a tilted knot crossing the boundary (kept), a radial one (stub), a band under the
bark (removed), the whole 7 mm ring (removed), a band touching a knot (removed beyond 10 mm of it), a
shallow knot touching no band (kept), bright bark beside a stub (not a stub beyond 2 mm), a small
compact knot under the bark (kept), knot only inside the bark (not a stub), a human keep (protected), no bark (nothing
removed), untouched slices (unchanged), a crack inside the wood (depth unchanged), the keep mask in
`apply_layer`, the review gate in `apply`, and CVAT stubs in gold v2.

## Out of scope
Knot outlines away from the bark, a sound/dead split, CVAT's trace convention, and the core-only
voxels that `apply.build` writes for kept low-agreement components.
