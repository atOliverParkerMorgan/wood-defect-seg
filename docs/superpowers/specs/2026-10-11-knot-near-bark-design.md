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
- Approach: a radial-run rule in the bark frame (below). No outline solver, no retraining.

## Definitions (go into docs/ANNOTATION_GUIDELINE.md and DEFECT_ANNOTATION_GUIDE.md)
- Knot: the dense branch wood, from the pith to the end of its bright core, including a dead knot's
  bark rim and a stub that sticks out through the bark.
- A thin bright band parallel to the bark, directly below it, is wood, not knot.

## Design
CPU only, one log (or annotated part) per Slurm array task. Slices without a bark boundary
(layer code UNTOUCHED, outside the valid scan range) are left alone.

### 1. Bark frame per slice (`annotation/knot.py`)
- From the bark layer of the slice: signed depth `s` in mm, `s = EDT(WOOD)` on wood and
  `s = -EDT(not WOOD)` elsewhere (in-plane spacing). The bark/wood boundary is `s = 0`; bark and air
  have `s < 0`.
- Inward direction: the normalised gradient of `s` smoothed with a Gaussian of 1 mm.

### 2. Radial run
For a Knot pixel, step inward along the direction field in 0.25 mm steps (bilinear direction,
nearest-neighbour knot mask). The run ends when the knot mask has been off for more than `GAP_MM` =
1 mm. `run_depth` is the largest `s` reached on a knot sample. Knots are radial, so an axial slice
cuts them as radially elongated shapes and their run reaches deep; a band is tangential and its run
ends after a few millimetres.

### 3. Rules
- **Band**: a Knot pixel with `0 < s <= Z_BAND_MM` (4 mm) whose `run_depth < D_KEEP_MM` (10 mm)
  becomes Healthy wood.
- **Stub**: a Knot pixel in the bark layer whose `run_depth >= D_STUB_MM` (6 mm) is in the stub mask
  and keeps Knot inside the layer.
- **Human keeps win**: voxels of components the user kept as Knot (the same voxels `apply.build`
  writes for a keep) are exempt from the band rule and are in the stub mask, continuous or not.
  Consensus and component ids do not change, so all 1,004 human decisions stay keyed as they are.
- The three thresholds are tuned once on the annotated parts (section 6) and recorded in
  `knot/report.json`.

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
- Decisions are bound to a revision: sha1 of the thresholds and the log's `bark/layer.nii.gz`. A new
  bark layer or new thresholds void earlier approvals.
- Gold v2 (the annotated parts): the stub rule only, applied to the CVAT knot (CVAT has no bands),
  when gold v2 is rewritten. About 0.13 % of the gold knot volume changes back to Knot.

### 6. Validation before the 31 logs
- Annotated parts, held-out predictions: knot Dice against gold v2 (with stubs) with and without the
  rules; the share of CVAT knot volume 0–4 mm under the bark that the band rule would remove (target
  at most 5 %). This sets the thresholds.
- DUB_2, DUB_13, DUB_22, DUB_35, DUB_39: volumes removed and kept, and the images, shown to the user
  before the other logs run.

### 7. Testing
Synthetic slices, written only after the rule works on real slices: a radial cone crossing the
boundary into the layer (kept, stub), a tangential band under the bark (removed), bright bark called
knot with no continuation (not a stub), a human keep (protected), untouched slices (unchanged),
and the keep mask in `apply_layer`.

## Out of scope
Knot outlines away from the bark, a sound/dead split, CVAT's trace convention, and the core-only
voxels that `apply.build` writes for kept low-agreement components.
