# Bark as a geometric layer (design)

## Problem
Bark labels are unreliable in two ways, and fixing one without the other does not help.

- **The old CVAT bark is wrong** (user's judgement, 2026-10-08): the outer edge is sloppy, the
  inner edge is placed too shallow in some places and too deep in others, and there are gaps
  where bark is visible. Everything trained on it inherits this, so bark Dice against CVAT is no
  measure of quality.
- **The models fail on logs unlike the annotated ones.** A probe (5 annotated parts, 3
  unannotated logs, 12 slices each) found the held-out student matching CVAT closely on the
  annotated parts (bark Dice 0.76–0.93, same depth profile: median 0–3.4 mm below the surface).
  On DUB_36, which has a grey sapwood band between bark and heartwood that none of the
  annotated logs show, the final labels put 17 % of the bark deeper than 15 mm (in the sapwood
  band) and miss most of the rind, which is visible all round the log. Outputs are also patchy
  fragments instead of a layer.

## Decision (agreed)
Approach A: find the bark/wood boundary as a smooth surface per log with classical image
analysis, using the models only as a source of training examples and a weak cue. Where cost
variants disagree, an agent picks between candidate boundaries per sector; the user approves
each log. Bark is relabelled on all 36 logs, the 5 annotated ones included ("gold v2").

## Definition (goes into docs/ANNOTATION_GUIDELINE.md)
- Bark is the layer between the log's outer surface (air to material) and the bark/wood
  boundary: where rough, ringless rind meets wood with growth rings.
- A sapwood band has rings: it is wood.
- Where the bark has fallen off, the layer has zero thickness: no bark there.
- A loose bark fragment separated from the log by a small air gap (≤ 10 mm) is bark.
- Ingrown bark (inside the wood) is out of scope: the old annotation has none, and a single
  layer cannot represent it.

## Design
All of it runs on CPU, one log (or annotated part) per Slurm array task, `cpu` partition. Only
slices inside the valid scan range (`valid_range.json`) are processed; the annotated parts are
full cross-sections throughout.

### 1. Outer surface and unwrapping (`bark/surface.py`)
- Material mask per slice: CT above the air threshold (Otsu over a strided sample, as in
  `scan_range.cross_section_areas`). The main log is the largest component, holes filled. Other
  material components within 10 mm of it are loose fragments (bark, see §5).
- Outline: the longest contour of the main log mask, resampled every 0.5 mm of arc length.
  Inward normals are smoothed over ±2 mm of arc.
- Profiles: for each outline point *s*, the CT is sampled along the inward normal at depths
  *t* = 0 … 30 mm in 0.25 mm steps (linear interpolation), giving `P[s, t]` per slice. A sample
  whose distance to the outline (EDT of the mask) differs from *t* by more than 1 mm lies past a
  concavity's medial axis and is marked invalid (neutral cost).
- Back-projection from boundary depths to voxels: a material voxel is in the bark layer when
  its EDT depth ≤ *d*(nearest outline point), nearest via the EDT indices.

### 2. Per-log bark-vs-wood probability (`bark/score.py`)
Trained separately for each log on that log's own examples, so a log's own appearance (e.g.
DUB_36's sapwood band) defines "wood" for it.
- Wood examples: profile samples at depth 20–30 mm (deeper than any bark in the probe).
- Bark examples: samples at depth ≤ 1.5 mm at outline points where both voters (teacher and
  student; for the annotated parts, their held-out predictions) label Bark over the first 2 mm.
- Features (per profile sample): grey level normalised by the log's wood median and IQR; local
  standard deviation (1.5 mm window); ring coherence (energy of ∂P/∂t over energy of ∂P/∂s,
  smoothed over 2 mm: rings run along the outline in wood, not in bark). **Depth is not a
  feature**: the examples are chosen by depth, so it would be learned trivially.
- Classifier: logistic regression (scikit-learn), balanced classes, ≤ 200 000 examples per
  class. Output `p_bark[s, t]`.
- Fallback when a log has fewer than 5 000 bark examples: a classifier pooled over all logs
  that have enough, applied to the normalised features.

### 3. Boundary solver (`bark/solve.py`)
Per slice, find depths *d*(*s*) ∈ {0, 0.25, …, 20} mm minimising
`Σ_s [ Σ_{t<d(s)} (1 − p_bark[s,t]) + Σ_{d(s)≤t<30} p_bark[s,t] ] + λ_m·M(s,d) + μ·|d(s) − d̃(s)|`
- Hard smoothness: |d(s+1) − d(s)| ≤ 0.5 mm per 0.5 mm outline step; dynamic programming over
  the closed outline (solved on the doubled sequence, middle taken).
- `M(s, d)` is the weak model term: the share of the first *d* mm that the voters do *not*
  label Bark (λ_m small, default 0.2).
- Two passes. Pass 1 has μ = 0. Pass 2 pulls each slice towards *d̃*, the median of pass-1
  depths over ±2 mm of the log axis, matched by polar angle around the slice's centroid.
- A depth below 0.75 mm is set to 0 (no bark).

### 4. Candidates and sectors
- Three candidates: **A** full cost; **B** without the model term (λ_m = 0); **C** grey level
  only (classifier on the intensity feature alone). Identical candidates are merged.
- Sector: 45° of polar angle × 100 mm along the log. A sector is **disputed** when, on more than
  20 % of its outline points, two candidates differ by more than 2 mm.
- Default without review: candidate A.

### 5. Writing bark into labels (`bark/layer.py`)
- The chosen boundary per sector (A unless decided otherwise; "no bark" = depth 0) gives a
  bark mask `cases/<log>/bark/layer.nii.gz`. Loose fragments within 10 mm are added whole.
- Rule, applied in `_apply_case` after the component decisions and before the ignore mask:
  inside the layer, material → Bark and air → Background; outside it, old Bark → Healthy wood if
  material, Background if air. Bark wins over every other class inside the layer.
- Gold v2: for each annotated part, the CVAT labels with bark replaced by the same rule, written
  to `data/raw/labels_bark_v2/<part>.nii.gz`. `data/raw/labels/` is not touched.

### 6. Review
- **Agent**: one task per disputed sector. The image shows the unwrapped ribbon (depth 0–30 mm
  × the sector's outline) at 3 slices and one cross-section crop, candidates drawn as numbered
  lines. Answer: `1`/`2`/`3`, `no bark`, or `none correct`. The prompt carries the definition
  above. Run via the cloud route (`scripts/cloud_annotation.py`, new task kind `bark`), not the
  user's subscription, with a token estimate before starting. Estimate: ~50 sectors per log,
  10–30 % disputed, ~200–500 tasks in total.
- **User**: an HTML page, one card per log: bark-thickness map (polar angle × position along the
  log, 0 = no bark), 6 cross-sections with the chosen boundary, and every sector the agent
  answered `none correct`. Actions: approve the log, or pick a candidate / `no bark` for a
  sector. Exported JSON goes to `data/annotation/human_bark/` via a new
  `scripts/annotation_sync.sh push-bark <file>` (kept apart from component decisions).
- Precedence per sector: user > agent > default A.

### 7. CLI (`wood-seg annotate …`)
- `bark --index N | --only LOG` (also `--gold` for the annotated parts): surface, scores,
  candidates, sectors, task images. Output `cases/<log>/bark/` (`boundary.npz`, `sectors.json`,
  `crops/`).
- `bark-tasks`: collect disputed sectors into one queue for the agent route.
- `bark-apply`: merge decisions, write `layer.nii.gz`, rebuild `final/` (and gold v2).
- `bark-report`: the user's review page.
- `scripts/submit_bark.sh`: cpu array, one log per task.

## Go / no-go before building §6–7
On dub_3_part0, dub_37_part2, DUB_28 and DUB_36, render candidate A on 6 slices each.
- Go if on DUB_36 the boundary sits at the rind/sapwood edge on at least 5 of the 6 slices (the
  sapwood band is not bark), and on the other three the layer follows the visible rind without
  gaps where rind is visible.
- Sanity check, not a target: on the two annotated parts, bark Dice of A against old CVAT is at
  least 0.7 (the same structure is being labelled).
- No-go: stop and report to the user with the images before writing more code.

## Testing
- Synthetic log: ringed wood cylinder (concentric sinusoidal grey level), a bark layer whose
  thickness varies with angle (2–10 mm), a 60° sector with no bark, a darker ringed sapwood band
  under the bark, a loose fragment 5 mm off the surface, and a concave notch. Candidate A
  recovers the thickness within 1 mm on ≥ 95 % of outline points, puts no sapwood-band voxel in
  the layer, reports depth 0 in the bare sector, and includes the fragment.
- Units: unwrapping a disc gives depth = EDT; profiles past a concavity's medial axis are
  invalid; the solver finds a known step and respects the smoothness limit on a closed outline;
  sector disputes; the label rule (inside/outside, air/material, other classes); precedence of
  decisions; gold v2 leaves non-bark classes unchanged.

## Out of scope
- Ingrown bark.
- Retraining nnU-Net on the new bark (gold v2 + pseudo). A follow-up the user decides on after
  approving the logs; GPU time.
- Rot, knots, cracks: a separate design.

## Amendments made while building it (2026-10-09/10)
Each was forced by real data; the ledger of the plan holds the evidence.
- **Outline:** from the log's *envelope* (mask closed with a 5 mm disc), not the raw material mask:
  real rinds are fissured and drying cracks open to the air, and a raw outline sent the depth
  profiles in every direction. Air inside the envelope is never bark; dark specks smaller than
  4 mm² inside it are (porous bark), larger holes stay air (gaps under bark plates: background,
  as the guideline already says).
- **Features:** ring evidence from the image's structure tensor (gradient energy across vs along
  the outline), not from profile differences; roughness measured along the outline only, so the
  bark/wood step itself does not count as rough; samples within 0.5 mm of the surface and air
  samples carry no evidence.
- **Classifier:** Gaussian naive Bayes, not logistic regression: bark next to heartwood is
  separable by grey level alone, so logistic regression ignored the rings and called dark sapwood
  bark. Three example classes: bark (outer 1.5 mm where both models say bark), heartwood
  (20-30 mm) and **outer wood** (0.5-10 mm deep where no model sees bark: bare stretches). Without
  the third class a darker sapwood band at a bare surface was labelled bark all round (dub_11).
  Variance floor 0.01.
- **Minimum bark thickness 1.5 mm** (spec: 0.75 mm): thinner layers were the partial-volume rim of
  bare wood.
- **Slices without a boundary** (outside the valid range when `bark` ran) leave the labels as they
  are, so widening the valid range later never strips bark.
- **Decisions are tied to the boundary revision** (hash of `boundary.npz`); agent and user
  decisions made on another revision are ignored.

Result on the 21 annotated parts, mean Dice of candidate A against the old CVAT bark (which the
user judges wrong in places): 0.553 as first built -> 0.594 with the amendments (dub_1 0.81,
dub_3 0.78, dub_5 0.78, dub_11 0.46, dub_37 0.30). The low two are logs where the old annotation
labels air gaps under loose bark as bark (dub_37) or where bark plates are partly missed (dub_11).

## Amendment 2 (2026-10-10): the default line is the models' inner bark edge
The user reviewed 264 sectors and reported the classical lines as too shallow: they ran through the
middle of the bark and continued onto bare wood where bark ended. Measured against the old CVAT
inner edge on the annotated parts, candidate A sat 2-6.5 mm too shallow on dub_5 and dub_11. On
real logs grey level rises gradually through the bark and texture features stay flat, so no
grey-based rule (classifier, inner-bark class, "knee" of the grey rise) found the edge. On zoomed
crops of four logs the user confirmed that the nnU-Net models' inner bark edge (where ringed wood
begins) is the boundary.
- **A** is now the mean of the voters' bark depths (bark starting within 2 mm of the surface, gaps
  under 1 mm bridged), smoothed by the same solver with abrupt bark ends allowed (jump cost 2 mm).
- **B, C** remain the classical candidates (all features / grey only).
- **Review** is asked where the models see no bark but both classical candidates do (>20 % of a
  sector's points), or the two models' depths differ by more than 3 mm.
- A user's "no bark" decision carries over to a new revision of the boundaries; line choices do not.
