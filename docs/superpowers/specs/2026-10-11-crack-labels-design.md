# Crack labels from the CT (design)

## Problem
The diagnosis (`data/annotation/crack_study/index.html`, 2026-10-11; held-out folds against the old CVAT labels of the 21
annotated parts, crops from 19 unannotated logs, an air audit of all 31) found:

- **Width is most of the crack error, and it is a drawing habit.** CVAT and the models draw the gap plus a margin of about
  one voxel on each side, so the edge sits 1–1.5 mm outside the half-dark point. Fixing width alone would raise Dice to
  0.99 / 0.94 / 0.89 / 0.91 on dub_1 / dub_3 / dub_11 / dub_37.
- **dub_5 (Dice 0.27) is a convention conflict.** CVAT labels the gap under lifting bark as Crack there and as Bark on dub_11
  and dub_37.
- **Misses of dark cracks are rare** (under 2 % of crack volume). dub_37 has 437 CVAT crack polygons on only 1–2 slices,
  mostly over wood that is not dark.
- **The user's crack deletes** (pith, outside the log, specks) follow simple rules. 33 of the 37 insect→crack relabels are
  transverse networks with the same shape as 362 components kept as insect.

## Definitions (agreed with the user, 2026-10-11)
1. **A crack is labelled as its gap plus a fixed one-voxel margin, computed from the CT the same way on all 52 volumes.** The gap is
   the voxels at least half air-dark against the local wood (the 50 % partial-volume level). A crack thinner than a voxel,
   whose centre never reaches half air, contributes its darkest line, one voxel wide. The margin is one voxel in-plane on each
   side, so a thin crack is three voxels wide, close to CVAT's habit (median 2.5 mm). Where CVAT's margin varies, it is
   replaced by the computed one, in the gold too. (The user first chose the gap alone, then the margin, for consistency
   with the existing style.)
2. **The gap under lifting bark is Background.**
3. **A check open at the surface is Crack up to the log's smoothed outline**, through the bark. The outline is the
   5 mm-closed envelope of `bark/surface.py`. Crack already wins inside the bark layer (a36f09e).
4. **A thin branched network confined to one cross-section is an insect gallery: Insect.** A piece of a longitudinal crack
   that the models labelled Insect is Crack.
5. **Minimum crack:** it continues at least 10 mm along the log and is visibly darker than the local wood in a 2 mm (5-slice)
   average. Isolated specks under 25 mm³ are not labelled.
6. **The pith is not a crack.** A heart check that opens from it is.
7. **Cavities and decay pockets are not Crack.** Whether they are Rot or Background is decided in the rot work. The rule
   "rot touching a crack becomes crack" is not used for the labels. Air sheets inside knots are Crack.
8. **One Crack class.** The type (radial, ring, surface, end) may be computed later as a component attribute.
9. **Gold:** the crack labels of the 21 annotated parts are redrawn with the same rules (see "Gold v2" below).

These go into `docs/ANNOTATION_GUIDELINE.md`.

## Physics used
- Under a linear partial-volume model, CT ≈ f·air + (1 − f)·wood, so the darkness
  d = (w_local − CT) / (w_local − air) is the voxel's air fraction. d ≥ 0.5 means mostly air, and the label volume of a wide
  crack then approximates its true air volume.
- The local wood level w_local is the mean of non-dark material in a window of about 10 mm in-plane × 4 mm along the log. This
  handles the dried sapwood band (−450 against −220) and the different scan settings of the 31 logs. Do not use the per-log
  `meta.json` wood value: it is broken on DUB_24 and DUB_28.
- A sub-voxel crack is blurred over 2–3 voxels and its peak d stays under 0.5. It is a dark line in the cross-section that
  continues along the log. In a 5-slice average its contrast rises against noise, and the line's centre is the local maximum of
  d across it. The threshold for "visibly darker" is set on the 21 parts from CVAT's thin cracks.
- Orientation: real cracks run along the grain, as long lines in unrolled cylinders. A transverse network's sheet normal is
  parallel to the log axis and it extends 1–5 mm along the log.

## Design
New module `annotation/crack/`, CLI commands `annotate crack` (candidates, redraw, QA images), `crack-report` (review page) and
`crack-apply`. Everything runs on CPU, one log or annotated part per Slurm array task, on `cpu` with ≤ 16 GB.

### 1. Seeds
- Crack voxels of the components whose decision is keep, or relabel to crack.
- Insect components that continue a longitudinal crack: at least 15 mm along the log, or touching a crack component with the
  same orientation.
- Detector candidates: centre-line voxels (above) with no model label within 3 mm, hysteresis-connected over ≥ 10 mm along
  the log. These are queued for review, not applied by default.

### 2. Redraw
The gap (d ≥ 0.5) may grow within a corridor of the seeds dilated by 1.5 mm in-plane and 10 mm along the log. The centre line
of a thin crack stays in the seed band (one voxel of slack) and is, per step along the band, the darkest voxel within ±4
voxels along the band's normal (structure tensor of the seeds). Oak's dark earlywood rings are lines as dark as a thin
crack (≈ 0.25) and cross cracks at every angle: a corridor or a non-directional line test added a ladder of ring spurs
on dub_3 (2026-10-12: crack 15 → 41 cm³). crack = gap ∪ centre line, keeping the parts 26-connected to a seed. The minimum-crack rule (definition 5) and the envelope clip (definition 3) follow.

### 3. Rules
- Drop: components outside the log envelope; isolated specks; the pith core (a dark tube ≤ 6 mm across running along the log
  in the inner 15 % of the radius; radial checks attached to it stay).
- To Insect: components ≤ 5 mm along the log, ≥ 15 mm across, with the sheet normal within 20° of the log axis, not connected
  to a longitudinal crack.
- To Background: the air sheet under lifting bark — redrawn crack voxels within 4 mm of the bark layer and 25 mm of the outline
  where the dark structure runs along the surface (its normal within 30° of the radius), rims included. Radial check mouths run
  across the surface and stay Crack. (A first version judged whole 2-D pieces of air only; on dub_5 it left the gap's
  partial-volume rims and the pieces joined to radial cracks as crack.) What is then left of a crack inside that bark zone without
  reaching deeper into the wood (the gap's own mouth through the bark, air in a rind fissure) is Background too.

### 4. Writing the labels
In `_apply_case`, the crack step runs after the component decisions (`apply.build`) and before the bark layer and label 7.
- Old crack voxels that are not in the new crack become Healthy wood on material inside the envelope, and Background otherwise.
- New crack voxels overwrite Healthy wood, Background inside the envelope, Bark and Knot. They do not overwrite Rot or Insect.
- `final/provenance.json` records the crack volume before and after, and the voxels changed by each rule.

### 5. Human decisions
- Component ids do not change (consensus and components are untouched), so the 1,004 decisions stay valid.
- A deleted component never seeds.
- The 33 transverse insect→crack relabels go back to Insect by rule. The review page lists them for one bulk confirmation per log.
- Review decisions are keyed to a hash of `crack/candidates.npz`, as `rev_of` does for bark.

### 6. Review page (31 logs, about 150–200 clicks)
- **Per log, one view:** unrolled cylinders at 0.3 / 0.55 / 0.8 / 0.95 R and three polar strips, old outline vs new.
  Approve or flag: 31 clicks.
- **Detector-only candidates:** at most 3 per log, ranked by length × contrast. Each shows a 2 mm-average cross-section, a local
  polar patch and radial and tangential planes. Keep or delete: ≤ 93 clicks.
- **Insect/crack pieces between the two shape rules:** at most 2 per log, ≤ 62 clicks.
- **Spot checks:** 6 crops per log where the redraw changed most, clicked only to flag.

### 7. Gold v2 (crack)
The same redraw and rules are applied to CVAT's crack labels of the 21 parts, with CVAT's crack voxels as the seeds. Polygons
spanning ≤ 2 slices that are not dark are dropped. Input is `data/raw/labels_bark_v2/`; output is
`data/raw/labels_crack_v2/`. `data/raw/labels/` is never written.

## Measure before the 31 logs change
On the 21 parts, apply the redraw to CVAT (gold v2) and to the held-out consensus. Report per log:
- Dice, surface Dice at 1 mm, clDice, and crack volume before and after;
- the detector's recall of gold-v2 centre lines that the models missed, and the precision of detector-only candidates;
- 20 random redraw crops for the user to check.

The user decides go or no-go. My bar: the redraw follows the gap on at least 18 of the 20 crops, and no log's clDice (model vs
gold, both redrawn) is worse than today's, except dub_5.

## Consequences (accepted)
- Crack volume changes little on thin cracks (gap line + margin ≈ CVAT band) and becomes exact on wide ones (the margin no longer varies).
- Thin cracks are three voxels wide, so Dice stays sensitive to a one-voxel shift. Report clDice and surface Dice at 1 mm with
  Dice.
- The models already draw a band of about this width, so their Dice against the new gold should change less than with the gap alone.

## Not in scope
Rot and knot labels; the air-labelled-as-wood fix (asked separately); retraining; agent review (none planned, see below).

## Agents
None are planned. The remaining human decisions are about 150–200 clicks, and the agents' measured accuracy on cracks was
worse than the filter. Option: if the review queue grows past about 300 items, run a 40-item calibration on the 21 parts
(gold-v2 answers, no risk to labels) first. Use the agent only to pre-fill defaults, and only if it commits on most items with
high agreement.
