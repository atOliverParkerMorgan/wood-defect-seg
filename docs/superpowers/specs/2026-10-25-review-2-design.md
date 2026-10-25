# Second review of the final labels: design (2026-10-25)

The user reviewed the 2026-10-19 release on the review page and left notes on 11 logs (export `kind: final_review`,
2026-10-25 22:01; no verdicts, no reverts). They asked for systematic fixes, a relabel of all logs, and a new page
where they can pin comments to places on frames. Decisions in this document were approved by the user on 2026-10-25.

## Root causes (spot dumps of every intermediate layer at the frames the user named)

| Note | Cause | Extent on the 31 logs |
|---|---|---|
| DUB_15 f21-23: a decayed knot cavity labelled Crack | `rot.choose.object_choices` carries an old choice to the new object that holds most of the old object's sample voxels. Stage 2 merged a 0.2 cm3 fragment the user called "not rot" into the 27 cm3 cavity, which inherited "not rot"; the crack redraw then labels its air | 7 objects carry a choice from an object under half their size; 1 of them "not rot" |
| DUB_10 f20-28, DUB_13 f16: crack inside a knot labelled Rot | The stage-2 teacher calls the part of a crack inside a knot "rot"; step 1b (Q3 convention) grows rot over Crack | 283 cm3 of redrawn crack gap is Rot (16 % of all rot); part of it is air enclosed in rot, which is right |
| DUB_9: a decayed pocket labelled Crack | The void step's sheet rule ("a flat air component deeper than 8 mm is Crack, whatever it touches") fires on a flattened pocket inside a decayed knot | |
| DUB_8 f1-4: crack on the edge of rot, rot incomplete | The redraw draws a crack along the dark sliver's edge; the chosen rot level covers part of the sliver | |
| DUB_13 f36: a wide crack unlabelled | The bark layer took the split-off upper half of the section as a loose bark plate, so the redraw's under-bark rule coded the split as the gap under lifting bark (Background). The background step restores the half's labels, not the crack | 79 cm3 of crack coded Background deeper than 15 mm (DUB_18 44, DUB_13 12, DUB_36 10) |
| DUB_2 f21/22/35/36: knots too wide under the bark | The knot step keeps a band voxel within 6 mm of sideways travel of a knot that reaches 10 mm deep; knots every few cm along DUB_2 keep long stretches of the stripe and make knots flare along it | |
| DUB_14: insect damage touching crack | 804 of 3,697 insect components touch a crack (108 of 343 cm3); 215 of them (68 cm3) the user kept as insect on 7 Oct. Many are gallery networks whose tips the redraw called crack; others are ring shakes split into crack and insect pieces | |
| DUB_14: light bark taken as knot | DUB_14 is one of the five knot "leave" logs (DUB_14/17/18/22/40) | |
| DUB_4/6/10/12/16: bark reaching into darker wood | The bark/wood line sits on the edge of a darker sapwood band below thin bark (DUB_4: bark 2-5 mm, line 8-12 mm) or dips locally (DUB_6, DUB_12) | |

## Decisions (user, 2026-10-25)

- Insect touching crack: the touching pair is one object; it is Crack if it runs at least ~15 mm along the log (a check or
  shake), else Insect (a gallery). Never both.
- Knot step "apply" on all five leave logs (rulings in `configs/rulings/knot.json`); the page lists them for veto.
- Bark trim on all logs and gold parts.
- Go straight from this spec to plan, build, rebuild; the user reviews at the end with pins.

## Design

The order of `_apply_case` stays; changes are inside steps, plus one new step after the void step.

1. **Rot choice carry-over** (`rot/choose.py`). An old choice carries over to a new object only when the old objects with
   that choice cover at least half of the new object's wide volume. Otherwise the new object gets the log level, as a new
   object does.
2. **Rot over crack** (`rot/apply_levels.py` + the new step). Step 1b no longer decides crack against rot on its own; the
   new reconcile step decides it from the CT (5).
3. **Split sections in the crack redraw** (`crack/rules.under_bark_gap`). Bark-layer pieces that are split-off sections
   (pieces of at least `SPLIT_MM2` near the log, the background step's test) are wood for the under-bark rule. Logs whose
   codes change are redrawn (`annotate crack` for those logs).
4. **Knot flares** (`knot.py`). In the band zone (4 mm under the bark) a knot voxel survives only when reached with at
   most `ZONE_COST_MM` (2.5 mm) of sideways travel inside the zone, counted from where the path enters it; the 6 mm budget
   stays for the way up to the zone. Rulings switch the step on for DUB_14/17/18/22/40.
5. **Defect reconcile** (new `annotation/reconcile.py`, last step of `background.apply`, after the void step, so in both
   `_apply_case` and `final-gold`). On the final labels and the CT:
   - **decay index** of a defect piece: the share of the piece's surroundings (a 2 mm shell outside the air) that is
     partial-density tissue (between the air level and the local sound tissue), and the share of the piece's own volume
     that is tissue rather than air. A crack has sound walls; a decayed pocket has porous, mottled walls;
   - Crack -> Rot: a crack piece whose shell is mostly rot or knot and that does not run on into sound wood
     (`CONTINUE_MM`), or whose decay index is high (porous pocket);
   - Rot -> Crack: a rot piece that is a thin air sheet (redrawn crack gap, thickness at most ~3 mm), with sound walls
     (low decay index), connected to Crack that runs on into sound wood (Q3);
   - insect/crack pairs: unified by along-log extent (decision above);
   - wide crack mouths: air deeper than `MOUTH_MM` inside the log's outline that the redraw coded Crack in the seeds stays
     Crack (3 covers the rest);
   - thresholds are set on the user's flagged spots and checked on crops of the gold parts and logs before any rebuild.
6. **Rot extent** (in the reconcile step). Rot grows into connected tissue at most `GROW_MM` away whose smoothed CT is
   within the rot's own range and darker than the local sound wood by a margin; never into air, knot cores brighter than
   wood, or the bark layer. Accepted only if rot Dice on the gold parts does not drop.
7. **Bark trim by rays** (new `bark/rays.py`, applied to `bark/layer.nii.gz` as `bark/layer_trim.nii.gz`, which
   `_apply_case` and `final-gold` read when present). Oak's broad rays run through the wood up to the cambium, not through
   bark. In the polar frame (outline smoothed), averaged over a few slices along the log, the ray coherence (correlation
   of the angular high-pass profile with the one 2 mm deeper) is high in wood and low in bark. Where wood-level coherence
   continues above the approved line, the line moves up to its onset: only shallower, smoothed along angle and the log,
   a minimum bark thickness kept. The approved line choices are untouched. Checked on dub_11 (two-layer bark, the line
   must stay) and the bright-bark logs before the rebuild.

## Rebuild and QA

- Branch `review-2` off `review-fixes`; cluster worktree `~/wood-defect-seg-review2`, scripts and backups in `~/rv2/`.
- One job on the single amd node (cpu is drained): crack redraw for affected logs, bark trim, 31 logs, 21 gold parts
  (labels_final_v3), scores, renders, QA, human-decision diff, release `final_labels_2026-10-2x`.
- Report per log what each step changed (cm3 per class), Dice vs gold before/after, and the human decisions that hold.

## Review page with pins

New page (`scripts/review2/`), published as a new artifact: per case the 36 cross-sections and two planes along the log,
overlay, before/after against 2026-10-19 (B), outline, class toggles; a click drops a numbered pin with a comment (case,
frame, slice, voxel x/y, label under the pin), stored in the artifact's shared db collection `pins` and exportable as
JSON; a tab "Your notes" shows the 11 notes of 2026-10-25 with before/after crops at the frames named.
