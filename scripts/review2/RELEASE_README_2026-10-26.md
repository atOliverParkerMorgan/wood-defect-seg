# Oak-log CT defect labels: release 2026-10-26

Voxel labels for CT scans of oak logs: 31 whole logs labelled without painting (`logs/`) and 21 annotated parts of
5 logs (`gold/`). Built from `wood-defect-seg` branch `review-2` at commit `{SHA}` (the 2026-10-19 release plus the fixes
for the author's review notes of 2026-10-25 below; master is unchanged until the author merges).

## Labels

| id | class | notes |
|---:|---|---|
| 0 | Background | air, the scanner support, air in voids that are not a defect |
| 1 | Healthy wood | log material that is none of the classes below |
| 2 | Knot | embedded branch bases; one class (sound and dead knots are not told apart) |
| 3 | Rot | decayed tissue only |
| 4 | Bark | the layer from the outer surface to the bark/wood boundary (the cambium) |
| 5 | Crack | open gaps: radial checks, heart and ring shakes, surface checks |
| 6 | Insect damage | galleries and holes |
| 7 | Ignore (partial scan) | only in `logs/`: slices at the scan ends where the log enters or leaves the field of view. Do not score them |

Where classes compete, the priority is insect > crack > rot > bark > knot > background > healthy wood.

## Conventions (decided by the author, 2026-10-11 to 2026-10-25)

- **Bark** is a layer. Its inner edge is the first clear grey step under the bark, smooth and parallel to the growth
  rings, and below the furrows. Air under lifting bark is background. Insect damage, cracks and rot inside the
  layer keep their label. Knots inside the layer are Bark, except real branch stubs that continue below the boundary.
  A thin bright stripe directly under the bark (DUB_2/29/35/39) is wood. The wood starts right under a sheet of air
  where the bark lifts off, and a single slice's line that lies 3 mm or more below its neighbours' follows them
  (2026-10-25). On DUB_4 the bark is at most 3.5 mm thick except under lifted plates (the author's note).
- **Rot** only where the CT shows decay: density loss with the rings broken, mottling, or cavities. Stained wood
  with intact rings, including the dark dried-sapwood band of stored logs, is wood. Dark seams along a knot are rot
  where they are tissue; open air in them is crack. Air enclosed in rot is rot, and only a crack that continues into
  sound wood is crack. A dark or hollow knot centre is rot when it is at least 3 mm across or mottled; otherwise it
  is knot. Rot is the decayed tissue only, and the rest of the knot stays knot. A crack along the edge of rot, or the
  air of a cavity in a decayed knot, is rot; a crack through a sound knot is crack along its whole length (2026-10-25).
- **Knots** end where their bright core ends. A dead knot's bark rim, where visible, is Knot. Bright bands that
  the models called knot directly under the bark are wood, also beside a knot that crosses them: the knot crosses
  the band at its own width (2026-10-25).
- **Cracks** are the air gap plus about one voxel of margin, redrawn from the CT. The pith is not a crack. A thin
  branched network confined to one cross-section is an insect gallery. Furrows in the bark are not cracks.
  Insect damage and crack never touch: a touching pair is one object, Crack when it runs at least 15 mm along the
  log, otherwise Insect (2026-10-25). A section split by a wide crack is one log, and the split is Crack.
- **Air inside the log** belongs to the defect it lies in (2026-10-19): the open middle of an insect gallery is Insect,
  the open air of a crack is Crack (except a sheet along the surface within 8 mm of it: the gap under lifting bark,
  background), air inside a rotten or hollow knot centre of 3 mm or more is Rot. Air with sound walls stays Background
  (the open question). Voxels just below the air threshold surrounded by tissue (speckle, mostly in the dried band
  under the bark of stored logs) are tissue: Healthy wood, or Bark inside the bark layer.
- **Background and healthy wood** come from the CT's log geometry. Off the log (air, image corners, the scanner
  support) is background. Log material is never background. A closed air pocket thicker than 6 mm with sound walls
  is background (an open question). Background specks smaller than 1 mm³ inside wood are wood.

## Changes since the release of 2026-10-19

Fixes for the author's review notes of 2026-10-25 on 11 logs (`docs/superpowers/specs/2026-10-25-review-2-design.md`):

- **Bark** (`bark/rays.py`, `bark-trim`; the approved layer is kept, `bark/layer_trim.nii.gz` is used): the wood starts
  right under a sheet of air where the bark lifts off; a single slice's line 3 mm or more below its neighbours follows
  them (DUB_6's bulge); local dips of the line into wood with visible rays move up. DUB_4: bark at most 3.5 mm thick
  except under lifted plates (ruling from the author's note, `configs/rulings/bark.json`). Bark to wood
  2926 cm³ in all, of which 2155 cm³ on DUB_4.
- **Rot and crack** (`annotation/reconcile.py`, a new last step): a crack along the edge of rot and the air of a cavity in
  a decayed knot are Rot (132.6 cm³; DUB_23 58.3, DUB_15 23.0, DUB_28
  21.5); rot drawn on a crack through a sound knot is Crack and the knot around it Knot (6.3 cm³
  to crack; DUB_10, DUB_13). A rot choice of the author's review now carries over only to an object it covers half of
  (DUB_15: a 27 cm³ cavity had inherited "not rot" from a 0.2 cm³ fragment).
- **Insect and crack** never touch: a touching pair is one object, Crack when it runs at least 15 mm along the log,
  else Insect (the author's choice). Insect to crack 104.5 cm³ (DUB_14 36.1, DUB_17
  21.2), crack to insect 8.8 cm³.
- **Cracks in split sections**: a section split by a wide crack stays one log in the crack redraw, so the split is Crack,
  not the gap under lifting bark (DUB_13 frame 36, DUB_18; reruns on DUB_13/16/18/27/36).
- **Knots under the bark** cross the bright band at their own width (at most about 3 mm sideways in the 4 mm under the
  bark, DUB_2); the knot step now runs on DUB_14/17/18/22/40 (the author's choice; bright bark taken as knot), knot to
  wood 35.4 cm³.
- **DUB_9**: the decayed pocket at the scan end is Rot (ruling, `configs/rulings/voids.json`).
- The 2026-10-19 release, `data/raw/labels_final_v2` and master are unchanged; this release's gold is
  `data/raw/labels_final_v3` (crack codes `data/annotation/gold_crack_v3`).

## How the labels were made

- `logs/`: majority vote of two nnU-Net models (Dataset002 and Dataset011, e02_baseline) → per-component decisions
  (1,004 by the author, the rest by a real-vs-spurious filter or the vote) → rot outline level per object (the
  author's choices on all 31 logs, re-predicted without the old rot→crack rule) → crack redraw from the CT → knot
  bands under the bark removed → bark layer (the author approved the line on every log; corrected under lifted bark,
  on single-slice spikes and on local dips where the rays show wood) → background and healthy wood → air to its
  defect → touching defects decided as one object → label 7. The provenance of each log is in `provenance/<log>/`.
- `gold/`: CVAT annotation → bark layer → rot fix on dub_37 → knot stubs through the bark → crack redraw →
  background and healthy wood → air to its defect → touching defects decided as one object. The original CVAT labels
  are not changed.
- `qa.json`: per file, the checks on values, shapes, affines, the seg.nrrd copy and the human decisions.
  `volumes.csv`: class volumes in cm³.

## How good the procedure is

Every step that built `logs/` was also run, without any human decision, on held-out model predictions of the 21
annotated parts and scored against `gold/` (Dice, mean over the 5 logs):

| | wood | knot | rot | bark | crack | insect | mean |
|---|---|---|---|---|---|---|---|
| 2026-10-19 procedure vs 2026-10-19 gold | 0.992 | 0.803 | 0.763 | 0.996 | 0.868 | 0.282 | 0.784 |
| this procedure vs this gold | 0.992 | 0.803 | 0.763 | 0.996 | 0.870 | 0.353 | 0.796 |
| same, insect over the 3 logs whose gold has insect | 0.992 | 0.803 | 0.763 | 0.996 | 0.870 | 0.471 | 0.816 |

Bark, crack, void and reconcile labels in `gold/` come from the same procedures as the prediction, so for those the
score partly measures consistency; the author's review on the page is the check of correctness.

## Known points

- Insect galleries: a thin branched network confined to one cross-section is Insect. 16 of the author's insect→crack relabels (DUB_16/17/18/20/36/40) are such
  networks and are Insect (the author's answer to crack question 4). The crack review page lists them; rejecting
  there makes them Crack again on the next rebuild.
- Air pockets inside the wood that are not a crack, cavity or gallery are Background (most come from the models;
  short model cracks the redraw drops leave their air as Background too).
- Human component decisions: 1,004; 779 hold in the final labels. 189 of the others are insect decisions (167
  keeps, 22 relabels to insect) on galleries that touch a crack network running along the log, which the insect/crack
  rule of 2026-10-25 makes Crack; the rest lie in the ignored scan ends, under thinner bark or in redrawn crack
  outlines.

Voxels are about 0.8 × 0.8 mm in-plane and 0.4 mm along the log (0.77 mm on the annotated parts). The
`.seg.nrrd` files open in 3D Slicer with named, coloured segments, and they equal the NIfTI files.
