# Oak-log CT defect labels: release 2026-10-19

Voxel labels for CT scans of oak logs: 31 whole logs labelled without painting (`logs/`) and 21 annotated parts of
5 logs (`gold/`). Built from `wood-defect-seg` branch `review-fixes` at commit `{SHA}` (the 2026-10-13 release plus the
review fixes below; master is unchanged until the author merges).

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

## Conventions (decided by the author, 2026-10-11 to 2026-10-13)

- **Bark** is a layer. Its inner edge is the first clear grey step under the bark, smooth and parallel to the growth
  rings, and below the furrows. Air under lifting bark is background. Insect damage, cracks and rot inside the
  layer keep their label. Knots inside the layer are Bark, except real branch stubs that continue below the boundary.
  A thin bright stripe directly under the bark (DUB_2/29/35/39) is wood.
- **Rot** only where the CT shows decay: density loss with the rings broken, mottling, or cavities. Stained wood
  with intact rings, including the dark dried-sapwood band of stored logs, is wood. Dark seams along a knot are rot
  where they are tissue; open air in them is crack. Air enclosed in rot is rot, and only a crack that continues into
  sound wood is crack. A dark or hollow knot centre is rot when it is at least 3 mm across or mottled; otherwise it
  is knot. Rot is the decayed tissue only, and the rest of the knot stays knot.
- **Knots** end where their bright core ends. A dead knot's bark rim, where visible, is Knot. Bright bands that
  the models called knot directly under the bark are wood.
- **Cracks** are the air gap plus about one voxel of margin, redrawn from the CT. The pith is not a crack. A thin
  branched network confined to one cross-section is an insect gallery. Furrows in the bark are not cracks.
- **Air inside the log** belongs to the defect it lies in (2026-10-19): the open middle of an insect gallery is Insect,
  the open air of a crack is Crack (except a sheet along the surface within 8 mm of it: the gap under lifting bark,
  background), air inside a rotten or hollow knot centre of 3 mm or more is Rot. Air with sound walls stays Background
  (the open question). Voxels just below the air threshold surrounded by tissue (speckle, mostly in the dried band
  under the bark of stored logs) are tissue: Healthy wood, or Bark inside the bark layer.
- **Background and healthy wood** come from the CT's log geometry. Off the log (air, image corners, the scanner
  support) is background. Log material is never background. A closed air pocket thicker than 6 mm with sound walls
  is background (an open question). Background specks smaller than 1 mm³ inside wood are wood.

## Changes since the release of 2026-10-13

- **Air inside the log** goes to the defect it lies in (new last step, `annotation/voids.py`): Insect
  30.3 cm³ (gallery middles), Crack 86.6 cm³ (open air of checks and splits), Rot
  411.9 cm³ (air enclosed in rot or a decayed knot, and the DUB_36 rulings). Partial-volume speckle in sound-walled
  voids and gaps under the bark: Healthy wood 640.8 cm³, Bark 0.0 cm³.
- **DUB_36** (rulings, `configs/rulings/voids.json`): a 300 cm³ hollow knot and a block of cube-shaped voids (cubical rot by
  appearance) are Rot, 425.7 cm³ in all.
- **DUB_39** (ruling, `configs/rulings/knot.json`): the knot step applies, as the author's stripe ruling of 2026-10-13 implies:
  365.6 cm³ of knot band became wood.
- **Insect slabs on radial checks**: the crack step no longer takes a piece of a longer crack for a network confined to one
  cross-section. Insect returned to crack/wood on the logs: DUB_18 21,541 vx, DUB_23 991 vx;
  on the gold, dub_37_part4 lost 28,485 voxels of false insect and dub_37_part1 884.
- **Knot keeps on 'leave' logs**: the author's knot keeps stay Knot inside the bark layer, 4.28 cm³.
- The crack step was rerun on DUB_14/16/17/18/20/22/23/36/40, from their current labels (most had run before the rot rerun
  of 2026-10-13): small redraw differences, the largest on DUB_23 (4.5 cm³ of crack inside knots
  no longer drawn, 2.8 cm³ newly drawn).
- The 2026-10-13 release, `data/raw/labels_final` and master are unchanged; this release's gold is
  `data/raw/labels_final_v2` (crack codes `data/annotation/gold_crack_v2`).

## How the labels were made

- `logs/`: majority vote of two nnU-Net models (Dataset002 and Dataset011, e02_baseline) → per-component decisions
  (1,004 by the author, the rest by a real-vs-spurious filter or the vote) → rot outline level per object (the
  author's choices on all 31 logs, re-predicted without the old rot→crack rule) → crack redraw from the CT → knot
  bands under the bark removed → bark layer (the author approved the line on every log) → background and healthy
  wood → label 7. The provenance of each log is in `provenance/<log>/`.
- `gold/`: CVAT annotation → bark layer → rot fix on dub_37 → knot stubs through the bark → crack redraw →
  background and healthy wood → air to its defect. The original CVAT labels are not changed.
- `qa.json`: per file, the checks on values, shapes, affines, the seg.nrrd copy and the human decisions.
  `volumes.csv`: class volumes in cm³.

## How good the procedure is

Every step that built `logs/` was also run, without any human decision, on held-out model predictions of the 21
annotated parts and scored against `gold/` (Dice, mean over the 5 logs):

| | wood | knot | rot | bark | crack | insect | mean |
|---|---|---|---|---|---|---|---|
| 2026-10-13 procedure vs 2026-10-13 gold | 0.991 | 0.803 | 0.763 | 0.996 | 0.871 | 0.359 | 0.797 |
| this procedure vs this gold | 0.992 | 0.803 | 0.763 | 0.996 | 0.868 | 0.282 | 0.784 |
| same, insect over the 3 logs whose gold has insect | 0.992 | 0.803 | 0.763 | 0.996 | 0.868 | 0.471 | 0.815 |

The 2026-10-13 insect score counted Dice 0 on dub_11 and dub_5, annotated without insect, and scored dub_37 at 0.386
only because gold and procedure shared the false insect slabs; the procedure finds none of dub_37's insect damage
(0.001). Bark, crack and void labels in `gold/` come from the same procedures as the prediction, so for those the
score partly measures consistency.

## Known points

- Insect galleries: a thin branched network confined to one cross-section is Insect. 16 of the author's insect→crack relabels (DUB_16/17/18/20/36/40) are such
  networks and are Insect (the author's answer to crack question 4). The crack review page lists them; rejecting
  there makes them Crack again on the next rebuild.
- Air pockets inside the wood that are not a crack, cavity or gallery are Background (most come from the models;
  short model cracks the redraw drops leave their air as Background too).
- Human component decisions: 1,004; 930 hold in the final labels. Of the other 74, 44 lie in the ignored
  scan ends or were superseded before this release (bark layer, the knot step left off on 6 logs), 16 are the
  gallery relabels above, and 14 are cracks whose outline the redraw changed.

Voxels are about 0.8 × 0.8 mm in-plane and 0.4 mm along the log (0.77 mm on the annotated parts). The
`.seg.nrrd` files open in 3D Slicer with named, coloured segments, and they equal the NIfTI files.
