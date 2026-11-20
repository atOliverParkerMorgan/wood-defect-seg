# Oak-log CT defect labels: release 2026-10-29

Voxel labels for CT scans of oak logs: 31 whole logs labelled without painting (`logs/`) and 21 annotated parts of
5 logs (`gold/`). Built from `wood-defect-seg` branch `review-2` at commit `{SHA}` (the 2026-10-27 release plus the fixes
for the author's 226 pins of 2026-10-28 below; master is unchanged until the author merges).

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

## Conventions (decided by the author, 2026-10-11 to 2026-10-28)

- **Bark** is a layer covering the log. Its inner edge is the first clear grey step under the bark, smooth and parallel
  to the growth rings, and below the furrows. On logs with a dark, dried band under the bark (DUB_14/16/17/18/22/23/36/40)
  the bark is the bright outer layer and the band is wood. A stretch without bark between bark on both sides is a gap in
  the line and gets bark; a flat sawn face has none. Air between two bark plates is bark's, not lifting bark
  (2026-10-26). Air under lifting bark is background. Insect damage, cracks and rot inside the
  layer keep their label. Knots inside the layer are Bark, except real branch stubs that continue below the boundary.
  A thin bright stripe directly under the bark (DUB_2/29/35/39) is wood from halfway up its outer edge (2026-10-28).
  The inner edge of the bark is rarely spiky, and a small closed piece of wood inside the bark is bark (2026-10-28).
  Where the author drew bark or wood, the line follows the drawing. The wood starts right under a sheet of air
  where the bark lifts off, and the line is smoothed along the log (a single slice's spike follows its neighbours) and
  around it (a bulge deeper than its neighbours moves up). On DUB_4 the bark is at most 3.5 mm thick except under lifted plates (the author's note).
- **Rot** only where the CT shows decay: density loss with the rings broken, mottling, or cavities. Stained wood
  with intact rings, including the dark dried-sapwood band of stored logs, is wood. Dark seams along a knot are rot
  where they are tissue; open air in them is crack. Air enclosed in rot is rot, and only a crack that continues into
  sound wood is crack. A dark or hollow knot centre is rot when it is at least 3 mm across or mottled; otherwise it
  is knot. Rot is the decayed tissue only, and the rest of the knot stays knot. A crack along the edge of rot, or the
  air of a cavity in a decayed knot, is rot; a crack through a sound knot is crack along its whole length (2026-10-25).
  Rot in a knot takes the darker tissue connected to it inside the knot, up to 4 mm (from the pins of 2026-10-26).
- **Knots** end where their bright core ends. A dead knot's bark rim, where visible, is Knot. Bright bands that
  the models called knot directly under the bark are wood, also beside a knot that crosses them: the knot crosses
  the band at its own width (2026-10-25).
- **Cracks** are the air gap plus about one voxel of margin, redrawn from the CT. The pith is not a crack. A thin
  branched network confined to one cross-section is an insect gallery. Furrows in the bark are not cracks.
  Insect damage and crack never touch: a touching pair is one object, Crack when it runs at least 15 mm along the
  log, otherwise Insect (2026-10-25). A section split by a wide crack is one log, and the split is Crack. A small,
  roughly round, closed hole of clear air (1.5 to 6 mm across, 1 to 1000 mm³) with sound walls or at the bark/wood
  boundary is Insect, with its rim (2026-10-26). A gallery takes the dark wood connected to it, up to 2.5 mm in the
  cross-section (from the pins of 2026-10-26).
- **Air inside the log** belongs to the defect it lies in (2026-10-19): the open middle of an insect gallery is Insect,
  the open air of a crack is Crack (except a sheet along the surface within 8 mm of it: the gap under lifting bark,
  background), air inside a rotten or hollow knot centre of 3 mm or more is Rot. Air with sound walls stays Background
  (the open question). Voxels just below the air threshold surrounded by tissue (speckle, mostly in the dried band
  under the bark of stored logs) are tissue: Healthy wood, or Bark inside the bark layer. So are the dim voxels of an
  air pocket that are not next to a core of nearly clear air (2026-10-28: DUB_16's band, DUB_4's edge).
- **Background and healthy wood** come from the CT's log geometry. Off the log (air, image corners, the scanner
  support) is background. Log material is never background. A closed air pocket thicker than 6 mm with sound walls
  is background (an open question). Background specks smaller than 1 mm³ inside wood are wood.

## Changes since the release of 2026-10-27

Fixes for the author's 226 pins of 2026-10-28 (`data/annotation/human_review2/pins_2026-10-28.json`, which holds all
730 pins): 200 are drawn (210 filled areas and 111 lines) on DUB_2 (83), DUB_16 (39), DUB_14 (33), DUB_4 (29), DUB_13
(25), DUB_15 (13) and DUB_10 (4). The author drew with a slippery mouse, so a drawing says which class lies under it and the
CT says which voxels. Volumes are over the 31 logs unless `gold/` is named; 12,713 cm³ of labels changed in all (900 cm³ in `gold/`).

- **Bark, every log** (`bark/refine.py`): the inner edge is the median over ±2 degrees around the log (DUB_14: "the
  inner bark is rarely spiky", "bark should rarely have small blobs or lines of healthy wood within it"), and a closed
  piece of wood of at most 30 mm³ whose shell is mostly bark is bark (`background.wood_in_bark`), as is a closed bubble
  of air of at most 30 mm³ with bark all round it (at least 80 % of its shell; `background.air_in_bark`: "bark should
  rarely have small blibs / bubbles", and the author's bark drawings on DUB_2/4/14/16 lie on such pockets; air between
  bark plates is bark's), 65 cm³ over the logs. On most logs this is
  one-voxel jitter both ways (about 100 cm³ each way per log); on the dark-band logs the lines of wood in the bark close
  (wood to bark, net: DUB_14 244, DUB_23 220, DUB_17 192, DUB_18 176, DUB_22 173, DUB_40 160, DUB_36 155 cm³). Of all
  bark/wood changes, 88 % are at most two voxels thick.
- **Bark on the stripe logs** DUB_2/29/35/39: the line sat at the bright stripe's peak, so the stripe's outer half was
  bark ("bark is still usually a bit over the correct boundary", DUB_2). It now starts halfway up the stripe's outer
  edge, at most 4 mm higher: bark to wood, net, DUB_2 422, DUB_35 293, DUB_39 286, DUB_29 262 cm³. On DUB_2's drawn wood the
  boundary is within 1 mm of the author's on 59 % of the columns (21 % before).
- **The author's drawn bark and wood** move the bark line where they are, read together per column (bark down to the
  bark drawn, wood from the top of the wood drawn, halfway where the outlines overlap); a bark line takes the bark down
  to it (DUB_10 #16: "the outer bark here is missed"), a wood drawing that reaches the surface leaves no bark there,
  loose bark beyond it included. Elsewhere the drawn areas are read by their class: wood and bark areas change knot
  specks and Background tissue, crack and insect areas take the dark voxels (insect with its rim), rot the darker
  tissue, knot the tissue; clear air never becomes tissue. Lines take knot and rot within 3 mm of them. A wood area
  takes the dim tissue joined to the log where the log's outline leaves it out (DUB_16 #46, a dim wedge at a crack's
  mouth), a bark area keeps the wood the bark layer calls bark (DUB_13 #16: the log is split in two there, and the rule
  that gives a split-off half's layer bark back to its earlier label had turned the inner part of the drawn band back
  into wood), and a crack line drawn out to the surface takes the air of the crack's mouth, but not the dim tissue
  beside it (DUB_16 #35/#47, DUB_4 #43). DUB_10 #16 ("missed on the couple of last frames", drawn on the last frame,
  36) reaches frame 35 too.
- **Air pockets with dim walls** (`voids.py`): the dim voxels of a pocket that are not next to a core of nearly clear
  air are tissue, Healthy wood or Bark by the layer (DUB_16's dark band, DUB_4's edge: "the edges here are healthy
  wood"): Background to wood 1,155 cm³ and to bark 715 cm³ (the bubbles above included; DUB_4 899, DUB_16 434).
- **Insect**: no new rule. The 51 insect pins on Background pockets sit on voids about 9 mm across at the cambium; no
  size, shape or air test kept them apart from the 17,000 other pockets of those logs (a trial made insect 5 to 13 times
  larger), so only the pinned ones changed. Insect over the logs 399 cm³ (388 on 2026-10-27).
- **The author's pins**: the 730 pins (716 with a class) are 4,428 records here (each click, every second voxel of a
  drawn line, each area); 4,239 hold. Of the 189 that do not, 104 are line points in the air just outside the log, 44
  lie under a later pin of another class (see Known points), and 41 are a voxel or two off: insect lines drawn beside
  the gallery they trace (DUB_14, DUB_16 #24), the inner stroke of DUB_10 #16 along the gap under its bark (it stays
  Crack), bark lines ending in the wood on DUB_4 #23 and DUB_10 #18, and DUB_2 #41's small bark area (79 %).
- In `gold/` only the bark changed (despike, wood and air in bark): wood to bark 445 cm³, bark to wood 348 cm³,
  Background to bark 78 cm³ and to wood 23 cm³ over the 21 parts.
- The 2026-10-27 release, `data/raw/labels_final_v4` and master are unchanged; this release's gold is
  `data/raw/labels_final_v5` (crack codes `data/annotation/gold_crack_v3`). The changes of earlier releases are in their
  READMEs (2026-10-27: the pins of 2026-10-26).

## How the labels were made

- `logs/`: majority vote of two nnU-Net models (Dataset002 and Dataset011, e02_baseline) → per-component decisions
  (1,004 by the author, the rest by a real-vs-spurious filter or the vote) → rot outline level per object (the
  author's choices on all 31 logs, re-predicted without the old rot→crack rule) → crack redraw from the CT → knot
  bands under the bark removed → bark layer (the author approved the line on every log; refined after the pins of
  2026-10-26 and 2026-10-28: the bright outer layer over a dark band, gaps between bark filled, sawn faces bare, bulges
  and single-slice spikes smoothed, the median over ±2 degrees, at most 3.5 mm on DUB_4, the stripe's outer edge on
  DUB_2/29/35/39, the author's drawn bark and wood) → background and healthy wood → air to its defect (small round
  holes are Insect; dim walls are tissue) → small wood pieces in the bark are bark → touching defects decided as one object → galleries and rotten knots take their dark tissue → the author's pins → label 7. The provenance of each log is in `provenance/<log>/`.
- `gold/`: CVAT annotation → bark layer (refined the same way, without drawings) → rot fix on dub_37 → knot stubs through the bark → crack redraw →
  background and healthy wood → air to its defect → touching defects decided as one object → galleries and rotten
  knots take their dark tissue (no pins: the author pinned only `logs/`). The original CVAT labels are not changed.
- `qa.json`: per file, the checks on values, shapes, affines, the seg.nrrd copy and the human decisions.
  `volumes.csv`: class volumes in cm³.

## How good the procedure is

Every step that built `logs/` was also run, without any human decision, on held-out model predictions of the 21
annotated parts and scored against `gold/` (Dice, mean over the 5 logs):

| | wood | knot | rot | bark | crack | insect | mean |
|---|---|---|---|---|---|---|---|
| 2026-10-27 procedure vs 2026-10-27 gold | 0.991 | 0.803 | 0.762 | 0.996 | 0.870 | 0.327 | 0.792 |
| this procedure vs this gold | 0.992 | 0.803 | 0.761 | 0.993 | 0.870 | 0.327 | 0.791 |

The drawings and the pins are on `logs/` only, so on `gold/` only the bark rules changed: bark falls from 0.996 to
0.993 (dub_37 0.988 to 0.979), as the median around the log runs on two slightly different lines (the prediction's and
the annotation's). Insect per log is unchanged: dub_1 0.732, dub_3 0.734, dub_37 0.087, dub_11 0.082, dub_5 0.000.

Bark, crack, void and reconcile labels in `gold/` come from the same procedures as the prediction, so for those the
score partly measures consistency; the author's review on the page is the check of correctness.

## Known points

- Insect galleries: a thin branched network confined to one cross-section is Insect. 16 of the author's insect→crack relabels (DUB_16/17/18/20/36/40) are such
  networks and are Insect (the author's answer to crack question 4). The crack review page lists them; rejecting
  there makes them Crack again on the next rebuild.
- Air pockets inside the wood that are not a crack, cavity or gallery are Background (most come from the models;
  short model cracks the redraw drops leave their air as Background too).
- Human component decisions: 1,004; 777 hold in the final labels. Of the 227 others, 154 are insect decisions (153
  keeps, 1 relabel to insect) on galleries joined to a crack that runs at least 15 mm along the log, which the
  insect/crack rule of 2026-10-25 makes Crack, and 18 are relabels to crack of short pieces the same rule makes
  Insect; 39 lie in the ignored scan ends; the rest lie under thinner bark or in redrawn crack outlines.
- Galleries grown into dark wood leave a scatter of single voxels around some galleries in the dark band under the
  bark (DUB_14/17/23); the large additions are holes and gallery air.
- 13 of the author's pins of 2026-10-26 are comments without a class (DUB_2, 4, 9, 12, 14, 20, 22, 35, 36), and one of
  2026-10-28 (DUB_2 #29: "4", read as Bark); the comments changed nothing.
- Pins are applied in the order the author made them, so a later pin on the same voxels wins: DUB_4 #26 (bark) under
  #33 (crack, the same stroke a minute later: the crack through the bark is Crack), DUB_4 #20 (wood) under #23 ("this
  slightly disconnected part is the only bark"), DUB_15 #9 (rot) under #10 (wood) and #15 (crack), DUB_15 #10 (wood)
  under #11/#12 (knot), DUB_14 #35 under #36 and #61.
- Points of drawn lines that lie in the air just outside the log (the slippery mouse) do not hold and get no patch:
  104 points, most on DUB_4 #20/#23, DUB_10 #16 and DUB_16 #34/#51/#52.
- The air holes the author circled as Bark on DUB_14 #35 that touch the wood (at the cambium) stay Background: pockets
  there are what the author's insect pins mark elsewhere; only bubbles with bark all round are Bark.
- DUB_13 #16 is a Knot pin whose four bands along the surface are read as Bark (Claude's reading; the bands are bark).
- Insect holes that no pin marks are not found automatically (see Insect above).
- The bark layer's refined line of the 2026-10-27 release was not kept on disk (the rebuild overwrote it); that
  release's labels are unchanged and can be rebuilt from commit 007a9aa.

Voxels are about 0.8 × 0.8 mm in-plane and 0.4 mm along the log (0.77 mm on the annotated parts). The
`.seg.nrrd` files open in 3D Slicer with named, coloured segments, and they equal the NIfTI files.
