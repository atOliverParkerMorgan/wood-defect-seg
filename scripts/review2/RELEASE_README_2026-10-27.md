# Oak-log CT defect labels: release 2026-10-27

Voxel labels for CT scans of oak logs: 31 whole logs labelled without painting (`logs/`) and 21 annotated parts of
5 logs (`gold/`). Built from `wood-defect-seg` branch `review-2` at commit `{SHA}` (the 2026-10-26 release plus the fixes
for the author's 504 pins of 2026-10-26 below; master is unchanged until the author merges).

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

## Conventions (decided by the author, 2026-10-11 to 2026-10-26)

- **Bark** is a layer covering the log. Its inner edge is the first clear grey step under the bark, smooth and parallel
  to the growth rings, and below the furrows. On logs with a dark, dried band under the bark (DUB_14/16/17/18/22/23/36/40)
  the bark is the bright outer layer and the band is wood. A stretch without bark between bark on both sides is a gap in
  the line and gets bark; a flat sawn face has none. Air between two bark plates is bark's, not lifting bark
  (2026-10-26). Air under lifting bark is background. Insect damage, cracks and rot inside the
  layer keep their label. Knots inside the layer are Bark, except real branch stubs that continue below the boundary.
  A thin bright stripe directly under the bark (DUB_2/29/35/39) is wood. The wood starts right under a sheet of air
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
  under the bark of stored logs) are tissue: Healthy wood, or Bark inside the bark layer.
- **Background and healthy wood** come from the CT's log geometry. Off the log (air, image corners, the scanner
  support) is background. Log material is never background. A closed air pocket thicker than 6 mm with sound walls
  is background (an open question). Background specks smaller than 1 mm³ inside wood are wood.

## Changes since the release of 2026-10-26

Fixes for the author's 504 pins of 2026-10-26 (`data/annotation/human_review2/pins_2026-10-26.json`; 491 name a
class, 13 are comments that name none). Volumes are over the 31 logs unless `gold/` is named.

- **Bark** (`bark/refine.py` replaces the ray trim of 2026-10-26, which cut notches into real bark): on the dark-band
  logs the bark is the bright outer layer over the band; a stretch without bark between bark on both sides gets bark;
  flat sawn faces stay bare; bulges and single-slice spikes are smoothed; DUB_4 at most 3.5 mm everywhere. The line
  moved both ways: bark to wood 8,017 cm³ (DUB_23 1,049, DUB_16 998, DUB_36 667), wood to bark 7,870 cm³ (DUB_14 590,
  DUB_30 572, DUB_36 506); total bark 113,984 → 113,798 cm³. In `gold/`: wood to bark 1,212 cm³ (mostly dub_11),
  bark to wood 355 cm³.
- **Knots** under the bright stripe of DUB_2/29/35/39 are wood down to 8 mm under the bark: knot to wood 117.5 cm³
  (DUB_2 45.7, DUB_39 38.6, DUB_35 21.9). Knot inside the refined bark layer is Bark: 96.4 cm³.
- **Insect** (`voids.py`, `reconcile.py`): a small round closed hole of clear air is Insect with a one-voxel rim
  (background to insect 36.4 cm³); a gallery takes the dark wood connected to it, up to 2.5 mm in the cross-section
  (the pins on partly labelled galleries, DUB_17: "insect damage should be larger"): wood to insect 87.1 cm³, bark to
  insect 16.2 cm³. Insect 247 → 388 cm³, mostly on the dark-band logs: DUB_23 14 → 44, DUB_14 42 → 65, DUB_17 33 → 49,
  DUB_22 37 → 50, DUB_40 32 → 44, DUB_18 25 → 38, DUB_36 24 → 37 cm³.
- **Rot and crack**: rot becomes crack only where it is a thin seam; crack specks become Insect beside a gallery or Rot
  in a decayed knot; rot takes the darker tissue connected to it inside a knot, up to 4 mm (never outside knots, where
  the dried band is as dark). Crack to rot 38.3 cm³ (DUB_36 33.3), knot to rot 14.9 cm³. A radial crack mouth at the
  surface is Crack (background to crack 21.6 cm³).
- **The author's pins** (`annotation/pins.py`): after all rules, each pin corrects the structure it sits on, from the
  pinned slice halfway to the next frame of the page each way. All 491 hold: 220 already did after the rules, 251
  by their class's rule, 8 by a fallback (the darkest path to the crack, the crack beside an insect pin), 12 by a
  3×3×3 patch where the CT shows nothing to follow (DUB_13 bark in air; insect on plain wood on DUB_16/18/36/40;
  background on DUB_17/36; rot on DUB_40). `provenance/<log>/pins.json` lists what was done for each pin.
- The 2026-10-26 release, `data/raw/labels_final_v3` and master are unchanged; this release's gold is
  `data/raw/labels_final_v4` (crack codes `data/annotation/gold_crack_v3`).

## How the labels were made

- `logs/`: majority vote of two nnU-Net models (Dataset002 and Dataset011, e02_baseline) → per-component decisions
  (1,004 by the author, the rest by a real-vs-spurious filter or the vote) → rot outline level per object (the
  author's choices on all 31 logs, re-predicted without the old rot→crack rule) → crack redraw from the CT → knot
  bands under the bark removed → bark layer (the author approved the line on every log; refined after the pins of
  2026-10-26: the bright outer layer over a dark band, gaps between bark filled, sawn faces bare, bulges and
  single-slice spikes smoothed, at most 3.5 mm on DUB_4) → background and healthy wood → air to its defect (small
  round holes are Insect) → touching defects decided as one object → galleries and rotten knots take their dark tissue → the author's pins → label 7. The provenance of each log is in `provenance/<log>/`.
- `gold/`: CVAT annotation → bark layer (refined the same way) → rot fix on dub_37 → knot stubs through the bark → crack redraw →
  background and healthy wood → air to its defect → touching defects decided as one object → galleries and rotten
  knots take their dark tissue (no pins: the author pinned only `logs/`). The original CVAT labels are not changed.
- `qa.json`: per file, the checks on values, shapes, affines, the seg.nrrd copy and the human decisions.
  `volumes.csv`: class volumes in cm³.

## How good the procedure is

Every step that built `logs/` was also run, without any human decision, on held-out model predictions of the 21
annotated parts and scored against `gold/` (Dice, mean over the 5 logs):

| | wood | knot | rot | bark | crack | insect | mean |
|---|---|---|---|---|---|---|---|
| 2026-10-26 procedure vs 2026-10-26 gold | 0.992 | 0.803 | 0.763 | 0.996 | 0.870 | 0.353 | 0.796 |
| this procedure vs this gold | 0.991 | 0.803 | 0.762 | 0.996 | 0.870 | 0.327 | 0.792 |
| same, insect over dub_1/3/37 (the logs whose 2026-10-26 gold had insect) | 0.991 | 0.803 | 0.762 | 0.996 | 0.870 | 0.518 | 0.823 |

Insect per log (this vs 2026-10-26): dub_1 0.733 (0.707), dub_3 0.734 (0.704), dub_37 0.087 (0.003), dub_11 0.082
(no insect in the old gold), dub_5 0.000 (0.000). The mean falls because the hole rule now gives dub_11's gold insect,
which the held-out prediction mostly misses; on every log that had insect before, insect rose.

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
- 13 of the author's pins are comments without a class (DUB_2, 4, 9, 12, 14, 20, 22, 35, 36); they changed nothing.

Voxels are about 0.8 × 0.8 mm in-plane and 0.4 mm along the log (0.77 mm on the annotated parts). The
`.seg.nrrd` files open in 3D Slicer with named, coloured segments, and they equal the NIfTI files.
