# Oak-log CT defect labels: release 2026-11-14

Voxel labels for CT scans of oak logs: 31 whole logs labelled without painting (`logs/`) and 21 annotated parts of
5 logs (`gold/`). Built from `wood-defect-seg` branch `review-2` at commit `{SHA}` (the 2026-11-12 release plus round 5: the author's
106 drawings of 2026-11-12/14, below; master is unchanged until the author merges).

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

## Conventions (decided by the author, 2026-10-11 to 2026-11-14)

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
  around it (a bulge deeper than its neighbours moves up). DUB_4 is partly debarked: where the rays run up to the
  surface there is no bark, and the bark left is the loose plates, down to the gap or seam under them; where it is,
  is learned from the author's drawings (2026-11-08). On the four stripe logs knot labels along the stripe are wood
  down to 12 mm under the bark unless the knot reaches 14 mm deep (2026-11-14).
- **Rot** only where the CT shows decay: density loss with the rings broken, mottling, or cavities. Stained wood
  with intact rings, including the dark dried-sapwood band of stored logs, is wood. Dark seams along a knot are rot
  where they are tissue; open air in them is crack. Air enclosed in rot is rot, and only a crack that continues into
  sound wood is crack. A dark or hollow knot centre is rot when it is at least 3 mm across or mottled; otherwise it
  is knot. Rot is the decayed tissue only, and the rest of the knot stays knot. A crack along the edge of rot, or the
  air of a cavity in a decayed knot, is rot; a crack through a sound knot is crack along its whole length (2026-10-25).
  Rot in a knot takes the darker tissue connected to it inside the knot, up to 4 mm (from the pins of 2026-10-26).
  Crack labels within 2 mm of rot are rot; a crack piece lying mostly there is rot up to 5 mm from the rot, and
  crack beyond (2026-11-14).
- **Knots** end where their bright core ends. A dead knot's bark rim, where visible, is Knot. Bright bands that
  the models called knot directly under the bark are wood, also beside a knot that crosses them: the knot crosses
  the band at its own width (2026-10-25). Small pieces of knot along the bark (under 50 mm³, or never deeper than
  8 mm under the bark) are noise: wood, and bark inside the bark layer (2026-11-14).
- **Cracks** are the air gap plus about one voxel of margin, redrawn from the CT. The open mouth of a crack at the
  surface is Crack, also across a gap under bark that the crack opens into, over the crack's width (2026-11-08). The pith is not a crack. A thin
  branched network confined to one cross-section is an insect gallery. Furrows in the bark are not cracks.
  Insect damage and crack never touch: a touching pair is one object, Crack when it runs at least 15 mm along the
  log, otherwise Insect (2026-10-25). A section split by a wide crack is one log, and the split is Crack. A small,
  roughly round, closed hole of clear air (1.5 to 6 mm across, 1 to 1000 mm³) with sound walls or at the bark/wood
  boundary is Insect, with its rim (2026-10-26). A gallery takes the dark wood connected to it, up to 2.5 mm in the
  cross-section (from the pins of 2026-10-26).
- **Air inside the log** belongs to the defect it lies in (2026-10-19): the open middle of an insect gallery is Insect,
  the open air of a crack is Crack (except a sheet along the surface within 8 mm of it: the gap under lifting bark,
  background), air inside a rotten or hollow knot centre of 3 mm or more is Rot. A closed air pocket with sound walls
  (up to 20 cm³) is a defect: Rot in rot, Crack where it touches a crack or is long and thin (at least 4 times as long
  as wide, at most 2 mm wide), otherwise Insect; the gap under lifting bark stays Background, except short galleries at
  the cambium (at most 6 mm across and 30 mm along the log), which are Insect (2026-11-14). Voxels just below the air threshold surrounded by tissue (speckle, mostly in the dried band
  under the bark of stored logs) are tissue: Healthy wood, or Bark inside the bark layer. So are the dim voxels of an
  air pocket that are not next to a core of nearly clear air (2026-10-28: DUB_16's band, DUB_4's edge).
- **Background and healthy wood** come from the CT's log geometry. Off the log (air, image corners, the scanner
  support) is background. Log material is never background. Background specks smaller than 1 mm³ inside wood are wood.

## Changes since the release of 2026-11-12

Round 5: the author's 106 drawings of 2026-11-12/14 (`data/annotation/human_review2/pins_2026-11-14.json`, which holds
all 953 pins): DUB_36 46, DUB_40 41, DUB_39 18, DUB_4 1, "approximate, by hand": each idea was measured on the CT first
and turned into a rule for every log where the measurement supported it. 362 cm³ of labels changed over the logs and
7.3 cm³ in `gold/`.

- **Closed air pockets are a defect** (DUB_40 #81: "inside the wood ... there should never be background"): 37.7 cm³
  of Background became Insect over the logs, pockets and the author's insect drawings together (13.7 on DUB_40, most
  of it drawn; 5.1 each on DUB_22/23/36), with a little Crack and Rot.
  Pockets are judged after the dim tissue around them is made wood. Larger air (DUB_4's 1,231 cm³ at a scan end), air
  running into the scan ends, a gap at one depth along the surface and the gap under lifting bark stay Background.
- **Cracks in rot are rot** (DUB_36 #81 #86 #91 #97 #98 #115): 89.8 cm³ of Crack became Rot over the logs (69.8 on
  DUB_36, 6.6 on DUB_10), 6.0 cm³ in `gold/`. The large crack networks the author drew rot over on DUB_36 (#97 #98
  #115 #116 #123: decayed knot and pitted tissue, with no rot label near) are rot only where drawn: no CT measure tried
  separates them from real cracks.
- **Knot noise along the bark** (DUB_40 #97 "knots are ... basically never, only noise, especially around bark"; DUB_39
  #27 "saw a lot of issues like this with knot, fix systematically"): small or shallow knot pieces along the bark are
  wood on every log, and on the four stripe logs knot along the stripe goes down to 12 mm: 96.6 cm³ Knot → wood
  (43.6 on DUB_39, 19.5 on DUB_35, 12.8 on DUB_2).
- **Bark** from the new bark and wood drawings (DUB_39, DUB_40, DUB_36): 33.5 cm³ wood → bark, 25.4 cm³ bark → wood.
- **The author's pins**: the 953 pins are 8,022 records here; 7,536 (94 %) hold. The 106 new drawings hold at 2,239 of
  their 2,403 points and areas: DUB_36 740/806 (rot 253/266, insect 250/269, crack 188/222), DUB_39 400/417, DUB_40
  1,099/1,179 (insect 609/689: points on clear air the CT shows no wall around), DUB_4 0/1 (#157, a wood area over air).
  Every earlier record holds exactly as it did on 2026-11-12. The new rules run before the pins, and the pins read the
  labels without the new pockets, so each earlier drawing does what it did.
- **Not done**: DUB_36 #89 ("this is knot, fix in all other frames") is a local fix on its frames: followed along the
  log, the bright tissue beside the decay is barely brighter than the wood, and the result was speckled.
- The 2026-11-12 release, `data/raw/labels_final_v6` and master are unchanged; this release's gold is
  `data/raw/labels_final_v7`. The changes of earlier releases are in their READMEs.

## How the labels were made

- `logs/`: majority vote of two nnU-Net models (Dataset002 and Dataset011, e02_baseline) → per-component decisions
  (1,004 by the author, the rest by a real-vs-spurious filter or the vote) → rot outline level per object (the
  author's choices on all 31 logs, re-predicted without the old rot→crack rule) → crack redraw from the CT → knot
  bands under the bark removed → bark layer (the author approved the line on every log; refined after the pins of
  2026-10-26 and 2026-10-28: the bright outer layer over a dark band, gaps between bark filled, sawn faces bare, bulges
  and single-slice spikes smoothed, the median over ±2 degrees, on DUB_4 where the bark is learned from the author's
  drawings, the stripe's outer edge on DUB_2/29/35/39, the author's drawn bark and wood) → background and healthy wood
  → air to its defect (small round holes are Insect; dim walls are tissue; closed pockets are a defect) → crack mouths → small wood pieces in the bark are bark → touching defects decided as one object → galleries and rotten knots take their dark tissue → the author's pins (read without the crack mouths and the
  pockets; both stay where the pins leave air, the pockets not inside the author's wood areas) → label 7. The provenance of each log is in `provenance/<log>/`.
- `gold/`: CVAT annotation → bark layer (refined the same way, without drawings) → rot fix on dub_37 → knot stubs through the bark → crack redraw →
  background and healthy wood → air to its defect → crack mouths → touching defects decided as one object → galleries
  and rotten knots take their dark tissue (no pins: the author pinned only `logs/`). The original CVAT labels are not changed.
- `qa.json`: per file, the checks on values, shapes, affines, the seg.nrrd copy and the human decisions.
  `volumes.csv`: class volumes in cm³.

## How good the procedure is

Every step that built `logs/` was also run, without any human decision, on held-out model predictions of the 21
annotated parts and scored against `gold/` (Dice, mean over the 5 logs):

| | wood | knot | rot | bark | crack | insect | mean |
|---|---|---|---|---|---|---|---|
| 2026-11-12 procedure vs 2026-11-12 gold | 0.992 | 0.803 | 0.761 | 0.993 | 0.871 | 0.328 | 0.791 |
| this procedure vs this gold | 0.992 | 0.803 | 0.760 | 0.993 | 0.868 | 0.340 | 0.793 |

Insect gains from the pockets (+0.012); cracks in rot move 6 cm³ of crack to rot in the gold (crack −0.003, rot
−0.001). The stripe logs' knot zone is a ruling for four logs and does not run on the gold.

Bark, crack, void and reconcile labels in `gold/` come from the same procedures as the prediction, so for those the
score partly measures consistency; the author's review on the page is the check of correctness.

## Known points

- Insect galleries: a thin branched network confined to one cross-section is Insect. 16 of the author's insect→crack relabels (DUB_16/17/18/20/36/40) are such
  networks and are Insect (the author's answer to crack question 4). The crack review page lists them; rejecting
  there makes them Crack again on the next rebuild.
- Closed pockets in the wood are Insect by default: on the stored logs some are open cells of the dried band rather
  than galleries (round 3 found no CT test that tells them apart; the author chose pockets as a defect).
- The learned knot filter (from the author's knot drawings) is built but used on no log: no log has enough knot
  drawings (at most 4) to check it on held-out drawings.
- Human component decisions: 1,004; 777 hold in the final labels. Of the 227 others, 154 are insect decisions (153
  keeps, 1 relabel to insect) on galleries joined to a crack that runs at least 15 mm along the log, which the
  insect/crack rule of 2026-10-25 makes Crack, and 18 are relabels to crack of short pieces the same rule makes
  Insect; 39 lie in the ignored scan ends; the rest lie under thinner bark or in redrawn crack outlines.
- Galleries grown into dark wood leave a scatter of single voxels around some galleries in the dark band under the
  bark (DUB_14/17/23); the large additions are holes and gallery air.
- 13 of the author's pins of 2026-10-26 are comments without a class (DUB_2, 4, 9, 12, 14, 20, 22, 35, 36), and one of
  2026-10-28 (DUB_2 #29: "4", read as Bark); the comments changed nothing.
- DUB_4's learned bark can be wrong on single short stretches (on the drawn frames 1-2 % of the drawn columns
  disagree); where it is, a drawing on that frame moves it (the drawings are read last).
- Pins are applied in the order the author made them, so a later pin on the same voxels wins: DUB_4 #39 (a wood line
  along the surface, 28 Oct) under #50/#52 (the crack's mouth, 6 Nov), DUB_4 #26 (bark) under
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
