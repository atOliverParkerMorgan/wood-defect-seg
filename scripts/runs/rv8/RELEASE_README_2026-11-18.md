# Oak-log CT defect labels: release 2026-11-18

Voxel labels for CT scans of oak logs: 31 whole logs labelled without painting (`logs/`) and 21 annotated parts of
5 logs (`gold/`). Built from `wood-defect-seg` branch `review-2` at commit `{SHA}` (the 2026-11-14 release plus round 6: the author's
271 drawings of 2026-11-15/17, below; master is unchanged until the author merges).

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

## Conventions (decided by the author, 2026-10-11 to 2026-11-17)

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
  down to 12 mm under the bark unless the knot reaches 14 mm deep (2026-11-14). The bark includes the inner bark: on
  DUB_23/24/27/28/31/34, where the author drew it, the line lies 2.3-4.5 mm deeper (one offset per log, 2026-11-17). A
  bare stretch the author drew on neighbouring planes along the log is bare between the planes too (DUB_30).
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
  the cambium (at most 6 mm across and 30 mm along the log), which are Insect (2026-11-14). Galleries cut across are
  Insect (2026-11-17): in a cross-section, an enclosed hole of clear air at least 3 mm² and at most 10 mm long, within
  2 mm of the wood and 2.5-20 mm under the surface (larvae tunnels in the inner bark and the outer sapwood), also where
  in 3-D it joins the gap under the bark, when the holes make a 3-D piece of at least 10 mm³ or touch insect; and a
  crack piece within 20 mm of the surface whose cross-sections are
  cavities (at least 2 mm wide, at most 10 mm long, less than 4 times as long as wide), not in the bark. Voxels just below the air threshold surrounded by tissue (speckle, mostly in the dried band
  under the bark of stored logs) are tissue: Healthy wood, or Bark inside the bark layer. So are the dim voxels of an
  air pocket that are not next to a core of nearly clear air (2026-10-28: DUB_16's band, DUB_4's edge).
- **Background and healthy wood** come from the CT's log geometry. Off the log (air, image corners, the scanner
  support) is background. Log material is never background. Background specks smaller than 1 mm³ inside wood are wood.

## Changes since the release of 2026-11-14

Round 6: the author's 271 drawings of 2026-11-15/17 (`data/annotation/human_review2/pins_2026-11-17.json`, which holds
all 1,224 pins): DUB_23 110, DUB_25 38, DUB_26 36, DUB_28 35, DUB_35 13, DUB_24 10, DUB_30 9, DUB_27 8, DUB_31 6, DUB_34 4,
DUB_29 2, "not perfect, made by hand". Each idea was measured on the CT first (spec
`docs/superpowers/specs/2026-11-17-round6-design.md`) and made a rule where the measurement supported it. 11,278 cm³ of
labels changed over the logs and 30.4 cm³ in `gold/`.

- **Bark includes the inner bark** (DUB_23/24/27/28/31/34: the author's bark areas end 2.3-4.5 mm under the line,
  steadily along each log; one offset per log fits them better than any grey-level boundary): 8,530 cm³ wood → bark
  over the six logs (DUB_31 +1,921, DUB_34 +1,519, DUB_23 +1,736, DUB_24 +1,306, DUB_27 +1,142, DUB_28 +884). These
  are the largest changes of the release: bark is 30-60 % thicker on those logs.
- **No bark on bare wood** (the author's wood areas on DUB_25/26/30 and DUB_28's face; the audit found the same band
  on logs never drawn on, DUB_9/20/8/15/19): 2,097 cm³ bark → wood (DUB_30 469, DUB_20 300, DUB_24 228, DUB_25 197,
  DUB_26 146, DUB_28 123, DUB_9 109). The gap step of 2026-10-26 had painted bark over debarked stretches; now a gap
  is bark only where a presence model pooled over the author's drawings (six logs) or the nnU-Net models say bark,
  and thin bark goes where both say there is none. On DUB_30 the wood the author drew on neighbouring planes along
  the log covers the stretch between the planes.
- **Galleries cut across are Insect** (DUB_23's 280 drawn holes at the bark/wood boundary): 402 cm³ Background →
  Insect over the logs (DUB_23 60, DUB_16 52, DUB_17 34, DUB_36 32, DUB_22 30, DUB_4 30, DUB_18 29, DUB_40 29,
  DUB_14 29, DUB_19 16), 25 cm³ in `gold/`. A hole cut across a slice or two only is a pore: the holes must make a
  3-D piece of at least 10 mm³ or touch insect (the drawn galleries were 33 mm³ and more).
- **The author's insect keeps stand**: 153 insect components the author kept in the October review had become Crack
  under the insect/crack rule (they join a crack of 15 mm or more along the log); they are Insect again, and 18 crack
  relabels Crack. With cavities the models called crack: 74 cm³ Crack → Insect (DUB_14 22, DUB_17 13).
- **Specks**: knot and rot pieces under 5 mm³ and insect tissue under 2 mm³ take the tissue around them (6,436 knot
  pieces under 5 mm³ in the 2026-11-14 release, 88 % of DUB_2's knot pieces).
- **Pins**: the 1,224 pins are 10,825 records; 10,165 (94 %) hold. The 271 new drawings hold at 2,566 of their 2,803
  points and areas (DUB_23 insect 1,081/1,243: the misses are line points on air open to the outside, the gap under
  lifting bark; DUB_35 rot 47/67: points on the bright knot ring around the decayed core). Earlier records: 65 more
  hold than on 2026-11-14 (DUB_40 +27, DUB_4 +17, DUB_36 +7, DUB_39 +7), two hold no longer, each overruled by the
  author's later drawing on the same spot (DUB_24 #1 crack under #13/#15/#16 insect; DUB_28 #16 wood under a bark area).
- **Not done** (the drawings fix them where drawn): DUB_25's grey radial lines and DUB_24's tunnel along the boundary
  as insect (no CT measure separates them from checks), DUB_35's decayed knot core as rot. Seen in the audit and left
  for the author: a conical knot at DUB_13's surface (381, 133, 560) the knot step removed, a small knot at DUB_21's
  pith (233, 250, 938), and thin bright radial lines (pin knots or broad rays) Knot on DUB_8 but wood on DUB_12/21/22.

## How the labels were made

- `logs/`: majority vote of two nnU-Net models (Dataset002 and Dataset011, e02_baseline) → per-component decisions
  (1,004 by the author, the rest by a real-vs-spurious filter or the vote) → rot outline level per object (the
  author's choices on all 31 logs, re-predicted without the old rot→crack rule) → crack redraw from the CT → knot
  bands under the bark removed → bark layer (the author approved the line on every log; refined after the pins of
  2026-10-26 and 2026-10-28: the bright outer layer over a dark band, gaps between bark filled, sawn faces bare, bulges
  and single-slice spikes smoothed, the median over ±2 degrees, on DUB_4 where the bark is learned from the author's
  drawings, the stripe's outer edge on DUB_2/29/35/39; after the pins of 2026-11-17: gaps filled and thin bark kept
  only where a presence model pooled over the author's drawings or the nnU-Net models say bark, the line 2.3-4.5 mm
  deeper on DUB_23/24/27/28/31/34; the author's drawn bark and wood, last) → background and healthy wood
  → air to its defect (small round holes are Insect; dim walls are tissue; closed pockets are a defect; galleries cut
  across are Insect) → crack mouths → small wood pieces in the bark are bark → touching defects decided as one object → galleries and rotten knots take their dark tissue → the author's pins (read without the crack mouths and the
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
| 2026-11-14 procedure vs 2026-11-14 gold | 0.992 | 0.803 | 0.760 | 0.993 | 0.868 | 0.340 | 0.793 |
| this procedure vs this gold | 0.992 | 0.803 | 0.760 | 0.993 | 0.868 | 0.569 | 0.831 |

Insect gains from the galleries (+0.229): the gold and the procedure now both label the holes at the bark/wood
boundary Insect, so the gain is agreement on a rule, not independent evidence. Against the hand labels (CVAT), which
no rule has touched and whose annotators did not mark those holes, the procedure's insect Dice falls from 0.282 to
0.215 (mean of classes 1-6 0.668): the author's round-6 drawings and the hand labels differ on what a hole at the
cambium is. The bark rulings of round 6 are per log and do not run on the gold.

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
- Human component decisions: 1,004. The 153 insect keeps and 18 crack relabels that the insect/crack rule overruled
  until this release now stand (round 6); the others that do not hold lie in the ignored scan ends, under the bark
  layer or in redrawn crack outlines.
- Bark thickness: on DUB_23/24/27/28/31/34 the bark includes the inner bark (one offset per log from the author's
  drawings); the other logs keep the approved line. A model trained on the release sees two conventions of the
  bark's inner edge until the author draws on the other logs (the page's bark chips say which logs have an offset).
- `provenance/qa_summary.json` flags insect on every file: its check (from round 2) counts insect lost and insect added
  from anything but air or the crack redraw's insect code. This release does both on purpose: the speck and pore
  steps remove 7 cm³ of insect over the logs, the gallery step and the author's restored insect keeps add 70 cm³ from
  crack, bark and wood.
- Insect in `gold/` on dub_11 and dub_5, whose hand labels have none: the holes and galleries the rules call Insect
  (the gallery step adds 25 cm³ over the gold). Score insect against the hand labels separately (`results/bench/hand`).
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
