# Oak-log CT defect labels: release 2026-11-20

Voxel labels for CT scans of oak logs: 31 whole logs labelled without painting (`logs/`) and 21 annotated parts of
5 logs (`gold/`). Built from `wood-defect-seg` branch `review-2` at commit `{SHA}` (the 2026-11-18 release plus round 7: the author's
227 drawings of 2026-11-19/20 and Claude's review of the logs the author did not draw on, below; master is unchanged
until the author merges).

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

## Conventions (decided by the author, 2026-10-11 to 2026-11-20)

- **Bark** is a layer covering the log. Its inner edge is the first clear grey step under the bark, smooth and parallel
  to the growth rings, and below the furrows. On logs with a dark, dried band under the bark (DUB_14/16/17/18/22/23/36/40)
  the bark is the bright outer layer and the band is wood. A stretch without bark between bark on both sides is a gap in
  the line and gets bark; a flat sawn face has none. Air between two bark plates is bark's, not lifting bark
  (2026-10-26). Air under lifting bark is background. The thin seam
  of air between bark that is still attached and the wood (at most 3 mm across, wood and bark on opposite sides) is
  Insect on DUB_16/17/18/22/40 and Crack on DUB_21/30, as the author drew it there (2026-11-20); on the other logs it
  stays background. Insect damage, cracks and rot inside the
  layer keep their label. Knots inside the layer are Bark, except real branch stubs that continue below the boundary.
  A thin bright stripe directly under the bark (DUB_2/29/35/39) is wood from halfway up its outer edge (2026-10-28).
  The inner edge of the bark is rarely spiky, and a small closed piece of wood inside the bark is bark (2026-10-28).
  Where the author drew bark or wood, the line follows the drawing. The wood starts right under a sheet of air
  where the bark lifts off, and the line is smoothed along the log (a single slice's spike follows its neighbours) and
  around it (a bulge deeper than its neighbours moves up). DUB_4 is partly debarked: where the rays run up to the
  surface there is no bark, and the bark left is the loose plates, down to the gap or seam under them; where it is,
  is learned from the author's drawings (2026-11-08). On the four stripe logs knot labels along the stripe are wood
  down to 12 mm under the bark unless the knot reaches 14 mm deep (2026-11-14). The bark includes the inner bark: on
  DUB_19/23/24/27/28/30/31/34, where the author drew it, the line lies 1.75-4.5 mm deeper (one offset per log,
  2026-11-17 and 2026-11-20). A
  bare stretch the author drew on neighbouring planes along the log is bare between the planes too (DUB_30).
- **Rot** only where the CT shows decay: density loss with the rings broken, mottling, or cavities. Stained wood
  with intact rings, including the dark dried-sapwood band of stored logs, is wood. Dark seams along a knot are rot
  where they are tissue; open air in them is crack. Air enclosed in rot is rot, and only a crack that continues into
  sound wood is crack. A dark or hollow knot centre is rot when it is at least 3 mm across or mottled; otherwise it
  is knot. Rot is the decayed tissue only, and the rest of the knot stays knot. A crack along the edge of rot, or the
  air of a cavity in a decayed knot, is rot; a crack through a sound knot is crack along its whole length (2026-10-25).
  Rot in a knot takes the darker tissue connected to it inside the knot, up to 4 mm (from the pins of 2026-10-26).
  Crack labels within 2 mm of rot are rot; a crack piece lying mostly there is rot up to 5 mm from the rot, and
  crack beyond (2026-11-14). On DUB_36 the networks of short fissures in the decayed heartwood around both piths are
  rot (cubical rot at an earlier stage); the long checks and the open star shakes stay crack (2026-11-20).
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
  2 mm of the wood (plus the log's inner-bark offset) and 2.5-20 mm under the surface (larvae tunnels in the inner
  bark and the outer sapwood), also where
  in 3-D it joins the gap under the bark, when the holes make a 3-D piece of at least 10 mm³ or touch insect; and a
  crack piece within 20 mm of the surface whose cross-sections are
  cavities (at least 2 mm wide, at most 10 mm long, less than 4 times as long as wide), not in the bark. Voxels just below the air threshold surrounded by tissue (speckle, mostly in the dried band
  under the bark of stored logs) are tissue: Healthy wood, or Bark inside the bark layer. So are the dim voxels of an
  air pocket that are not next to a core of nearly clear air (2026-10-28: DUB_16's band, DUB_4's edge).
- **Background and healthy wood** come from the CT's log geometry. Off the log (air, image corners, the scanner
  support) is background. Log material is never background. Background specks smaller than 1 mm³ inside wood are wood.

## Changes since the release of 2026-11-18

Round 7: the author's 227 drawings of 2026-11-19/20 (`data/annotation/human_review2/pins_2026-11-20.json`, which holds
all 1,451 pins): DUB_22 42, DUB_16 34, DUB_17 22, DUB_21 18, DUB_30 18, DUB_24 15, DUB_36 15, DUB_18 14, DUB_23 10,
DUB_40 10, DUB_20 9, DUB_19 5, and a few on DUB_26-39. The author asked for the logs they did not draw on (DUB_2-15,
25, 35) to be reviewed by hand; Claude's corrections are pins of their own
(`data/annotation/human_review2/pins_claude_2026-11-20.json`, author "claude"), applied before the author's, so an
author's pin always wins. 2,895 cm³ of labels changed over the logs. `gold/` is gold v9 (labels_final_v9),
approved by the author on 2026-11-20: 720 cm³ changed, 708 cm³ of it bark painted over bare wood → wood
(dub_11 444, dub_37 217, dub_3 56 cm³; gold bark 12.9 → 12.2 L).

- **Inner bark on three more logs** (the author drew bark rings below the line on DUB_18/19/21/30 and again on
  DUB_22/24/27/28/31/34): the offset per log that fits the new drawings best, checked on drawings held out of the fit:
  DUB_19 1.75 mm (911 cm³ wood → bark), DUB_30 2.25 mm (666 cm³), DUB_27 3.75 mm instead of 2.5 (531 cm³). No
  global offset: the best one ranges from 0 to 4.5 mm between logs, and on DUB_18/21/22 none improved the held-out fit.
- **The seam between attached bark and the wood** (the author's insect lines along it on DUB_16/17/18/22/40, the logs
  with the dark band under the bark, and crack lines on DUB_21/30): a per-log ruling (`configs/rulings/seam.json`)
  labels that seam, air at most 3 mm across with the wood and the bark on opposite sides of it: 6-12 cm³ per log
  (DUB_30 crack +20 cm³, DUB_21 +15 cm³ with the drawings). Air in the outer bark furrows is never seam.
- **DUB_36 crack vs rot** (the author's #125: "the rot around the main large rot in the middle is misclassified as
  cracks ... review this log frame by frame"): reviewed on 35 frames; per cross-section, dense fissure networks with
  the rot they touch become rot, single checks and open shakes stay crack, nothing within 8 mm of the bark changes
  (`annotation/rot_zone.py`, `configs/rulings/rot_zone.json`): 202 cm³ crack → rot.
- **Galleries under a deeper bark line**: the gallery step's reach from the wood grows by the log's inner-bark offset
  (without it the rebuild sent 11 cm³ of DUB_19's cambium galleries back to air).
- **Insect lines over open air** (DUB_16/17/22 lines along the seam where it opens to the outside): a drawn insect line
  over Background takes the air beside the line, as crack lines do (the round-7 pilot's misses).
- **Bark on bare wood the author drew** (DUB_16 #54/#61, DUB_22, DUB_24): 219 cm³ bark → wood, mostly from the
  drawings (the models still see bark there, so the presence gate keeps it elsewhere).
- **Claude's manual review** of the undrawn logs (overviews of every log, the audit's spots): two fixes. DUB_13: the
  cone of the knot the author drew on 27 Oct, followed along the log from the models' knot on every 16th slice
  (10 cm³ wood → knot). DUB_4: an oval cavity under the bark with frass inside is Insect, not Crack. The rest held up:
  DUB_15's knot strips are the author's drawings; DUB_2/35's stripe and the rot vs crack differences there follow
  the conventions.
- **The review of 2026-11-20** (a parallel review of rounds 6-7, fixed before this build, commit a0d9c19): insect lines
  over a narrow gallery take its dim air again, the crack mouths and pockets stay Background where the author drew
  Background, a Crack area keeps the gallery-crack pieces it covers, every gallery piece next to insect counts as
  touching it, and a diagonal crack's length is read along its axis (DUB_36's rot rule).
- **Pins**: the 1,451 pins are 16,398 records; 15,581 (95.0 %) hold. The 227 new drawings hold at 5,312 of their 5,566
  points and areas (crack 1,119/1,119, wood 446/463, bark 412/426, insect 3,333/3,556); 172 hold everywhere. The insect
  misses are points of hand-drawn lines on the wood beside a gallery.

## How the labels were made

- `logs/`: majority vote of two nnU-Net models (Dataset002 and Dataset011, e02_baseline) → per-component decisions
  (1,004 by the author, the rest by a real-vs-spurious filter or the vote) → rot outline level per object (the
  author's choices on all 31 logs, re-predicted without the old rot→crack rule) → crack redraw from the CT → knot
  bands under the bark removed → bark layer (the author approved the line on every log; refined after the pins of
  2026-10-26 and 2026-10-28: the bright outer layer over a dark band, gaps between bark filled, sawn faces bare, bulges
  and single-slice spikes smoothed, the median over ±2 degrees, on DUB_4 where the bark is learned from the author's
  drawings, the stripe's outer edge on DUB_2/29/35/39; after the pins of 2026-11-17: gaps filled and thin bark kept
  only where a presence model pooled over the author's drawings or the nnU-Net models say bark, the line 1.75-4.5 mm
  deeper on DUB_19/23/24/27/28/30/31/34; the author's drawn bark and wood, last) → background and healthy wood
  → air to its defect (small round holes are Insect; dim walls are tissue; closed pockets are a defect; galleries cut
  across are Insect) → crack mouths → small wood pieces in the bark are bark → touching defects decided as one object → galleries and rotten knots take their dark tissue → fissure networks in decayed heartwood are rot
  (DUB_36) → the seam between attached bark and the wood (DUB_16/17/18/21/22/30/40) → Claude's pins, then the author's pins (read without the crack mouths and the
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
| 2026-11-18 procedure vs gold v8 | 0.992 | 0.803 | 0.760 | 0.993 | 0.868 | 0.569 | 0.831 |
| 2026-11-20 procedure vs gold v9 (this release) | 0.988 | 0.803 | 0.760 | 0.944 | 0.868 | 0.568 | 0.822 |

Round 7's rules are per log (seam, DUB_36's rot, the inner-bark offsets) or read the author's drawings, so they do not
run on the gold. Bark falls from 0.993 to 0.944 because gold v9 no longer has bark on the bare stretches of dub_11,
dub_37 and dub_3, while the procedure, run on held-out predictions without drawings, still fills some of them: the
earlier 0.993 was partly the same gap-filling rule agreeing with itself.

Insect gains from the galleries (+0.229): the gold and the procedure now both label the holes at the bark/wood
boundary Insect, so the gain is agreement on a rule, not independent evidence. Against the hand labels (CVAT), which
no rule has touched and whose annotators did not mark those holes, the procedure's insect Dice falls from 0.282 to
0.215 (mean of classes 1-6 0.668): the author's round-6 drawings and the hand labels differ on what a hole at the
cambium is. The bark rulings of round 6 are per log and do not run on the gold.

Bark, crack, void and reconcile labels in `gold/` come from the same procedures as the prediction, so for those the
score partly measures consistency; the author's review on the page is the check of correctness.

## Known points

- Asked of the author (round 7): the seam is Crack on DUB_21/30 and Insect on five dark-band logs, against the round-5
  answer "gaps under lifting bark stay air", which still holds on every other log and for gaps wider than 3 mm. Whether
  that is general, and whether the undrawn dark-band logs (DUB_14/23/36) get the insect seam too, is the author's call.
- DUB_36's rot rule runs on that log only; other logs with cubical rot (DUB_28's voids) keep the 2 mm rule.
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
- Bark thickness: on DUB_19/23/24/27/28/30/31/34 the bark includes the inner bark (one offset per log from the author's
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
