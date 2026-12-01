# Oak-log CT defect labels: release 2026-12-01

Voxel labels for CT scans of oak logs: 31 whole logs labelled without painting (`logs/`) and 21 annotated parts of
5 logs (`gold/`). Built from `wood-defect-seg` branch `review-2` at commit `{SHA}` (the 2026-11-26 release plus round 9:
Claude's review of every log, below; master is unchanged until the author merges).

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

## Conventions (decided by the author, 2026-10-11 to 2026-12-01)

- **Bark** is a layer covering the log. Its inner edge is the first clear grey step under the bark, smooth and parallel
  to the growth rings, and below the furrows. On logs with a dark, dried band under the bark (DUB_14/16/17/18/22/23/36/40)
  the bark is the bright outer layer and the band is wood. A stretch without bark between bark on both sides is a gap in
  the line and gets bark; a flat sawn face has none. Air between two bark plates is bark's, not lifting bark
  (2026-10-26). Air under lifting bark is background. The thin seam
  of air between bark that is still attached and the wood (at most 3 mm across, wood and bark on opposite sides) is
  Insect on DUB_16/17/18/22/40 and Crack on DUB_21/30, as the author drew it there (2026-11-20), in pieces of at least
  5 mm³ (single specks of air where bark and wood touch stay background, 2026-12-01); on the other logs it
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
  rot (cubical rot at an earlier stage); the long checks and the open star shakes stay crack (2026-11-20), and so
  does the star fissure the author drew at z1293 (2026-11-26).
- **Knots** end where their bright core ends. A dead knot's bark rim, where visible, is Knot. Bright bands that
  the models called knot directly under the bark are wood, also beside a knot that crosses them: the knot crosses
  the band at its own width (2026-10-25). Small pieces of knot along the bark (under 50 mm³, or never deeper than
  8 mm under the bark) are noise: wood, and bark inside the bark layer (2026-11-14). Knot outlines the author drew on
  neighbouring frames are one knot: the slices between the frames take the outline interpolated between the drawings,
  on log material only (2026-11-26).
- **Cracks** are the air gap plus about one voxel of margin, redrawn from the CT. The open mouth of a crack at the
  surface is Crack, also across a gap under bark that the crack opens into, over the crack's width (2026-11-08). The pith is not a crack. A thin
  branched network confined to one cross-section is an insect gallery. Furrows in the bark are not cracks.
  Insect damage and crack never touch: a touching pair is one object, Crack when it runs at least 15 mm along the
  log, otherwise Insect (2026-10-25); a crack remnant under 5 mm³ beside a gallery the author pinned is Insect
  (2026-12-01). A section split by a wide crack is one log, and the split is Crack. A small,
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

## Changes since the release of 2026-11-26

Round 9 (2026-12-01): no new drawings. Claude reviewed every log (six cross-sections and two planes along the log per
log, then zoomed crops of everything that looked wrong, an audit of bark coverage per slice and angle, of specks per
class, of the places where both models agree and the label differs, and of dark tissue left as wood), and the author
noted that DUB_18 was missing half of its bark in the middle. 150.5 cm³ of labels changed over the logs (113 cm³ of it on DUB_18); `gold/` is
gold v10, unchanged (none of these steps runs on the gold).

- **Bark of split cross-sections** (DUB_18, the author's note): on 58 slices between z1278 and z1521 a crack through
  the pith splits the section in two. The bark layer was built from the largest piece of each slice, so the other
  half had no bark (its bark was Healthy wood) and the bark ran down the split's face of the half kept. The layer now
  joins a split-off part (at least 5,000 mm², at least 10 mm thick, the pieces the background step already calls log)
  before it is refined, and takes the line the neighbouring unsplit slices have where the part has none.
  The background step used to give a split-off piece's layer bark back its label from before the layer (made for
  the old layer, which called a whole split-off half bark); it now does so only where the layer made most of the piece
  bark, so the new ring stays. DUB_18: 78.3 cm³ wood → bark and 2.6 cm³ knot → bark (the models' knot band under the
  split half's bark) on the split-off halves, z1259-1540; on the split slices the bark ring is now as thick as
  elsewhere (depth under the outline p50/p90/p99 4.6/8.6/10.8 mm, against 4.9/9.0/11.5 mm on z400-1200), and no slice
  has less than 85 % of its outline under bark (16 slices before, 0.55-0.58). DUB_13: 0.5 cm³ wood → bark along the
  surface of its split section, under the author's bark drawing #16. No other log has split sections.
- **Bark along DUB_18's split** (the author's "apply" on the proposal page of 2026-11-30, released here): Bark deeper
  than the bark layer along the split, the band the layer had run down the split's face, is Healthy wood and its crack
  margin Crack (`configs/rulings/bark_split.json`, 15.9 cm³ bark → wood and 3.1 cm³ → crack in the proposal; with the
  layer now built from the whole section, that band is no longer made: the ruling now changes 0.02 cm³, at two crack mouths; 26.5 cm³ bark → wood on the split's faces in all).
- **Seam specks** (DUB_16/17/18/21/22/30/40): the seam rule of round 7 left about 6,500 pieces under 5 mm³ per log
  (DUB_21: 2,600 as Crack): single voxels of air where bark and wood touch. Seam pieces under 5 mm³ stay background
  (insect → background 21.1 cm³ on DUB_16/17/18/22/40, 3.5-5.2 cm³ each; crack → background 2.7 cm³ on DUB_21/30; the seam itself and the author's seam drawings are unchanged). Insect pieces under 5 mm³ per log: DUB_16 6,720 → 630, DUB_17 7,117 → 175, DUB_18 6,560 → 131.
- **After the pins** (all logs): an insect pin acts within its reach along the log, so on part of a crack piece it left
  the rest Crack beside the new Insect (DUB_14: 133 pieces under 5 mm³); such remnants are Insect, and knot or rot
  fragments the pins left are the tissue around them. A voxel a pin set never changes. 0.64 cm³ crack → insect over 12 logs (DUB_14 0.23 cm³: crack pieces under 5 mm³ 133 → 4; DUB_17 115 → 9).
- **Claude's manual edits** (`configs/edits.json`, each with its reason, applied after the pins and never on a voxel a
  pin set; the review page lists them per log with a crop before and after, to keep or undo):
  - DUB_40: a 4.6 cm³ box of Knot in the dried band (z613-670) where the CT shows straight rings and rays: wood.
  - DUB_35: the decayed pocket beside the large knot at the left edge (z700-890), wood with crack specks, is Rot, as the
    same pocket already was from z860 on (11.4 cm³: 6.2 cm³ wood and 5.2 cm³ crack specks → rot).
- **Pins**: 15,754 of the 16,569 records of the 1,473 pins hold (95.1 %; round 8: 15,752). Checked on the released
  labels themselves, voxel by voxel at what each pin is judged on: 18 records of insect and crack lines along the seam
  lost 1-4 voxels of their neighbourhood to the seam's speck floor, and one of them, the last point of DUB_16 #78 at the
  bark's edge (z401), no longer holds; Claude's edits and the clean-up after the pins take nothing from any pin.

Looked at and left as they are: the box shapes in planes along the log (radial cracks lying in the plane), knots added
by the author's pins, dark wood with intact rings (drying from the cut ends, dark earlywood bands), the grey halo
around rot on DUB_36 (the author chose the Core outline), and the short gaps in the bark on DUB_2/21/24/26/27/28/34/36
(knots and branch bulges reaching the surface, a sawn branch face, bare patches between cracks). Two gaps of 10-20
degrees over about 10 slices on DUB_39 (z286-292 and z1027-1037) may be thin bark missed on that stripe log, where the
presence model is not used; they are left for the author's eye.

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
  (DUB_36) → the seam between attached bark and the wood (DUB_16/17/18/21/22/30/40) → bark along an internal split is
  wood (DUB_18) → Claude's pins, then the author's pins, with knot
  areas on neighbouring frames bridged (read without the crack mouths and the
  pockets; both stay where the pins leave air, the pockets not inside the author's wood areas) → Claude's edits
  (`configs/edits.json`, never on a voxel a pin set) → what the pins left (crack remnants beside pinned galleries, knot
  fragments; never a pinned voxel) → label 7. The provenance of each log is in `provenance/<log>/`.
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
| 2026-11-20 procedure vs gold v9 | 0.988 | 0.803 | 0.760 | 0.944 | 0.868 | 0.568 | 0.822 |
| 2026-11-26 procedure vs gold v10 (also this release: round 9 does not change the gold's procedure) | 0.988 | 0.803 | 0.760 | 0.944 | 0.868 | 0.553 | 0.819 |

Rounds 8 and 9 changed how the author's drawings are read and steps that run only on the logs, so the procedure on the
gold is that of 2026-11-20; insect
falls from 0.568 to 0.553 because gold v10 keeps the hand annotators' insect where the insect/crack one-object step of
the procedure makes Crack (mostly dub_37).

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
