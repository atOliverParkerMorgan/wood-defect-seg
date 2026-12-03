# Oak-log CT defect labels: release 2026-12-02

Voxel labels for CT scans of oak logs: 31 whole logs labelled without painting (`logs/`) and 21 annotated parts of
5 logs (`gold/`). Built from `wood-defect-seg` branch `review-2` at commit `{SHA}` (the 2026-12-01 release plus round 10:
the author's six drawings on DUB_36 and the deletion of their #116, Claude's second review of every log, below; master is
unchanged until the author merges).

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

## Conventions (decided by the author, 2026-10-11 to 2026-12-02)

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
  does the star fissure the author drew at z1293 (2026-11-26). The clear air at the edge of DUB_36's rotten core is
  the cavity of the decay: Rot, with its partial-volume rim, within 4 mm of the rot; the decayed pocket where the star
  shakes meet near the second pith (z1313-1353) is Rot, the shakes through it Crack (2026-12-02).
- **Knots** end where their bright core ends. A dead knot's bark rim, where visible, is Knot. Bright bands that
  the models called knot directly under the bark are wood, also beside a knot that crosses them: the knot crosses
  the band at its own width (2026-10-25). Small pieces of knot along the bark (under 50 mm³, or never deeper than
  8 mm under the bark) are noise: wood, and bark inside the bark layer (2026-11-14). Knot outlines the author drew on
  neighbouring frames are one knot: the slices between the frames take the outline interpolated between the drawings,
  on log material only (2026-11-26).
- **Cracks** are the air gap plus about one voxel of margin, redrawn from the CT. The open mouth of a crack at the
  surface is Crack, also across a gap under bark that the crack opens into, over the crack's width (2026-11-08). The pith is not a crack. A thin
  branched network confined to one cross-section is an insect gallery. Furrows in the bark are not cracks.
  A touching pair of insect damage and crack is one object, Crack when it runs at least 15 mm along the
  log, otherwise Insect (2026-10-25), except where the author's own decisions set the class (round 6; see Known
  points: so insect and crack do touch on 14 logs); a crack remnant under 5 mm³ beside a gallery the author pinned is Insect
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
- **Air the models called Healthy wood** is judged like any other air (2026-12-02): a closed hole or a gallery cut
  across, by the tests above, is Insect; air open to the gap under the bark or to a crack, the dim speckle of the
  dried band, a hole walled mostly by bark (a small island in the bark is bark) and air that would join a crack through
  the insect it touches (one object of insect and crack is decided by its length along the log, and a gallery split by
  wood gaps would become a crack as a whole) stay as they are.
- **Background and healthy wood** come from the CT's log geometry. Off the log (air, image corners, the scanner
  support) is background. Log material is never background. Background specks smaller than 1 mm³ inside wood are wood.

## Changes since the release of 2026-12-01

Round 10 (2026-12-02): the author drew six pins on DUB_36 on the draft review page (#140-#144: Rot along the edge of
the rotten core, z537-736, #144 noting "Improve the labelling here"; #145: Rot at z1333, to be double-checked) and asked
for a last run with the balance of crack and rot on DUB_36 right, and a second careful review of every log. Two exact
edits found after the 2026-12-01 release (DUB_39, DUB_35) are in too. 30 logs were built with commit 2c0b105 and DUB_36 with 99b1783, which adds only the pin deletion, DUB_36's two edits
and the second pass of the pocket step after the pins (it runs only on logs with the rot ruling, DUB_36), so the other
logs come out the same with either. 41.9 cm³ of labels changed over the logs;
`gold/` is gold v10, unchanged.

- **DUB_36, the edge of the rotten core** (#140-#144): the strokes lie on clear air (median -929 HU, the log's air
  threshold -628) that the models called Healthy wood, 1-4 mm from the labelled rot: the cavities of the decay, whose
  walls are decayed tissue the models also called wood. The background step made such air Rot only when rot was most
  of its shell. On DUB_36 (its rot ruling) the clear air within 4 mm of rot in the cross-section is now Rot, with its
  one-voxel rim below the air threshold; not air that touches a long crack or is itself a long straight check
  (18.19 cm³, z450-1100). The step runs before the pins, so air beside rot the author's pins painted was out of its
  reach (the pockets beside the ring shake #142 made Rot, z596-622, 0.8-2 mm from it): it runs once more after the
  pins and the edits, for the pins' rot only and never on a voxel a pin set (0.4 cm³ of air and rim). Clear air
  labelled wood within 4 mm of DUB_36's rot: 42,323 voxels on 2026-12-01, 672 now (pockets that touch a crack's gap,
  or lie more than 4 mm from the rot in their own cross-section). The author's earlier Rot clicks read those voxels as the wood they saw (#15 had
  found its voxel "already" Rot and grown nothing, 2.5 cm³ less rot in a first trial). Crack pieces near the rot were
  tried as Rot too and left out: on z1016 that took the check that runs from the cavity into sound wood. The grey halo
  around the rot stays wood, as the author's Core outline. #142's line along the ring shake at the cavity's edge makes
  that crack Rot (a crack along the edge of rot is rot).
- **DUB_36 #145** (z1333, "seems off"): checked on the CT. Where the star shakes meet near the second pith there is a
  decayed pocket: mottled, the rings broken beside the open junction, about 15 mm across over z1290-1350 in the plane
  along the log. A Rot click takes the tissue darker than wood within 10 mm; here that was every dark earlywood band
  within 10 mm (rot in rings, 3.5 cm³) and the shakes' arms near the junction, which the author drew as Crack two
  frames before (#139). #145 is read as the pocket: darkness judged on the tissue's CT smoothed over 1.5 mm (the rings
  average out, the decay stays dark, the air of the cracks left out), tissue only, reached through the rot the
  author's earlier pins made at the junction (in the first run of this round the click, cut off by that rot, took a
  21-voxel piece): 0.72 cm³ wood → rot beside the junction on z1313-1353, the shakes stay Crack. #145 is no longer
  on the review page: it was deleted there after the round's export (2026-12-02, 01:38). It is applied in this
  release until the author says the deletion was meant (the CT shows the decayed pocket; listing the pin in
  `configs/pins_deleted.json` and rebuilding DUB_36 takes it out).
- **Air the models called Healthy wood** (all logs): the air steps judged only air labelled Background; air the models
  called wood became Background only as a cavity over 6 mm thick. Of the 73 closed pieces of such air of 10 mm³ and
  more, about 30 were round holes and oval galleries at the cambium (DUB_14/17/18/22/23/36), the rest speckle of the
  dried band and slivers of the gap under the bark. Closed air labelled wood now takes the small-hole and the
  gallery tests: 9.28 cm³ → insect over 14 logs (most on DUB_17 1.87, DUB_22 1.62, DUB_18 1.41 and DUB_14 1.39 cm³;
  0.15 cm³ of it was Bark, where a hole at the cambium crosses the bark line); about 9 of 10 of 22
  pieces checked by eye are holes or galleries, one a speckle cluster in DUB_16's band. The review of the first run of
  this round found two side effects, fixed before this release: galleries along the log at DUB_17's and DUB_18's
  cambium, split by the models' wood gaps, became one object with a crack-labelled tip and so Crack as a whole (the
  gaps stay wood, the galleries Insect as before); holes in DUB_23's bark became insect before the rule that makes
  small islands in the bark Bark could see them (they stay Bark). The pins read the new insect as the wood the author
  saw: read as Background, a hole under DUB_23 #123's Bark area had stayed Background.
- **Claude's manual edits** (`configs/edits.json`; the review page lists them per log with a crop before and after):
  - DUB_39: the bark under the bright stripe was Healthy wood on z990-994 and z1027-1037 (about 20 mm of the surface,
    bark on both sides and on the slices around): on this stripe log, where the bark is thin, the stripe rule had moved
    the line up to the stripe. The layer outside the stripe, from halfway up its outer edge, is Bark (1.4 cm³).
  - DUB_35: the crack along the edge of the decayed pocket of round 9's edit is Rot (0.2 cm³; a crack along the edge
    of rot is rot), and so are the Healthy wood islands inside the pocket (0.95 cm³, single voxels and small specks just
    outside the edit's CT window that left the pocket riddled with wood: the edit now fills them, as it fills holes).
  - DUB_36: the air of a decay cavity beside the rotten core (z868-897, two pockets, 0.13 cm³) that #116's area had
    made Rot was Healthy wood once #116 was deleted (more than 4 mm from the rot in the cross-section, out of the
    pocket rule's reach): Rot.
  - DUB_19: an end check near the scan start (z57-118) whose air runs as one piece to the surface was Crack only in
    specks: Crack (0.49 cm³).
  The edits of 2026-12-01 (DUB_40's false knot, DUB_35's decayed pocket) stand.
- **DUB_36 #116 deleted** at the author's request (2026-12-02): Rot, four areas and a line drawn on a plane along the
  log through z1055 (2026-11-12). Every export of the pins since 2026-11-14 holds it, so the deletion is a list the pins
  step reads (`configs/pins_deleted.json`); the pin itself is kept in `data/annotation/human_review2/deleted/`.
  Without it, the junction of the star shakes near the second pith (z1200-1490), which its areas had made Rot, is Crack again as #139 asked (6.19 cm³ rot → crack) and the tissue its areas covered is Healthy wood (3.36 cm³ rot → wood, 0.18 cm³ crack → wood); the decay cavity at z868-897 is Rot by a manual edit (below), and #145's pocket is Rot.
- **Pins**: 15,806 of the 16,621 records of the 1,471 pins hold (95.1 %; 2026-12-01, counted the same way: 15,754 of
  16,569 records of 1,466 pins, where its README said 1,473 pins). No record that held on 2026-12-01 fails now. Checked
  on the released labels against 2026-12-01 (`pin_regress.py`, every step included): every voxel a pin is judged on
  keeps the pin's class, except 10 voxels beside three points of DUB_36 #100's Rot line at z897-903. These are grey
  tissue that #116's first area had made Rot; that area took 44,473 voxels around its 9,841 drawn ones. With #116
  deleted they are Healthy wood again (a build that keeps #116 has them Rot), and the line's points still take the
  decayed tissue beside them. One point of #139 inside the shakes' junction takes a smaller piece (692 voxels, was
  2,046) now that #116's rot no longer fills the junction; it holds.

Looked at and left as they are: DUB_29's slit just under the bark at z521-554 (a ring shake, Crack, or the gap under the bark, Background, depending on where the inner bark ends: the author's call); slivers of the gap under the bark that the models called wood (open to the gap, so not closed air); the dim speckle of DUB_16's dried band (the author's wood); galleries along the log at DUB_17's and DUB_18's cambium where the models left wood gaps (the gaps stay wood rather than joining the gallery to a crack tip); a few hundred single voxels at the edges of insect damage on DUB_14 and DUB_22 that the clean-up of specks moved to wood (0.06 and 0.04 cm³); on DUB_36 the grey tissue around the star shakes' junction that #116 had covered (wood, as the halo around the core rot).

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
  across are Insect; closed air the models called wood takes the same hole and gallery tests) → crack mouths → small wood pieces in the bark are bark → touching defects decided as one object → galleries and rotten knots take their dark tissue → fissure networks in decayed heartwood, and the clear air
  at the edge of its rot, are rot (DUB_36) → the seam between attached bark and the wood (DUB_16/17/18/21/22/30/40) → bark along an internal split is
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
| 2026-11-26 procedure vs gold v10 (rounds 9 and 10 not re-scored, see below) | 0.988 | 0.803 | 0.760 | 0.944 | 0.868 | 0.553 | 0.819 |

Rounds 8 and 9 changed how the author's drawings are read and steps that run only on the logs, so the procedure on the
gold is that of 2026-11-20. Round 10's air step for air labelled wood would also run on held-out predictions; it was
checked by eye on the logs and not re-scored (it changes insect only, by a few cm³ per log at most). Insect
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

- Sections of one stem: 18 of the 31 logs (and the gold log dub_1) are sections cut from 7 stems, matched by their end
  faces and checked by eye (2026-11-30, branch `sawmill-layers`, `configs/stems.json`): DUB_18/22/40/36, DUB_14/17,
  DUB_35/2/39, DUB_24/30, DUB_6/26, DUB_10/19 with dub_1, DUB_21/27/34. Sections of one stem share their growth,
  their defects and their condition, so a split that puts some in training and others in testing leaks: hold out
  whole stems.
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
- Insect touching crack (measured 2026-12-03, `scripts/review2/r10/invariants.py` and `ic_contact.py`): on 14 logs
  76,385 crack voxels (18.0 cm³) lie next to Insect, the same as in the release of 2026-12-01. Most are where
  the author's insect keeps stand beside a long crack: DUB_14 5.0 cm³, DUB_17 3.6, DUB_36 1.5, DUB_40 1.2, DUB_22
  0.9, DUB_18 0.8, the logs where the rule spared 21,000-85,000 voxels of the author's decisions. The rest
  comes from a gallery's dark-wood rim, which grows after the pair is decided, and from the seam at the cambium (a quarter
  of all contact lies within 3 mm of bark): DUB_23 2.6 cm³, DUB_16 1.2, DUB_4 0.5, DUB_24 0.4, under 0.2 on
  DUB_13/21/25/30. A model trained on the release sees galleries that open into cracks there; the class at a
  touching pair is the author's where the author decided it.
- Small pieces (measured 2026-12-03, `scripts/review2/r10/inv_why.py`, the same as on 2026-12-01): insect pieces
  under 2 mm³ are the dark cores of pinholes, which the speck clean-up keeps (DUB_4 822, DUB_16 520, about 9 in 10
  no brighter than midway between air and wood). Rot pieces under 5 mm³ remain where the author's pins set them
  (the clean-up never changes a pinned voxel) or where the ignored scan ends cut a piece: DUB_35 208 in one stretch
  of the log (400 voxels, 0.1 cm³), DUB_36 183 (0.1 cm³). Clear air labelled Healthy wood closed in the log lies
  at the cambium, beside bark and galleries (the seam question above), up to 2.4 cm³ on DUB_36; air with only
  tissue around it is about 0.1 cm³ per log. Crack pieces with no voxel of clear air (97 cm³, 1.5 % of all crack) are
  gaps narrower than a voxel: their darkest voxel is below the air threshold on 9 in 10.
- Bark thickness: on DUB_19/23/24/27/28/30/31/34 the bark includes the inner bark (one offset per log from the author's
  drawings); the other logs keep the approved line. A model trained on the release sees two conventions of the
  bark's inner edge until the author draws on the other logs (the page's bark chips say which logs have an offset).
- `provenance/qa_summary.json` flags insect on 20 of the 31 logs and, as before, on the gold files: its
  check (from round 2) counts insect lost and insect added since the previous release (2026-12-01), from anything but
  air or the crack redraw's insect code. This release does both on purpose. Closed air the models called wood takes
  the hole and gallery tests: 9.13 cm³ wood → insect, and 0.15 cm³ bark → insect where a hole at the cambium crosses
  the bark line. The clean-up of specks moves 0.23 cm³ of single voxels at the edges of insect damage to wood, and on
  DUB_17/18 the models' wood gaps in galleries along the log stay wood. No insect became crack.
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
- Insect holes that no pin marks are found by the air steps' tests, also where the models called them wood (round 10);
  holes that are not clear air in their middle (filled with frass) are not.
- The bark layer's refined line of the 2026-10-27 release was not kept on disk (the rebuild overwrote it); that
  release's labels are unchanged and can be rebuilt from commit 007a9aa.

Voxels are about 0.8 × 0.8 mm in-plane and 0.4 mm along the log (0.77 mm on the annotated parts). The
`.seg.nrrd` files open in 3D Slicer with named, coloured segments, and they equal the NIfTI files.
