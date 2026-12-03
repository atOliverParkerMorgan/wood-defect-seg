# Review 2, round 6: the user's 271 drawings of 15-17 November

The user's request (2026-11-17): "I again added a lot of labels ... they are not perfect, made by hand. Implement and
improve the labels based on them. Retrain models, relabel. Try to fix the issues systematically; if not possible, fix
them manually. Review difficult cases, find mistakes, debate, improve, review, push back if needed."

## The drawings

271 new pins on the page showing release 2026-11-14 (DmXb v14), on 11 logs: DUB_23 110, DUB_25 38, DUB_26 36, DUB_28 35,
DUB_35 13, DUB_24 10, DUB_30 9 (7 on planes along the log), DUB_27 8, DUB_31 6, DUB_34 4, DUB_29 2. One earlier pin was
edited (DUB_24 #2, Crack -> Insect). Raw dump `data/annotation/human_review2/raw_2026-11-17`, targets
`pins_2026-11-17.json`. Classes asked: Healthy wood 93, Insect 86, Bark 74, Rot 9, Knot 4, Background 3, Crack 2.

Read as ideas (crops of every pin, `scripts/review2/round6_probe.py`):

1. **The bark is too thin** (DUB_23/24/27/28/31/34, about 40 bark areas along the boundary): the user's bark ends a
   few millimetres under the line.
2. **Bark on bare wood** (DUB_25/26/30, DUB_28's flat face): wood areas over a thin band of bark (4-9 mm) where the
   rays run to the surface. DUB_30's drawings are on planes along the log, 11.25 degrees apart; the user: "this wasn't
   completely selected due to [the plane] step ... fix the segmentation based on the other context".
3. **Galleries at the bark/wood boundary** (DUB_23 mostly, 280 drawn holes): small holes 2-8 mm across at the inner
   edge of the bark or just under it, labelled Background (some Crack). Oak's bark and wood borers (buprestid and
   longhorn larvae) feed in the inner bark and the outer sapwood.
4. **Insect tunnels labelled crack** (DUB_24 #13/15/16 along the boundary, DUB_25 radial lines from the surface).
5. **A decayed knot core** (DUB_35 #24-#28): the dark middle of a knot, labelled Healthy wood with crack speckle, is rot.

## Calibration (cluster job outputs in ~/rv8/probe_*.txt)

- Idea 1, on the drawn columns (polar frame of `bark.refine`): drawn bottom minus the line, median +2.3 to +4.5 mm on
  the six logs, steady along each log (per stretch of 70 slices mostly +2 to +5). Held out by stretch, one offset per
  log brings the line within 1.5 mm of the drawn bottom on 35-59 % of the columns (13-29 % before; median error 1.25-2.5
  mm, 2.5-4.5 before). A line at a fixed fraction of the way from the bark's grey to the wood's does worse on every log
  (and no better than the line on DUB_23). Ruling `deeper_mm` per log.
- Idea 2: in the drawn slices the layer has bark in 84-95 % of the user's wood-to-surface columns (4-9 mm thick). The
  cross-section drawings reach half the frame spacing each way, so on DUB_25/26 they cover the log along its length
  where drawn. DUB_30's plane drawings cover 3 mm beside each plane: the sector between neighbouring planes with wood on
  the same slice is wood too (`pins._between_planes`).
- Idea 3: the drawn holes are not separate air components: on DUB_23 they join the gap under the bark and the furrows'
  air into networks of hundreds of cm3 that step 1 calls 'under the bark' (Background), or are pockets with a shell of
  20-50 % bark, which step 4 also leaves. Per cross-section they are small enclosed holes. Voids step 5 (`galleries`).
- Idea 4: DUB_25's 'crack' under the insect lines is grey (-415 to -460, not air), radial from the surface over 10-30 mm
  along the log; no CT measure separates it from a hairline check here. Left to the pins (local).
- Idea 5 (`knotcore` probe): the drawn cores do not lie in holes of the knot (its ring is open in the cross-section);
  the five drawings cover the knot's length (each reaches half the frame spacing). Left to the pins (local).

## Rules (each with tests; the user can overturn any)

1. `configs/rulings/bark.json` `deeper_mm` (DUB_23 3.0, DUB_24 3.25, DUB_27 2.5, DUB_28 2.25, DUB_31 4.5, DUB_34 3.25):
   `bark.refine.refine_slice` moves the line that far down where there is bark, after every other step and before the
   drawings. Applied to these logs only: earlier rounds said the opposite on the dark-band and stripe logs.
2. `pins._between_planes`: wood areas on neighbouring planes (at most 12 degrees apart, same side of the axis, same
   slice) cover the sector between them over the depths both drew (DUB_30).
3. `voids.galleries` (step 5): per cross-section, an enclosed hole of Background at least 3 mm2 large and at most 10 mm long,
   with 2 voxels of clear air, within 2 mm of Healthy wood (4 mm before the pilot), 2.5-20 mm under the surface -> Insect; a 3-D crack piece
   whose cross-sections are cavities (median: at most 10 mm long, at least 2 mm wide, elongation under 4), within 20 mm
   of the surface, not a sheet and not in the bark -> Insect. Dry run on the 31 logs of release 2026-11-14 (before
   the 3 mm2 / 2.5 mm / bark limits): +488 cm3 from Background and +19 from Crack (insect was 446 cm3); DUB_23 +64,
   134 of the 217 drawn hole pieces covered; DUB_16 +64, DUB_17 +42, DUB_36 +40, DUB_40/22/18/14 +33-34, DUB_19 +19.
   Crops of samples (DUB_19/10/16/23): holes like the drawn ones at the bark/wood boundary on logs the user never
   marked; specks and slits in the outer bark and model crack bits in the bark were the misses, now excluded.

## Not done (left to the pins, local)

- DUB_25's radial grey lines and DUB_24's long tangential tunnel (#13/15/16) drawn as insect: shaped like checks and
  shakes, no measure separates them.
- Long lines along the cambium drawn as insect on DUB_23 (#127, #148, #153): the gap under lifting bark stays
  Background by the user's round-5 answer ("pockets yes, gap no"); the drawn ones are Insect where drawn.
- DUB_35's decayed knot cores (#24-#28) and the stripe still Knot beside one knot (#22, #31).

## After the pilot (job 17769, 11 drawn logs + DUB_19/16/10)

Every earlier pin record held as before on all 14 logs. Fixes from the pilot's misses (each with a test):

- A Crack pin keeps a cavity `voids.galleries` made Insect (DUB_24 #1, a crack pin of 2026-10-26): the gallery step
  marks the crack pieces it converts, the pins read them as Crack, and a piece with a Crack pin's point stays Crack.
- An insect line along a faint tunnel takes the voxels beside its points darker than the tissue by DARK_CRACK
  (DUB_25 #3/#8/#9/#11, DUB_24 #11-#16: tunnels a quarter of the way from wood to air; 60 points did not hold).
- Galleries within 2 mm of the wood (4 mm before): 97 % of the area of DUB_23's drawn holes touches the wood; the
  samples on DUB_25/26 at 2-4 mm were pockets inside bark plates.

Left as they are (reported to the user): 81 points of DUB_23's insect lines lie on air open to the outside (long
gaps along the cambium, #127 #148 #153: the gap under lifting bark stays Background by the round-5 answer); 20 points
of DUB_35's rot lines lie on the bright knot ring around the decayed core (the core inside takes).

## The audit of every log (scripts/review2/audit_logs.py on release 2026-11-14)

Per log: class volumes, speckle per class, flicker along the log, bark presence and thickness by angle, defects in
implausible places, and blobs where both models agree and the label differs. Findings and what was done:

1. **Bark on bare wood on logs the user never drew on** (DUB_9, DUB_20, DUB_8): a pooled presence model (the drawn
   columns of DUB_4/16/13/36/25/26) flagged stretches; crops showed a 2-3 mm band over smooth bare wood with rings to
   the surface, where both models say no bark. The gap step (up to 90 degrees between bark, round 2) had filled them
   (DUB_20: 199k columns, 10 %). `bark.refine` now fills a gap column only where the pooled model says bark and clears
   bark at most 6 mm thick where it says none (p < 0.2) over 10 degrees; not on the stripe logs (the model scores
   0.38/0.69 held out there) nor DUB_4 (learned). Checks: held out by log 0.84-0.96 on the non-stripe logs; 92/90 %
   of DUB_25/26's drawn bare columns; 93 % of the user's 134 bark clicks of rounds 1-2 (5 % under p 0.2).
   `configs/rulings/presence_pooled.json`.
2. **The user's insect keeps overruled** (DUB_14 35 cm3, DUB_17 22 cm3 where both models say insect and the label
   says crack): the open point of 2026-10-29 (153 insect keeps made Crack by the insect/crack rule, 18 crack
   relabels made Insect). The author's decision on an object outranks the general rule: `apply.written_as` gives
   the voxels their decisions wrote and `reconcile.unify_insect_crack` leaves them.
3. **Speckle**: 6,436 knot pieces under 5 mm3 (88 % of DUB_2's knot pieces), 431 rot, 3,447 insect. Reconcile step 7
   (`tissue_specks`): knot and rot under 5 mm3 and insect tissue under 2 mm3 take the tissue around them.
4. Seen and left: crack where both models say crack and the label does not (the crack redraw keeps the air gap and a
   voxel; crack in rot is rot); knot where both models say knot and the label says wood (the stripe and the bands
   under the bark, by the knot rulings); rot far from knots on DUB_36 (its decay, reviewed by the user); insect deeper
   than 60 mm on DUB_17/22/40 (heartwood borers); bark presence flicker along the log on DUB_30 (the step jump, now
   drawn) and DUB_16/20 (the gap gate changes DUB_20).

## The bark's inner edge across logs (a question for the author)

`round6_probe.py rampall` on the 2026-11-14 lines: the 13 plain logs (DUB_6/8/9/10/12/13/15/19/20/21/25/26/30) sit on
the bark-to-wood grey ramp where the six drawn-deeper logs did (F about 0.6), so the same inner bark may lie under
their line. But the hand annotators of the gold (`round6_gold_bark.py`, per bark column: the CVAT bark's bottom minus
the gold's refined line) end the bark at the line or above it on four of five gold logs (median dub_1 -0.25 mm, dub_3
-1.25, dub_37 -1.0 to -2.25, dub_5 -2.25 to +0.5) and deeper only on dub_11 (+0.5 to +5.25). The offset therefore
stays on the six logs the author drew deeper; whether the inner bark is bark on every log (and in the gold) is the
author's convention to set.
