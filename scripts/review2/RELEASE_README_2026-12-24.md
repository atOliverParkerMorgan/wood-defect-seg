# Oak-log CT defect labels: release 2026-12-24 (round 15, not yet registered or tagged)

31 whole logs (`logs/`, labels 0-7) and the 21 gold parts (`gold/`, gold v10, unchanged). It replaces 2026-12-23b as the newest
labels. The published dataset v1.0 and every benchmark number stay on 2026-12-02 / gold v10.

Classes: 0 Background, 1 Healthy wood, 2 Knot, 3 Rot, 4 Bark, 5 Crack, 6 Insect damage, 7 Ignore (partial scan).
The conventions are those of the 2026-12-02 README plus round 12's rule (a thin dark line of a few mm along the log is a gallery,
one that runs for centimetres is a crack). No convention changed in this round.

## What changed against 2026-12-23b (`changes.csv`: cm3 per log and class pair)

1. **Bright stripe on DUB_2, 29, 35 and 39.** The bright layer under the bark is Wood (the author's ruling of 2026-10-28), but large parts were still
   labelled Bark, also on faces without any bark. They are Wood now.
2. **The author's bark line.** Rounds 12 to 14 had moved the bark edge away from about 4,000 points the author had drawn, mostly near the scan ends,
   where the CT agrees with the author. The line is back on the drawn slices and fades into the neighbouring slices without a step.
3. **False bark on bare faces**: DUB_23 (z 85-388, a face the author had outlined as Wood), DUB_16 (z 1290-1465), DUB_13 (z 222-345),
   behind the saw notches of DUB_21 and DUB_34, on DUB_24 and 28, and on DUB_30 (also the wood face under the lifting bark, z 1284-1407).
4. **Gaps in the bark** of up to 24 slices are closed on all logs (4591 places, 623 cm3), where bark lies at the same place before and after the gap and the CT does not
   show wood. Short blocks of bark inside the wood that are as grey as the wood are Wood. Flakes of bark on
   DUB_36 and other logs that were Background for a few slices are Bark. DUB_21's bark at z 202-238 no longer stops flat.
5. **Galleries across the grain** that were still Crack are Insect on the beetle logs (about 45 cm3; DUB_14, 17, 18, 22, 36, 40).
   A beetle chamber on DUB_23 (z 1440-1511, the larva is visible) is Insect again; it had become Rot.
6. **Crack mouths** no longer switch between Crack and Background every few slices. Large knots no longer end in a flat plane.
7. **DUB_8, slices 695-722** are Ignore: the scan jumps by 2-3 voxels there, like the ends of DUB_6, 9 and 10.
8. The frame-to-frame smoothing of round 12 ran last.

The check for flat faces (a class that starts or ends over a large area between two slices while the CT does not change) lists 1,869 places on the 31 logs
(2,031 in 2026-12-23b): bark 159 (299 before), knot 163, crack 170, rot 69, insect 1,308. A listed face is not always an error: galleries across the grain start and end
like this, and they make up most of the insect faces.

## How good the labels are

Precision by the author's blind audit of 2026-11-20 (100 voxels per class): wood 0.98, bark 0.92, knot 0.88, insect 0.86, rot 0.73,
crack 0.69. No human has audited this release. The corrections of rounds 12 to 15 were checked in images by AI sessions, which is weaker
evidence than an audit by a wood expert, and round 15 had to undo some of what rounds 12 to 14 did. The labels are not free of errors: crack and rot are
still the least certain classes, some fine cracks and galleries are surely still unlabelled, and the bark of DUB_4 is patchy.

## Open questions for the author

- **The seam under the bark.** The author drew it as Insect on DUB_21, 23, 24, 28 and 34 (one to four slices each). The labels say Crack on DUB_21 and 24 and
  Bark or Background on DUB_23, 28 and 34, so that the seam has one class along the log. Which class should it have?
- **The dark heart of a big dead limb** is Knot on DUB_28 (261,176, z 1187-1250) and Wood on DUB_24 (230,90, z 230-500). One rule for both?
- **The bright inner layer on DUB_13.** It is Wood on most of the log and Bark at z 62-180 (angle 85-130 degrees), where it has lifted off the wood together
  with the bark. In the CT it is the same layer, between the last growth ring and the dark outer bark.
- DUB_2 z 1370-1392: the author's points put Bark on the bright stripe that is Wood elsewhere. The points were kept.
- DUB_13 z 1511-1533 (x 53, y 311): the author drew a Knot around a lump that looks like bark.
- DUB_40 z 1470-1488 and DUB_28 z 1188-1205 (x 265, y 95): box-shaped knots drawn by the author.

Files: `volumes.csv` (cm3 per class and log), `changes.csv`, `release.json` (how it was built), `SHA256SUMS`.
