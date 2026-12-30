# Oak-log CT defect labels: release 2026-12-23b (rounds 13 and 14, not yet registered or tagged)

31 whole logs (`logs/`, labels 0-7) and the 21 gold parts (`gold/`, gold v10, unchanged). It replaces 2026-12-18b and 2026-12-23 as the newest
labels. The published dataset v1.0 and every benchmark number stay on 2026-12-02 / gold v10.

Classes: 0 Background, 1 Healthy wood, 2 Knot, 3 Rot, 4 Bark, 5 Crack, 6 Insect damage, 7 Ignore (partial scan).
The conventions are those of the 2026-12-02 README plus round 12's rule (a thin dark line of a few mm along the log is a gallery,
one that runs for centimetres is a crack). No convention changed in this round.

## What changed against 2026-12-18b (`changes.csv`: cm3 per log and class pair)

1. **Disagreements with held-out models.** The 964 largest disagreements between the labels and models that never saw the
   log were judged blind (A/B, sides hidden) from the CT by four AI review sessions. 367 corrections were applied: mostly
   missing bark (DUB_21, 24, 27, 28, 30, 31), bark on bare wood (DUB_15, 16, 28, 30, 39, 40), and knots cut short or drawn too wide.
   A pin or drawing of the author inside a piece kept the label, except in the places listed under 2026-12-23b below.
2. **Steps along the log.** Classes that ended flat across the log where the CT goes on: knots cut by a plane, blocks of
   too deep or too shallow bark (mostly in the last slices before the scan end), tunnels that changed class half way.
3. **One class per cavity.** No change of this round switches only a part of a cavity.
4. **DUB_28**: the dead branch stub is Knot. **DUB_6**: slices 0-38 are Ignore (the section shifts at slice 38).
5. **Closing pass.** Places decided by eye (DUB_23: false bark at the end of the log, one gallery that was half Rot; DUB_36: false bark near
   the end, Rot drawn on open air), 37 short tunnels on the beetle logs from Crack to Insect, and the remaining flat bark faces.
6. The frame-to-frame smoothing of round 12 ran last.

The check for flat faces (a class that starts or ends over a large area between two slices while the CT does not change) listed
2,802 before this round and 2,036 after it: bark 921 to 299, knot 218 to 177, crack 317 to 275, rot 88 to 74, insect 1,258 to 1,211.
Not every listed face is an error. The nine largest insect faces were viewed, and all are real galleries that run across the grain.

## What 2026-12-23b adds to 2026-12-23

Nine logs changed, 22 are identical. First, places the reviewers had noted and nobody had fixed, corrected from the CT and viewed before and after:

- **DUB_12, z 985-1405**: the healed lobes beside the long cleft are Wood (author's pin 9 of 2026-10-26 says so; it had only been applied
  around the pin), and the whole cleft is Insect (pins 10 and 11).
- **DUB_40**: one gallery that was half Rot (z 410-428) is Insect, the sliver of Knot beside it is Wood; the galleries under the bark at
  z 516-592 are filled to their walls; two fine radial cracks at the start of the log are labelled.
- **DUB_10**: five fine radial cracks in the last 35 slices, labelled only in part before. **DUB_8**: the crack in the big knot is followed to its end.

Second, **drawings of the author that rounds 12 and 13 had overwritten**, found by checking all 226,816 points the author ever pinned or drew.
Given back where the CT agrees with the author:

- **DUB_13**: the dark corner is Rot again (it had become Bark), now followed along the log, z 428-569. **DUB_35**: the grey pocket in the knot is one
  body of Rot, z 600-775 (it had been broken into fragments). **DUB_28**: fine cracks that an automatic rule had turned into Insect.
  **DUB_27, DUB_15**: pieces cut out of drawn knots.

Not given back, see the open questions: the seam under the bark, and a few places where the later label is the consistent one.

## How good the labels are

Precision by the author's blind audit of 2026-11-20 (100 voxels per class): wood 0.98, bark 0.92, knot 0.88, insect 0.86, rot 0.73,
crack 0.69. No human has audited this release. The corrections were checked in images by AI review sessions, which
is weaker evidence than an audit by a wood expert. The labels are not free of errors: crack and rot are still the least
certain classes, some fine cracks and galleries are surely still unlabelled, and the bark of DUB_4 is patchy. A bright foreign
body in the bark of DUB_40 (z 1456-1482) is labelled Bark, since the classes have no better place for it.

## Open questions for the author

- The bright stripe under the bark on DUB_2, 29, 35, 39 (and the inner band of DUB_13): all blind reviewers read it as inner bark.
  It stays wood, as ruled on 2026-10-28.
- **The seam under the bark.** The author drew it as Insect on DUB_21, 24, 28 and 34 (one to four slices each). The labels say Crack on DUB_21 and 24, Bark or
  Background on DUB_28 and 34, so that the seam has one class along the log. Which class should it have on each of them?
- DUB_13 z1511-1533 (x 53, y 311): the author drew a Knot around a lump outside the seam; round 12 made it Bark.
- DUB_24 z235-475 (x 203, y 80): a dark block that may be rot.

Files: `volumes.csv` (cm3 per class and log), `changes.csv`, `release.json` (how it was built), `SHA256SUMS`.
