# Oak-log CT defect labels: release 2026-12-23 (round 13, not yet registered or tagged)

31 whole logs (`logs/`, labels 0-7) and the 21 gold parts (`gold/`, gold v10, unchanged). It replaces 2026-12-18b as the newest
labels. The published dataset v1.0 and every benchmark number stay on 2026-12-02 / gold v10.

Classes: 0 Background, 1 Healthy wood, 2 Knot, 3 Rot, 4 Bark, 5 Crack, 6 Insect damage, 7 Ignore (partial scan).
The conventions are those of the 2026-12-02 README plus round 12's rule (a thin dark line of a few mm along the log is a gallery,
one that runs for centimetres is a crack). No convention changed in this round.

## What changed against 2026-12-18b (`changes.csv`: cm3 per log and class pair)

1. **Disagreements with held-out models.** The 964 largest disagreements between the labels and models that never saw the
   log were judged blind (A/B, sides hidden) from the CT by four AI review sessions. 367 corrections were applied: mostly
   missing bark (DUB_21, 24, 27, 28, 30, 31), bark on bare wood (DUB_15, 16, 28, 30, 39, 40), and knots cut short or drawn too wide.
   A pin or drawing of the author inside a piece always kept the label.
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

## How good the labels are

Precision by the author's blind audit of 2026-11-20 (100 voxels per class): wood 0.98, bark 0.92, knot 0.88, insect 0.86, rot 0.73,
crack 0.69. No human has audited this release. The corrections were checked in images by AI review sessions, which
is weaker evidence than an audit by a wood expert. The labels are not free of errors: crack and rot are still the least
certain classes, some fine cracks and galleries are unlabelled (for example DUB_40 z534-548), and the bark of DUB_4 is patchy.

## Open questions for the author

- The bright stripe under the bark on DUB_2, 29, 35, 39 (and the inner band of DUB_13): all blind reviewers read it as inner bark.
  It stays wood, as ruled on 2026-10-28.
- DUB_24 z235-475 (x 203, y 80): a dark block that may be rot.

Files: `volumes.csv` (cm3 per class and log), `changes.csv`, `release.json` (how it was built), `SHA256SUMS`.
