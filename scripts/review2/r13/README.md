# Round 13 tools (2026-12-23): find label errors with held-out models, make the labels consistent along the log

Two questions were asked of release 2026-12-18b. Where do models that never saw a log disagree with its labels, and who is
right? And where does a label change from one slice to the next while the CT does not?

| Step | Script | What it does |
|---|---|---|
| 1 | `audit13.py`, `summary13.py` | largest disagreements between the labels and out-of-fold predictions, per log |
| 2 | `blind13.py`, `score13.py` | A/B tiles without naming the sides (964 items), the verdicts scored against the key |
| 3 | `apply13.py`, `verdict13.py` | verdicts become voxel edits; the author's pins, the logs' conventions and low confidence keep the label |
| 4 | `faces13.py`, `steps_view.py` | flat faces: a class that ends straight across the log over a large area |
| 5 | `fix13.py` | those faces solved from the CT: knot, bark edge, one void one class, slivers (the docstring has the rules) |
| 6 | `whole13.py` | a change inside a cavity covers the whole cavity or is taken back |
| 7 | `final13.sh` | merge, step 6, the round-12 flicker pass (always last), `faces13.py` again |
| 8 | `last13.py`, `final2.sh` | places decided by eye, tunnels labelled Crack on the beetle logs, the bark/wood faces still listed; flicker again |
| 9 | `add_edits13.py`, `rebuild13.sh`, `tests13.sh` | edits registered as `c13-<log>-<kind>`; every log rebuilt from its base and compared voxel by voxel; the whole test suite on one node |
| 10 | `release13.py`, `nrrd13.sh` | the release folder; the Slicer files of its labels |

Helpers: `one13.sh` repeats step 8 for one log, `look13.sh` draws before/after views of chosen places (`ITEMS="DUB_14:524:438:322 ..."`).

`fixview.py`, `pick13.py` and `view13.sh` draw the largest changes of a step, before and after (47 views in about a minute on
`amd`). `cuts13.py` lists changes that cut a void. `furrow13.py` lists defect labels on open air. `stub28.py` is the dead branch of
DUB_28 (Knot).

## What the blind comparison found

964 items, the largest disagreements and not a random sample, judged from images by four AI review sessions:
the model's side 519, the label's side 309, either 98, neither 38. By pair (label>model, model/label wins): wood>bark
81/16, bark>wood 38/6, wood>knot 98/26, knot>wood 89/125, insect>background 37/15, crack>background 26/4,
crack>insect 31/0, insect>crack 9/31, knot>bark 22/5, rot>wood 5/12, rot>crack 11/1. 367 items were applied.

## What went wrong on the way (read before writing another automatic fix)

Each version of `fix13.py` looked right by its numbers and wrong in the images. View the largest changes of every step on
every log before a release.

- A random walker at a knot's flat face deleted real knots until each changed piece had to look like its new class in the CT.
- Copying the neighbour slice's bark depth was wrong as often as right. Comparing the CT of the disputed band with bark and wood
  failed on the logs with a dried dark band (14, 16, 17, 18, 22, 23, 36, 40): the band is darker than both, and it is wood.
- What works for the bark edge: the short block is the error. A block or notch of at most 60 slices takes the depth around it, and
  the CT decides only between two long stretches. Bark is never stripped to the surface.
- "One void, one class" turned round stretches of large rot voids into insect galleries. It is now accepted only if the
  number of class jumps along the log falls by at least 40 %.
- Smoothing every jump of the bark edge (`last13.py`, first version) moved the natural texture of the bark: 250,000 voxels
  on DUB_8, where the audit lists a handful of faces. It now works only at the faces the audit lists.
- A flat face is not always an error. Of the 1,211 insect faces left, the largest nine were viewed: all are galleries that run
  across the grain, a few slices thick, and right.
- A verdict on a piece of a cavity is a verdict on the cavity. About 75 verdict pieces had switched part of one (`whole13.py`).

## Left to the author

- The bark's inner edge on DUB_2, 29, 35 and 39 (the bright stripe, 1.2-1.5 L each) and DUB_13 (0.8 L): every reviewer read it as
  inner bark. The author ruled it wood on 2026-10-28, and it stays wood.
- DUB_24 dark block z235-475 (x 203, y 80): possibly rot, low confidence, not changed.
- 79 verdicts were not applied because a pin of the author lies in the piece (`verdict_edits/log.json`).

## Result

Release `final_labels_2026-12-23`: 117 edits on 31 logs, every log rebuilt from its base and identical to the reviewed state. Flat
faces 2,802 -> 2,036 (bark 921 -> 299). DUB_6 slices 0-38 became Ignore; without them 1.65 L of 1,159 L changed. The 21 largest
bark changes on eight logs were viewed before/after in the finished release: all right.

## Wide open clefts

`furrow13.py` lists defect labels on air that is open to the outside. DUB_13 (168 cm3), DUB_18 (107 cm3), DUB_4 (44 cm3), DUB_36 (32 cm3 crack, 25 cm3
rot) hold most of it: wide splits that reach the bark. They are left as they are, since a check that opens at the surface is a crack by the conventions.
