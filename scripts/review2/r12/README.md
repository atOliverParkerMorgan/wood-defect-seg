# Round 12 tools (2026-12-17): inspect, fix and check the labels

Round 12 changes the release labels with **final-stage voxel edits**. Each edit is an entry in
`configs/edits.json` (`"op": "voxels", "stage": "final"`) with an npz of `x, y, z, to, was` in `configs/edits/`.
The build applies them after the pins and before the Slicer edits. A voxel changes only while it still has its
`was` class; otherwise it is counted as stale, so an edit never overwrites a later change silently.

## Where things are

| What | Cluster | Laptop |
|---|---|---|
| tools (this folder) | `~/rv15/r12/` (copies) | `~/wood-defect-seg-d36/scripts/review2/r12/` |
| worktree code + edits shipped for the jobs | `~/rv15/code/` (`src/`, `configs/edits.json`, `configs/edits/`, `configs/rulings/`) | the worktree |
| base labels | build `cases/<c>/final/<c>.nii.gz`; `~/rv15/r12lab/` for DUB_35/36 | `data/annotation/r12/labels/` (round 11) |
| **current state** (base + all final edits) | `~/rv15/after/<c>.nii.gz` (+ `_edits.json`: voxels and stale per edit) | `data/annotation/r12/after/` |
| CT | `meta.json["ct"]` | `data/annotation/r12/npy/<c>_ct.npy` (memory-mapped), `data/release_ct/` |
| job outputs | `~/rv15/<tool>/` | `data/annotation/r12/<tool>/` |

Ship code and edits to the cluster before a job that reads them:
`tar czf code.tgz src configs/edits.json configs/edits configs/rulings` in the worktree, then unpack it in `~/rv15/code`.
Every array job runs one log per task: `sbatch --array=0-30%10 rv15_<tool>.sh` (the logs in sorted order). A job
with `CASES="DUB_16 DUB_4"` runs those logs only (`--array=0-1`). The jobs read `~/rv15/after/<c>.nii.gz` when it
exists. Rebuild it (`rv15_after.sh`) after any change to the edits.

## Looking (laptop, `look.py`; one CT at a time, 15 GB RAM)

```
P=/tmp/claude-1000/s/268675288546/scratchpad/venv/bin/python   # any python with nibabel, scipy, matplotlib
B=data/annotation/r12/labels/DUB_16.nii.gz $P look.py xs DUB_16 808 50:170,170:420   # CT | now | round 11
$P look.py polar DUB_16 680:1000 105:175 40       # rim unrolled: depth 0-35 mm x angle, every 40 slices
$P look.py long DUB_16 x 120 700:1000             # plane along the log
$P look.py stack DUB_16 834 70 210 30 9 2         # 9 slices around z834, every 2
```

The polar view is the best view for the bark and for the seam. Bark is the grey layer above the dark seam, and bare
wood has its rays running up to the surface. Angles are polar.py's (X = cx + cos θ R), so the lower left of a section
is about 90-180°.

Cluster renders: `secs.py` (whole sections, `rv15_secs.sh` with a `CASE z,z` list), `audit.py` (slice steps per
class and rim strips per log, `rv15_audit.sh`), `overview.py` (core planes and shell maps: bark depth, CT minimum and
defects over angle × z, `ov/`), `bark_steps.py` (z-steps in the bark-depth maps) and `bark_blocks.py` (renders
them).

Checks of the current state (read only): `sanity.py` (`rv15_sanity.sh`) lists bark islands that do not reach the
surface, unlabelled air voids in the wood (≥ 8 mm³) and knot/rot specks, with crops (`~/rv15/sanity`).
`presence_steps.py` finds straight z-edges of bark presence in the shell maps (`ova/`, from `rv15_ova.sh`).
`review_pack.py CASE` (laptop) renders a log for an image review: the rim unrolled at 16 slices, 4 sections
(`data/annotation/r12/rev2/CASE/`); the brief for review agents is `data/annotation/r12/rev2/BRIEF.md`.

## Fixing

| Tool | What it fixes | Input |
|---|---|---|
| `local_fix.py` (`rv15_local.sh`) | a box: relabel a class, air → class, fill a hull, fill holes, close and fill (`close_fill`), pieces touching a class take it (`touch_to`), scan ends → 7 | `local_ops.json` |
| `bark_region.py` (`rv15_bregion.sh`) | bark in an angle × slice region: depth from the reference around it, presence from its CT profile (nearest centroid of the reference columns) | `bark_regions.json` |
| `crack_short.py` (`rv15_cshort.sh`) | crack pieces ≤ 6 mm long along the log and ≤ 0.15 cm³, with no long crack near: Insect (tunnels), or Rot when rot surrounds them. Checks in knots, straight checks and the seam on DUB_21/30 stay Crack | the current state |
| `seam.py` (`rv15_seam.sh`, `CASES=...`) | the seam logs: clear air in the bark (or enclosed background) within 4 mm of the bark's inner edge, voids at most 3 mm across, pieces ≥ 5 mm³ → the log's seam class (Crack DUB_21/30, Insect DUB_16/17/18/22/40) | the current state |
| `data/annotation/r12/tools/cambium_holes.py` (laptop) | thick enclosed galleries at the cambium left as background/wood → Insect | the r12 labels |
| `flicker.py` (`rv15_flicker.sh`) | 1-slice runs of any class, 2-slice runs of bark/wood, take the neighbours' class. The outline against air is not smoothed. Air in gaps of ≤ 6 slices between Crack (or Insect) on both sides takes that class | the current state |
| `islands.py` (`rv15_islands.sh`) | Bark pieces enclosed in the log (≤ 300 mm³) take the tissue around them; Knot/Rot specks < 3 mm³ take their neighbours' class | the current state |
| `kgap.py` (`rv15_kgap.sh`) | Knot/Rot: up to 8 slices of Wood between two runs in one column (CT within 150 HU), in-plane Wood holes ≤ 40 px | the current state |
| `tubes.py` (`rv15_tubes.sh`) | round tunnels along the log (≥ 12 slices, compact 2-40 mm² cross-section, open) labelled Crack/Rot → Insect; not in rot or knots | the current state |
| `seam3.py` (`rv15_seam3.sh`, `CASES=...`) | the faint seam on the Insect-seam logs: per angle the CT valley at the bark edge, ≥ 150 HU darker than both sides, runs ≥ 3° | the current state |
| `rot2mm.py` (`rv15_rot2mm.sh`) | Crack within 2 mm in plane of Rot → Rot; small Crack pieces mostly enclosed by Rot → Rot; DUB_36: thin Rot on a crack line outside the core → Crack | the current state |
| `local_fix.py` polar ops | any op restricted to `"z"` + `"a"` (degrees, polar.py) + `"d"` (mm under the outline); `to_neighbours`; `shallow` (seam-crack pieces against the bark, tangential, ≤ dmax mm → Background) | `rev2_ops.json`, `rev3_ops.json` (`rv15_rev2.sh`, `rv15_rev3.sh`) |
| `bark_region.py` `clear` | no bark in the region; `depth_mm` fixes the target depth | `rev2_regions.json` |
| `pinholes.py` (laptop or cluster) | ambrosia-beetle galleries labelled Crack: per 3-D crack piece the thickness along the log of each column it covers (median ≤ 6 slices, 90th percentile ≤ 12, span ≤ 80, ≥ 100 voxels, not at scan ends, ≤ 30 % rot shell) → Insect; on DUB_21/30 pieces within 4 voxels of bark stay Crack (seam) | `r12/after` |
| `local_fix.py` `shallow` + `"line_only": t` | only thin lines along the rim (thickness ≤ t px, ≥ 8 px long): the seam; compact gallery blobs are kept | `pass3b_ops.json` |
| `knotgap36.py` (laptop) | DUB_36: Wood between Knot runs of a column (≤ 45 slices, z880-950, CT ≥ knot median − 200) → Knot | `r12/after` |
| review pass 3 | `pass3_ops.json`, `pass3_regions.json` (`rv15_pass3.sh`), `pass3b_ops.json` (`rv15_pass3b.sh`); images `review_pack.py` with `REV=pass3 SHIFT=1` (new slices, `long.png` off-centre planes along the log), brief `data/annotation/r12/pass3/BRIEF.md` | |
| review pass 4 (final double check) | images `review_pack.py` with `REV=pass4 SHIFT=0.25 SIDE=-1` (rim slices a quarter step from passes 2/3, along-log planes on the other side), shell maps `rv15_ova4.sh`, brief `data/annotation/r12/pass4/BRIEF.md`; fixes: `tubes.py` with `CLASSES=3,5` (`rv15_tubes2.sh`: a tunnel joined to seam galleries), `pass4_ops.json` (`rv15_pass4.sh`), `pass4b_ops.json` (`rv15_pass4b.sh`, DUB_15 knot hull), DUB_14 gallery piece; edits `c12-<log>-pass4` | `review_pack.py` SHIFT takes a fraction, SIDE=-1 |
| `pinlook.py DIR CASE z,.. [crop]` (laptop) | a tool's picked voxels in yellow on CT \| labels | |

Each tool writes `<c>.npz` (`x, y, z, to, was`), `<c>.json` and images. To make an output an edit, copy the npz to
`configs/edits/<c>_r12_<name>.npz` and add one line to `configs/edits.json`:
`{"id": "c12-<c>-<name>", "case": "<c>", "op": "voxels", "stage": "final", "file": "edits/<c>_r12_<name>.npz",
"to": "per voxel", "asked": "...", "why": "..."}`. Keep the order: local and region fixes, then the rules on the current state
(`tunnels`, `camb`, `seam`, then `flicker`, which always comes last and is recomputed after any other change).

`add_edits.py KIND DIR[,DIR2] WHY [ASKED]` does the copy and the entry for every log in DIR (several dirs are merged per
log). Order since review pass 2: ... `flicker`, `islands`, `kgap`, `seam3`, `tubes`, `rev2`, `rot2mm`, `rev3`, `flicker2`, `pinholes`, `pass3`
(the flicker pass again, last). Review pass 2: `review_pack.py` images + `rev2/BRIEF.md` for image reviewers; every
finding checked with `look.py` before a fix (findings in `data/annotation/r12/rev2/findings_*.jsonl`).

Dry run on the laptop (counts per edit, stale voxels): `after.py` on the cluster writes them to `after/<c>_edits.json`.

## Rejected (kept for the record)

- `seam2.py` (a Cartesian contrast zone at the bark edge): missed the seam lying 3-8 voxels under the bark label.
- `rot2mm.py` with a 3-D distance: 2 mm reaches 5 slices, plain cracks turned green beside rot on other slices.
- `bark_region.py` presence on DUB_31 z120-400 and DUB_30 z445-530 (held-out accuracy 0.57); DUB_40 z60-205 cleared as
  bare (the same smooth bark is labelled further along, z410-440).

- `bark_zfix.py`: an automatic block fix found 300-900 false blocks per log (the scan start, ridge variation).
- `rays.py`: the wood start from ray continuity jumps 0 ↔ 35 mm.
- `presence_check.py`: the pooled presence model disagrees with the labels on 20-47 % of the bark of the logs it
  was not trained on. It is not a usable judge.
- A global bark-depth cut from the grey edge (`edge_strips.py`): the grey edge sits in the bottom of the crevices.
  The labels follow the change to bright wood, with the inner bark above it as the convention says.
