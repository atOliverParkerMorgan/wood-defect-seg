# The label release in 3D Slicer

`scripts/slicer_all.sh` opens a label release in 3D Slicer with a panel for presenting and browsing it: every log's
defects side by side in 3D, any log at full resolution on its CT, the volume of each class, and a list of each log's
largest defects to jump to. `scripts/slicer_edit.sh DUB_36` opens a log in **edit mode**, to fix its labels by hand
([Editing labels](#editing-labels)).

## Before the first start (once per machine and release)

1. 3D Slicer 5.x at `~/.local/share/Slicer/Slicer` (or set `SLICER=/path/to/Slicer`).
2. The VPN to the cluster (the script runs `nmcli connection up fit-vpn` itself).
3. Prepare the release:

   ```bash
   scripts/slicer_all.sh --prepare
   ```

   This pulls the newest release's labels (~140 MB), `volumes.csv` and README into
   `data/release/final_labels_<id>/`, checks them against the release's `SHA256SUMS`, and makes the 2 mm copies,
   3D surfaces and defect index in `data/release_overview/<id>/` (~10 minutes once, ~220 MB). Later starts only
   check them.
4. Fetch every log's CT before presenting (~500 MB each, ~15 GB for 31 logs, into `data/release_ct/`), so no log
   waits for its CT during the talk:

   ```bash
   scripts/slicer_review.sh --fetch all              # 4 copies at a time (JOBS=6 for more)
   scripts/slicer_review.sh --fetch DUB_36 DUB_14    # or only some logs
   ```

   Over the VPN one copy runs at only ~0.6 MB/s (the link loses packets), so all 31 take an hour or more; copies
   side by side add up. **Fetch all CTs** in the panel does the same from inside Slicer (two at a time), and the
   panel's title counts the cached CTs. Show log still fetches a missing CT by itself, ahead of any queue (in the
   background); meanwhile the log shows its labels only. Loading a cached CT takes a few seconds (it is read from
   `.nii.gz`; an uncompressed copy would save ~2.5 s a log for 25 GB more, not worth it).

## Start

```bash
scripts/slicer_all.sh            # the overview of all logs
scripts/slicer_all.sh DUB_36     # straight into one log
OFFLINE=1 scripts/slicer_all.sh  # never contact the cluster (no VPN at the venue)
RELEASE_ID=2026-12-01 scripts/slicer_all.sh
```

Without the cluster the script opens the newest release already on the machine, so after step 3 nothing needs the
network.

## The panel ("Wood defects", left)

| control | what it does |
|---|---|
| title | the release, the number of logs and how many CTs are cached (and being copied) |
| log list | double-click a log to open it; "(CT cached)" marks logs whose CT is local, also ones another program copied; "✎ edited" logs with your saved edits |
| **Overview** | all 31 logs side by side in 3D, named, bark faint |
| **Show log** | the selected log: labels at full resolution in the three slice views (on the CT when cached), its surfaces in 3D. Without a cached CT it starts fetching it (not with `OFFLINE=1`) and shows healthy wood faintly so the log's shape is visible; the CT appears in the views when it arrives |
| **✎ Edit labels** | the selected log in edit mode ([Editing labels](#editing-labels)); a log without a cached CT opens as with Show log and switches to edit mode when its CT arrives |
| **◀ Previous**, **Next ▶** | the log before or after the open one in the list (wrapping round); in edit mode the next log opens in edit mode |
| **Fetch CT** | copies the selected log's CT from the cluster (VPN) in the background, ahead of any queue; the list shows the MB copied |
| **Fetch all CTs** | queues every CT not cached yet and copies two at a time in the background; the logs stay usable meanwhile |
| **Classes** | a check box per class (2D and 3D), its colour, and its volume in cm³ and % of the log material; in the overview, the sums over all logs. Healthy wood shows only in the slice views |
| **Labels in 2D** slider | how opaque the labels are in the slice views (70 % at start; 100 % hides the CT under them) |
| **Defects in 3D** slider | how opaque the knot, rot, crack and insect surfaces are in 3D (0 hides them) |
| **Bark in 3D** slider | how opaque the bark is in 3D (0 hides it): 10 % in the overview, 25 % for one log; each keeps the value last set |
| **Outline only**, **px outline** | labels as outlines in the slice views, so the CT shows through, and the outlines' width (1 to 6 px) |
| **CT contrast** | *Release window* (the release's: air and cracks stand out), *Healthy wood* (the log's healthy-wood range, a quarter wider each side: grain, knots and rot stand out), *Automatic* (Slicer's) |
| **Partial scan (not labelled)** | the cut-off ends of the log (label 7): grey in 2D and 3D, with a note in 3D; untick to hide |
| **Slices in 3D** | the three slice planes, with the CT on them, in the 3D view |
| **Axes in 3D** | x, y and z axes with millimetre ticks around the open log in 3D (on at start; not in the overview) |
| **Compare with the CT** | six slice views: the CT alone in the top row, the same slices with the labels in the bottom row. Each pair moves, scrolls and zooms together, and a double-click in the defect list moves all six. Untick for the three slice views and 3D again |
| **Largest defect pieces** | for the open log, the 10 largest pieces of rot, crack, insect damage and knot, with their length along the log; double-click one to centre the slice views, the crosshair and the 3D view on it |
| **Presentation mode** | hides Slicer's menus, toolbars and module panel, full screen; press again to leave |
| **Screenshot** | saves the views as a PNG under `data/slicer_screenshots/` |

Colours: knot orange, crack red, rot green, insect damage magenta, bark teal, the partial scan grey, healthy wood
purple (shown only without a CT). They are the browser's own (`COLORS` in `slicer/browse_release.py`), chosen to stand
out on the CT; the release's files store other colours (knot brown-red, crack light orange, insect indigo), which
`scripts/slicer_review.sh` and Slicer's Segmentations module show.

The other tab ("Module Panel") is Slicer's own: the Segmentations module lists the classes of the open log, the Data
module every node.

Each view has an R/A/S axes marker (bottom right) and each slice view a ruler. The log runs along S: the red view
cuts across it, green (R–S) and yellow (A–S) along it. The axes around a log in 3D are x = R, y = A and z = S (along
the log), numbered in Slicer's RAS millimetres: the same numbers as the slice views' headers ("S: -318 mm") and the
defect list ("at S -318"). A log opens in 3D turned 30° from the front and tilted 15°, so all three axes show.

## Mouse and keys (Slicer's own)

- 3D view: left drag rotates, right drag or wheel zooms, middle drag pans. The pin icon at the top of a view
  resets it; the view's menu picks a direction (anterior, left, ...).
- Slice views: wheel or arrow keys step through slices, Shift + move puts the crosshair there in all views,
  right drag zooms, middle drag pans, the pin's "Fit" resets.
- Window/level of the CT: left drag in a slice view with the window/level tool (toolbar), or the Volumes module.

## Editing labels

```bash
scripts/slicer_edit.sh DUB_36              # fetches the CT first if it is not cached
OFFLINE=1 scripts/slicer_edit.sh DUB_36    # without the cluster (CT already cached)
```

or **✎ Edit labels** in the panel. The log opens on its CT with the release's labels and your earlier edits, in three
large slice views side by side (red across the log, green and yellow along it; no 3D view). **Compare with the CT**
still sets the CT alone above the labelled views. The "Edit labels" group holds everything else.

**1. Choose the class to give**: a coloured button or a key, the class id: **0** air (Background), **1** healthy wood
(= no defect), **2** knot, **3** rot, **4** bark, **5** crack, **6** insect damage. Choosing a class shows it in the
views. The partial scan at the ends (label 7) cannot be given or changed.

**2. Choose a tool**: a button or a key (the mouse may be anywhere; not while typing in a field).

| key | tool | use it for |
|---|---|---|
| **P** | Paint | a round brush; **Shift + wheel** or **+/-** sets its size; "Sphere brush" paints a ball, so one stroke reaches neighbouring slices |
| **D** | Draw | click the corners of an outline, double-click (or right-click) to fill it: an area of rot, bark that should be wood |
| **L** | Level tracing | move over the CT: the outline of one grey follows the mouse; click to fill it (a knot, a hole) |
| **C** | Click a piece | click a piece of one class: all of it takes the chosen class. A crack that is insect damage: **6**, **C**, click it. A false knot speck: **1**, **C**, click it. "this slice only" limits it to the clicked plane; pieces larger than the limit (50 cm³ at start) are left alone, as healthy wood and the air are one piece each |
| **Esc** | none | move around without changing anything |

**3. Limit what a tool may change** (optional):

- **Change only**: any voxel, the log (not the air round it), the air only, or one class only. *Crack only* with
  insect damage (**6**) and Paint turns only crack voxels into insect damage, whatever else the brush covers.
- **Grey**: the CT range a tool may change. *Darker than the wood* paints only the dark voxels under the brush, so
  painting crack (**5**) along a crack gives exactly its gap; *Brighter than the wood* only dense voxels (knots).
  The ranges come from the log's healthy wood (median and interquartile range in the release's `meta.json`) and are
  shown on the slider below, which can be moved (*Custom range*).

**Keys while editing**: **Ctrl+Z** / **Ctrl+Y** (or Ctrl+Shift+Z) undo / redo (4 steps); **Ctrl+S** saves; hold
**Space** to hide the labels and see the CT; **Ctrl+W** is blocked (it would close the log). The wheel, arrows and
mouse buttons move through the views as in the browser.

**Saving.** Ctrl+S or **Save**; also by itself every 3 minutes, when another log opens (Previous/Next, the list,
Done editing, Overview) and when Slicer closes (then without Slicer's own questions). A save compares the labels
with the release and writes every voxel whose class differs into `data/annotation/slicer_edits/<log>.npz`, with a
readable `<log>.json` beside it (what changed into what, where, and each session's time, release and **Note**). The
release's files are never written. Saving takes 1-2 s on the longest log.

**Your edits on this log** lists the edits by place (largest first: "Crack → Insect damage: 0.85 cm³, 23 mm along the
log (at S -517)"). Double-click one to go there; **Revert selected** puts the release's labels back there (Ctrl+Z
brings the edit back, and the next save keeps it again). **Done editing** saves and shows the log as the browser
does; a log with saved edits always shows them, in the browser too (the status line says so).

**What happens to the edits.** They are the author's word, voxel by voxel: the label build applies them last, after
every rule, the review pins and Claude's edits (`wood_seg.annotation.slicer_edits`, in `cli._background_step`), so a
rebuild keeps them and no rule changes them. A store holds every edit made on that log whatever the release, and a
release built with them looks the same in the editor. Before a rebuild, send them to the cluster:

```bash
scripts/annotation_sync.sh push-slicer-edits
```

Painting a voxel back to the class it had in the release removes its edit. Edits on the partial scan are put back at
the next save. Memory: the longest log (DUB_36) takes ~2.8 GB in edit mode and up to ~4.5 GB with all 4 undo steps.

## A demo in five minutes

1. `scripts/slicer_all.sh`, then **Presentation mode**. The overview: 31 logs, ~19 m of oak; the legend gives the
   totals (knot 2.0 %, rot 0.20 %, crack 0.55 %, insect 0.09 % of the material in release 2026-12-02).
2. Rotate the grid; move the **Bark in 3D** slider to 0 to show only the defects.
3. Double-click **DUB_36** (the log with the rotten core): the CT in three planes with the labels. Pull **Labels in
   2D** up for strong colours, or tick **Outline only** to show the CT under them; **CT contrast: Healthy wood** shows
   the grain and the knots. Tick **Compare with the CT** to set the CT alone above the labelled slices. **Next ▶**
   walks through the logs.
4. In **Largest defect pieces**, double-click the first Rot line (the decayed core, ~500 mm along the log), then a
   Crack line: the views jump there.
5. Untick classes one by one to show what each class is; **Screenshot** for the slides.

## What to say about what is shown

- The slice views show the release's labels exactly, at 0.8 × 0.8 × 0.4 mm.
- The 3D surfaces come from 2 mm copies in which a block takes the class of the rarest defect it holds, so thin
  cracks and pinholes look thicker in 3D than they are, and the "about … cm³" in the defect list overstates thin and
  small pieces. The lengths along the log and the class volumes in the legend (from `volumes.csv`) are exact.
- The defect list comes from the 2 mm copies too. A jump moves to the voxel of that class nearest to the listed
  centre at full resolution, within 4 mm (checked on DUB_14 and DUB_36: 80 of 80 jumps land on their class).
- Label 7 (the partial scan at the log's ends, where the log enters or leaves the scanner's field of view) was cut from
  the labels: it is not scored and holds no defect labels. It shows as a grey wash in the slice views and grey caps in
  3D (cut to the log's outline; the label itself fills whole slices, air included), and each end is listed first in
  the defect list with its length. Its legend row gives its volume; it is not counted in the percentages.

## When something goes wrong

- **Blank 3D and slice views, "Failed to create context" in the terminal**: OpenGL is broken. On this laptop on
  2026-12-05 the NVIDIA userspace driver (620.85.02, updated 2026-12-04) did not match the loaded kernel module
  (620.73.04): reboot. `glxinfo -B` must print a renderer before Slicer can draw. As a stopgap,
  `__GLX_VENDOR_LIBRARY_NAME=mesa LIBGL_ALWAYS_SOFTWARE=1 scripts/slicer_all.sh` draws in software (slower).
- **Slicer closes by itself while loading**: the machine ran out of memory and earlyoom ended it. The overview needs
  ~1.7 GB and one log with its CT ~3 GB; close other programs, or free swap.
- **"No 3D surfaces"**: run `scripts/slicer_all.sh --prepare` (on a new release, or after a change of
  `slicer/overview_cache.py`).
- **Fetch CT fails**: the VPN is down; `nmcli connection up fit-vpn`, then press it again. "ssh: undefined symbol:
  gss_release_buffer" came from an older browse_release.py that ran scp with Slicer's library path (Slicer ships an
  old libgssapi_krb5); it now runs scp with the environment from before Slicer started.
- **One log only, without the panel**: `scripts/slicer_review.sh DUB_36` (the newest local release).
