# Notes for agents working on this repo

What earlier sessions learned the hard way, about the environment, the data and the annotation
work. The reference docs remain `CLUSTER.md`, `AGENTIC_ANNOTATION.md`, `ANNOTATION_GUIDELINE.md`
and the specs and plans under `docs/superpowers/`. This file is the short version, plus the
things they do not say.

## Working with the user

- The user, the thesis author, wants autonomous work and results reported back. They will not paint
  voxels. Review pages with a few clicks per item are fine.
- Be careful with cluster compute. Never run heavy work on the login node; use `sbatch`.
- Before any agent run that uses the user's Claude subscription or cloud credits, say so and give
  the item count and an estimate. One earlier test used up a whole week of one subscription.
- Push back when the evidence says so. Show crops or numbers, not opinions.
- Merges into `master` are the user's decision. Ask.

## Environment

- **Cluster** (`morgaoli@cluster.in.fit.cvut.cz`):
  - Connect the VPN first: `nmcli connection up fit-vpn >/dev/null`. It drops when idle, so run
    it again before each ssh batch. Use `ssh -o BatchMode=yes -o ConnectTimeout=8`.
  - Repo: `~/wood-defect-seg`. `poetry` is in `~/.local/bin`, which a non-login shell does not
    have on PATH.
  - Partitions, limits and memory are in `CLAUDE.md`.
  - A job that fails with exit code `0:15` (SIGTERM) and an empty log was killed when another of
    the user's jobs ended on the same node. On 2026-10-10/11 all 37 such failures ended within 2 s
    of another `morgaoli` job ending on that node, across six nodes. Among completed jobs that
    happens to only 12 of 499. It looks like an end-of-job cleanup that kills the user's other
    processes on the node.
    - Excluding a node does not help.
    - Keep array tasks idempotent and resubmit the failed ones.
    - For a long task, consider `--exclusive`.
    - `--exclusive=user` does not help: the jobs that share the node are your own (2026-11-12, `amd`: a gold
      array lost 19 of 21 parts and a rebuild was killed after 3 s). Run one job that runs the items itself.
    - Check with `sacct -S now-30hours -u morgaoli --format=JobID,State,ExitCode,End,NodeList -X -n -P`
      and compare end times per node.
- **Moving code:** push a branch from the laptop (`git push -u origin <branch>`), then on the
  cluster run `git fetch && git checkout <branch>`. The cluster repo has untracked clutter
  (`campaign.csv`, `predictions/`, …); leave it alone.
- **Moving data:** use `scripts/annotation_sync.sh` (`pull <dir>`, `push-human`, `push-bark FILE`,
  `push-bark-agent`). For ad-hoc diagnostics, `scp` small `.npz` dumps. Do not copy whole CT
  volumes: a single slice dump is about 1 MB, a volume is gigabytes.
- **Local tests** need no poetry and no GPU. Use a scratch venv:
  ```
  python -m venv $SCRATCH/venv && $SCRATCH/venv/bin/pip install numpy scipy scikit-image scikit-learn \
      matplotlib nibabel SimpleITK pynrrd pydicom PyYAML "typer>=0.16" pytest pillow joblib
  PYTHONPATH=src $SCRATCH/venv/bin/python -m pytest tests -q -p no:cacheprovider \
      --ignore=tests/test_smoke_pipeline.py --ignore=tests/test_losses.py
  ```
  The scratch directory is wiped on reboot.
- **3D Slicer** (`scripts/slicer_all.sh`, docs/SLICER.md): this Slicer build has only the xcb Qt plugin, so it cannot
  run offscreen. Drive it with `--python-script` (work in a `qt.QTimer.singleShot`, exec scripts into `globals()`,
  end with `slicer.util.exit(0)`); it opens a window on the user's display. If GLX is broken (`glxinfo -B` fails,
  e.g. an NVIDIA driver update before a reboot), `__GLX_VENDOR_LIBRARY_NAME=mesa LIBGL_ALWAYS_SOFTWARE=1` renders in
  software. The laptop's earlyoom kills Slicer when swap is full: building surfaces of 31 logs at start took ~5 GB, so the
  overview loads surfaces precomputed by `slicer/overview_cache.py` (1.7 GB).
- **Volumes:** NIfTI volumes load Fortran-ordered. `np.take(vol, z, axis)` copies the whole volume
  (11 s per slice). Use `bark.pipeline.slice_of`, which returns a view.
- **Scans:**
  - In-plane spacing is about 0.8 mm; slices along the log are 0.4 mm apart.
  - Oak growth rings are 1–4 mm wide, so they are only 1–5 voxels across and noisy in a single
    slice.
  - Averaging a few slices along the log is a cheap 2–3× noise reduction for anything that varies
    slowly along the log, as bark does.

## Data

- `data/raw/{images,labels}`: the 21 annotated parts (`dub_<n>_part<k>`). They are never written.
  Gold v2 (CVAT + bark layer + the dub_37 rot fix) is in `data/raw/labels_bark_v2/`; the final gold
  (+ knot stubs + crack redraw + background/wood, 2026-10-13) in `data/raw/labels_final/`, built by
  `annotate final-gold`. `labels_crack_v2` belongs to the crack session.
- `data/annotation/cases/<log>/`: the 31 unannotated logs. Per log:
  - `meta.json` (CT and voter paths);
  - `valid_range.json` (scan ends, label 7 = ignore);
  - `bark/` (`boundary.npz`, `sectors.json`, `qa.png`, `layer.nii.gz`, `status.json`);
  - `rot/`, `crack/`, `knot/` (each step's files and status), `background.json`;
  - `final/` (labels, `seg.nrrd`, `provenance.json`).
- The voters are the nnU-Net teacher (`d2:e02_baseline`) and student (`d11:e02_baseline`), the
  same models that pseudo-labelled the logs. On the annotated parts, use held-out predictions
  (`cli._held_out_prediction`), never the fold that trained on the part.
- The old CVAT bark labels are unreliable at the inner edge, and on dub_37 they count air gaps as
  bark. The models learned from them, so "Dice vs CVAT" measures likeness to that annotation style,
  not correctness.

## Bark: what is known (2026-10-11)

The physics, on which the current method (candidate D, `bark/polar.py`) rests:

- **The boundary is the cambium.** It is smooth and parallel to the growth rings. The outer
  surface of furrowed oak bark is not. Solve the boundary as one depth per angle below a heavily
  smoothed outline (a Fourier low-pass with 12 harmonics). In that polar frame the rings run level
  and the boundary is a near-level edge. Solving for a depth below the bumpy outline, with a weak
  slope limit, made every line follow the bumps, which is the user's complaint on DUB_14.
- **Under the furrows.** Bark furrows end inside the bark, so the boundary lies below every
  nearby furrow bottom. On DUB_14 it lies about 5 mm below them. "Just under the bumps" is a lower
  bound, not the answer.
  - Notches more than 12 mm deep are cracks.
  - Tangential air sheets just under the bark are bark lifting off, and the wood starts below them.
- **Roughness means bark is there.** Measured as the mean |surface − running mean|: bare dub_11
  has a median of 0.21 mm, bark has 0.75–1.17 mm, and the threshold is 0.45 mm. A smooth surface
  does not mean bare wood, since bark can be smooth.
- **Two families of logs.**
  - DUB_14/16/18/22/40: bright furrowed bark (CT about −300) over a dark band, about 12 mm thick,
    of dried sapwood (about −450). The band has rings, so it is wood. Below it lies wetter wood
    (about −220).
  - The others, and the annotated parts: bark darker than the wood.
  - In both, the bark/wood boundary is the first clear grey step under the bark.
  - The step after that is sapwood/heartwood. Prefer the shallowest clear step.
- **Two-layer bark** (dub_11): dark outer bark over a mid-grey inner layer without rings. The
  boundary is where the rings begin, about 5 mm below the first grey step. D stops at the first
  step and is too shallow there. A (the models) is right there.
- **Ring-onset detectors fail at this resolution.** Three were tried and none separated bark from
  wood at 0.8 mm: angular-coherence energy, an oriented ridge-filter bank (±25°), and ring
  continuity (correlation 3 mm along the ring). The cause is noise, oak's broad rays, and layering
  inside the bark. Don't retry without a new idea, such as averaging many slices along the log, or
  a learned model on corrected labels.
- **Which line where.**
  - A misses 38–60 % of D's bark on the bright-bark logs, and its offset from D is erratic there.
  - On the other logs A misses 17 % or less.
  - Hence the per-log proposal (`pipeline.default_line`): D if A misses more than 30 %, else A.
    The user confirms it per log on the review page.
- **Diagnostics that worked:**
  - dump slices on the cluster (CT, the voters' slices, CVAT) to `.npz`;
  - analyse locally in the polar frame;
  - plot local-contrast unwrapped strips (subtract a 4 mm × 6° running mean, divide by the local
    standard deviation). The rings then show clearly to the eye.

  The review page now shows unwrapped strips per log (`render.polar_strips`).

## Cracks: what is known (2026-10-12)

- **Width is a convention.** CVAT and the models draw the gap plus about a voxel on each side; the user chose
  exactly one voxel, computed from the CT, on all 52 volumes (gold v2 crack: `data/raw/labels_crack_v2/`).
- **Earlywood rings mimic thin cracks** (darkness ≈ 0.25 against ≈ 0.3 for a sub-voxel crack). Never let a
  thin-line detector roam outside the seed band; across it, take the darkest voxel along the band's normal.
- **The gap under lifting bark** is background, by orientation near the bark layer (it runs along the surface;
  a check's mouth runs across it). Its partial-volume rims are material, not air: decide by orientation, not by
  layer code.
- **Darkness against the local wood**, never against `meta.json` "wood": on DUB_24 and DUB_28 that value is
  about −900, because the models label the air around the scanner support as Healthy wood (up to 39 litres).
- **Cluster:** a job of the user is killed with SIGTERM (FAILED 0:15, empty log) when another of the user's
  jobs ends on the same node. Make array tasks idempotent and resubmit; `~/crack_diag/phase1.sh` shows a driver
  that does this.
- **Final labels:** `_apply_case` applies `crack/codes.nii.gz` after the component decisions, but only once
  `crack/status.json` says applied (`annotate crack-apply`, after the user's crack review). Keep that step when
  merging other branches that touch `_apply_case`, or a rebuild drops the redrawn cracks.

## Background and healthy wood: what is known (2026-10-13)

- The models call air Healthy wood, by the litre: in the image corners outside the reconstruction circle,
  around the scanner support, and as a one-voxel rim outside the log surface. The training data explains it:
  CVAT filled the air of whole slice runs of dub_5_part0/1 as wood. `annotation/background.py` fixes it from
  the CT, after every other class.
- The bark's per-slice envelope (largest material piece) misses half of a section split by a through-going crack.
  The bark layer's fragment rule then calls that half loose bark (gold dub_37_part4, 39 slices; DUB_13, 2 slices).
  The background step joins pieces ≥ 1,000 mm² within 10 mm and gives pieces ≥ 5,000 mm² their labels back. Any
  per-slice "largest component" logic has this failure; measure pieces before trusting it.
- `meta.json` "wood" is the median/IQR of the consensus wood, so it was air on DUB_24/28. After the step it comes
  from the final wood; `wood_consensus` keeps the old value. Nothing downstream reads it except component
  features at case creation.
- The login node's `python3` has no numpy. Read JSON there with the standard library, or run in a job.

## The final labels (2026-10-13)

- Built once from master (f9cae75, crack fix 26c2bf6 on 6 logs) by `scripts/final_labels/` (cluster `~/final_run/`).
  Release folder: `data/release/final_labels_2026-10-13/` (logs, gold, overview, provenance, qa.json, volumes.csv,
  README, SHA256SUMS). Backups of the labels before the run: `~/final_run/final_before/`.
- Gold: `data/raw/labels_final/` (21 parts). Zero-labour score of the procedure vs it: mean Dice 0.797 (classes 1-6).
- Review pages stay live (bark, rot, knot, crack). A later export changes a log on its next `_apply_case`; for crack,
  `crack-apply` reruns the log from the labels before the redraw (fixed 2026-10-13: it used to read `final/`).
- QA lesson: check every human decision against the final labels and against the labels before the run
  (`human_diff.py`). That is how the dropped crack relabels (air left as Background inside the wood) were found;
  the class-volume tables did not show them.

## The review of 2026-10-19 (branch `review-fixes`)

- **Air inside the log** after the background step was Background even where it belongs to a defect. The void step
  (`annotation/voids.py`, last in `background.apply`, so in both `_apply_case` and `final-gold`) assigns each air
  component inside the log by the labels in its shell: insect (≥ 1 % and ≥ 5 voxels) → Insect, rot/knot → Rot (Q3/Q4,
  hollow ≥ 3 mm), crack (≥ 5 %) → Crack unless it lies within 8 mm of the surface (gap under lifting bark), outside or
  bark ≥ 20 % → left alone; partial-volume speckle in sound-walled voids and under-bark gaps → wood/bark.
  - Probes that failed first: speckle by 3x3x3 mean alone moved the bark/air edge of every gold part by 5-56 cm³;
    "any outside contact = surface" let DUB_36's 300 cm³ hollow knot through as Crack; the crack rule without the depth
    test turned 13 cm³ of under-bark gap on dub_37_part2 into Crack. Look at before/after crops of every rule on gold
    before running logs.
- **Rulings** are Claude's decisions made while the user was away, kept apart from the user's exports:
  `configs/rulings/voids.json` (single voids by a point; region "decayed" also takes the walls: DUB_36's hollow knot
  and its block of cube-shaped voids, cubical rot by appearance) and `configs/rulings/knot.json` (DUB_39: knot step
  apply, since the user's stripe ruling postdates their 'leave'). A user decision on the current revision beats a
  ruling. They resolve relative to the code's repo, not the working directory.
- On knot "leave" logs the user's knot keeps now stay Knot inside the bark layer, as on "apply" logs.
- `final_gold.summary` adds `mean_present`: insect Dice over the logs whose gold has insect (dub_11 and dub_5 have none,
  so the plain mean counts 0 for them).
- Cluster: worktree `~/wood-defect-seg-review`, scripts and backups in `~/review_fix/` (labels before the run in
  `final_before/`), gold v2 in `data/raw/labels_final_v2/` (labels_final = 2026-10-13, untouched), scores in
  `data/annotation/final_gold_v2/`. QA/release scripts take `FINAL_RUN_HOME`, `GOLD_FINAL`, `GOLD_PREV`,
  `GOLD_REPORT`, `RELEASE_README`.
- Review page: `scripts/final_review/page.html` + `build.py` → `data/annotation/final_review/` (and an artifact). The
  user's verdicts and keep/revert choices per change are in the artifact's db collection `reviews` (one doc per case),
  or in a copied JSON (`kind: "final_review"`). A "revert" means: give that change's voxels their 2026-10-13 labels.

## Lessons from building the pipelines

- Synthetic phantoms pass while real data fails. Every bark fix since the first run came from
  looking at real crops. Check real slices before running all logs.
- Per-slice example caps silently dropped a class once. Diagnose real data class by class.
- Human and agent decisions are tied to a boundary revision (`rev_of` = sha1 of `boundary.npz`).
  Rerunning `annotate bark` invalidates line choices, approvals and per-log lines. Only "no bark"
  carries over. The page's browser storage key is derived from the revisions.
- Agents in cloud sessions were rarely confident on bark sectors (confidence 0.4–0.6). Only 2 of
  them passed the 0.7 threshold. Bark review has been the user's job so far.

## Review 2 (2026-10-25/26, branch `review-2`)

The user's notes on 11 logs of the 2026-10-19 release. Spec `docs/superpowers/specs/2026-10-25-review-2-design.md`,
progress `docs/superpowers/plans/2026-10-25-review-2.md`. Cluster: worktree `~/wood-defect-seg-review2`, everything else
in `~/rv2/` (spot dumps, census, run scripts `~/rv2/run/`, backups `final_before/`, `crack_before/`).

- **Diagnose by dumping every intermediate layer** at the user's frames (CT, final, stored voters, stage-2 raw voters,
  rot levels and objects, crack codes, bark layer, consensus: `~/rv2/dump_spots.py`). Each note had a different cause:
  - rot choice carry-over: a small old object's choice spread to the big object it merged into (DUB_15 cavity);
  - the stage-2 teacher calls a crack inside a knot "rot", and step 1b may grow rot over crack (DUB_10, DUB_13);
  - the void step's sheet rule takes a flat decay pocket for a crack (DUB_9; ruling, the general rules miss it);
  - the per-slice "largest piece" envelope and the bark layer's fragment rule drop a section split by a wide crack, so
    the crack was coded Background (DUB_13 f36, DUB_18). The AGENT_NOTES warning about per-slice largest pieces holds;
  - the knot step kept the stripe within 6 mm of any knot, and a band rising through its own 3-4 mm thickness earned
    more (DUB_2);
  - DUB_6's bark "bulge" is the approved line jumping 11 -> 22 mm deep in single slices.
- **Rot vs crack is decided by the tissue around the air** (`annotation/reconcile.py`, last in `background.apply`):
  porosity alone does not separate them (thin radial checks have high partial-volume porosity); the useful features
  were: share of a crack piece near rot, knot/rot context of a cavity, and for rot on cracks: thin, mostly tissue,
  not porous. Thresholds came from crops of 78 pieces on 12 logs (`~/rv2/pieces/`, `piece_crops.py`).
- **Insect and crack** that touch are one object, Crack if >= 15 mm along the log (the user's choice). Most galleries
  on DUB_14/17/36 join a crack network that spans the log, so they become crack.
- **Bark texture (oak rays):** rays are visible in the wood and absent from bark, and the median coherence profile
  rises at the approved line on every log; but per column it is too noisy (bright bark plates have vertical edges,
  rays lose contrast in dried bands and break at the line). It is used only for local dips. What fixed DUB_4: the
  lifted-bark rule (wood starts right under a tangential air sheet) and a per-log ruling from the user's note
  (`configs/rulings/bark.json`). `bark-trim` writes `layer_trim.nii.gz`; `bark.rays.layer_path` makes every consumer
  use it.
- **Cluster:** the `cpu` partition was drained; only the single `amd` node ran. An `srun` debug job ending on that node
  killed the batch job running there (SIGTERM, as before). Run one thing at a time on amd.
- The laptop scratchpad is wiped when the session restarts; keep scripts on the cluster (`~/rv2`) or in the repo.

## Review 2, round 2 (2026-10-27): the user's 504 pins

The pin page (scripts/review2, artifact db collection `pins`) collected 504 pins on 28 logs. Read them with
`ArtifactData list pins out_dir=...`; `scripts/review2/pin_targets.py` turns them into
`data/annotation/human_review2/pins_2026-10-26.json` (target class per pin: its "should be", or Claude's reading of
its comment, recorded as such; 13 unreadable). The page saved cut-off comments until 94d3f4a (a click on the image
closed the popover before the debounced save); "should be" was always saved.

- **What the pins said:** bark missing in gaps (175; both candidate lines had said no bark), bark too deep into the dark
  band of the dried-band logs (DUB_16/36: the D line sat at the band's bottom, 11-17 mm; the user calls the band wood),
  holes left as Background (77: insect holes), the ray trim's notches (13), stripe knots on DUB_2/29 (the trim had
  pushed them out of the 4 mm band zone), cubical rot voids as crack (DUB_36), radial crack mouths at the surface.
- **The ray trim of round 1 is gone.** Air between two bark plates is not bark lifting off; the ray texture made
  rectangular notches. `bark/refine.py` (`bark-refine`, `layer_refined.nii.gz`) does: bright-over-dark band end on the
  dark-band logs, gap fill between bark, no bark on sawn faces (straightness against the log's own curvature: a fixed
  line-fit threshold flagged most of a round log), bulge flattening, z-median.
- **Pins as local fixes** (`annotation/pins.py`, last in `_background_step`): the user asked for manual fixes where rules
  fail. Each pin corrects the structure it sits on, reaching half the frame spacing along the log; `pins.json` per case
  records what each pin did and whether it holds (its class on its voxel or an in-plane neighbour). In `pins.json`,
  `ok_by_rules` means "held before the pin step" (the labels going in), not "held by the pin's class rule". Final run:
  491/491 hold; 220 before the pin step, 251 by the class rule, 8 by a fallback (darkest path to the crack, the crack
  beside an insect pin), 12 by the 3x3x3 patch (insect or background pinned on wood with nothing in the CT at the pin,
  bark pinned in air on DUB_13 f19, rot on bark on DUB_40). Look at pins on crops with `~/rv3/run/pin_sheet.py`.
- **Strokes and scope:** the round-2 page (9efed5a) has a "Pin as" bar (keys 0-6: a click is a finished pin), a drag
  on the cross-section saves one pin with `stroke` (the voxels along it; `points()` expands it), and a "same problem
  elsewhere in this log" flag (`scope: "log"`): apply that pattern by hand or by rule across the log, not only at the pin.
  Earlier pins carry `release` and show green/red on the page by whether they hold in the release shown.
- **Insect holes:** a closed void that is small, round in the cross-section and mostly clear air is Insect, with its
  rim. Bark-furrow pockets are slits; speckle is not clear air (the phantom's noisy bark caught both first versions).
  Only a hole gets the rim: the first full run also rimmed gallery air and nearly doubled insect on the dark-band logs
  (DUB_22 rim 105,660 voxels for 1,350 hole voxels; fixed in 9c18e08). The gallery grow (2.5 mm into dark wood) still
  leaves single-voxel speckle around galleries in the dark band (DUB_14/17/23); check new insect with crops of the
  added voxels (largest objects plus random voxels: `~/rv3/run/ins_view.py`), not totals alone.
- **Release:** `data/release/final_labels_2026-10-27` (cluster) from 013f571, gold `labels_final_v4`; insect over the
  logs 247 -> 388 cm3, gold scores as in 2026-10-26 except insect (0.327; dub_11 now has gold insect).
- **Cluster:** `cpu` was back on 2026-10-27; arrays with `--exclusive` (one task per node) avoid the end-of-job kills.
- **Artifacts:** the user has two claude.ai accounts. The round-1 page (TsXbdczB7wn4g9aPSu5oJt) belongs to the other
  one and is "not found" from the one this session uses; the round-2 page was published from this one (memory
  `project_review2.md` has the URL). Read pins from the artifact the current session can see, and seed a new page's db
  with the earlier pins (ArtifactData batch, file_path entries, 50 per batch).

## Review 2, round 3 (2026-10-28/29): the user's 226 new pins, 200 of them drawn areas

The page (d3b6f9c) lets a pin hold drawn parts: lines and filled areas (a loop back to its start). Read the db with
`ArtifactData list pins out_dir=...`, then `pin_targets.py` → `pins_2026-10-28.json` (all 730 pins; `BY_PART` gives a part
its own class where the pin's class cannot be meant, e.g. DUB_13 #16: four "Knot" bands along the surface are bark).
Cluster: everything in `~/rv4/` (scripts `run/`, backups `final_before/` and `gold_before/`, sheets `after/`).

- **Read an area by its class, never paint it** (`pins.paint`): the user said "my drawing may be a bit imprecise", and
  the areas do overshoot (DUB_16 wood areas held up to 1,000 voxels of outside air each). Clear air never becomes tissue;
  insect/crack take the dark voxels in the area; wood/bark across the bark line go through the layer (`bark.refine`
  hints), not voxel paint, or the sloppy edge becomes the boundary. Judge an area by `share` of what it should change.
- **Measure the user's boundary in the polar frame** (`~/rv4/run/bark_polar.py`, `depth_stats.py`, `rule_eval*.py`):
  DUB_2's wood areas start 1.75 mm above the line; the line sat at the bright stripe's peak; the user's boundary is
  halfway up the stripe's outer edge (59 % of columns within 1 mm vs 21 %). On the dark-band logs no level rule beat the
  current band rule consistently (DUB_14 better, DUB_16 worse): only the angular despike went in there.
- **The bark line was spiky because the band rule is per 0.25-degree column**; a median over +-2 degrees fixes the
  "lines of wood in the bark" (DUB_14). Smooth the line (depth below the smoothed outline), not the thickness, or the
  cambium follows the bumpy surface.
- **A drawn line is a trace, not a row of pins** (`pins.LINE_R_MM`, after the full run of 2026-10-29): with the point
  rules (windows of 6-12 mm, made for one click, over +-half slices) every second voxel of a line, crack lines left a
  speckle of crack beside them (the darker-than-tissue test against a bright knot's median), knot lines grew knot, bark
  lines painted bark into the wood under them (`_depth` of a log mask full of holes at DUB_4's edge) and patches in the
  air. Look at the pinned slices themselves after any pin change, not only the hold counts: all of these "held". The
  first fix (every line a 1.5 mm tube, bark/wood lines only through the layer) overshot: 380 line points stopped holding.
  Lines are used as outlines too (DUB_10 #16 loops round a band of bark without closing), cracks are drawn beside the
  crack, knots and rot are drawn on the bark. What stayed: knot/rot lines 3 mm (bark included), bark/wood lines through
  the layer at the line's deepest crossing plus half a millimetre, no patch.
- **Read a column's drawn bark and wood together** (`bark.refine.apply_hints`): applied in order, a bark area drawn after
  a wood area took half of it (DUB_2 #89/#91). The user draws neighbouring areas at once; the outlines overlap.
- **Pocket holes failed** (`pocket_diag.py`): the 51 insect pins on Background pockets sit on voids about 9 mm across and
  18 mm along the log at the cambium; of 17,000 pockets on six logs no size/shape/air test kept them and dropped the rest
  (the first pilot made 1,600-1,900 "holes" per log, insect x5-x13). Only the tissue half of the split went in: dim
  voxels not next to a core of nearly pure air (air + 0.25 of the way to the threshold) are tissue (DUB_16's band, DUB_4's
  edge). Check new insect per log after any void change (`insect_check.py`), not just the pins.
- Back up `bark/layer_refined.nii.gz` before `bark-refine` overwrites it, and nowhere after it: the pilot lost round 2's
  for seven logs, then `rv_apply.py` (which ran after `bark-refine` and copied without checking) overwrote the good
  backups of the other 24. Round 2's refined layers exist for no log now; regenerate with `bark-refine` at 007a9aa if
  needed (`final_before/<log>.bark.NOT_ROUND2` marks them). Round 2's final labels are safe (`final_before/<log>.nii.gz`
  and the 2026-10-27 release).
- `squeue -h | grep rv4-after` misses jobs: the default name column is 8 characters. Wait on job ids.
- **Read the failing points on the CT before changing a rule** (the second 7-log rerun, `fail_sheet.py` in the
  session's scratchpad: a 48-voxel tile per failing part, CT with the drawing | before | after). After the line fix
  ~200 of 4,000 line points did not hold; most were slips into the air outside the log (DUB_10 #16, DUB_4 #20/#23,
  DUB_16 #34/#51/#52) and later pins on the same voxels (DUB_4 #26 then #33 a minute later on the same stroke,
  DUB_15 #10 under #11/#12/#15). Do not patch those. What was left was four systematic gaps:
  - the log mask (`background.log_masks`, air threshold about -600) leaves dim tissue out: DUB_16's wedge at a crack
    mouth (-560 median) and DUB_4's speckled bark edge. A wood area now takes the dim tissue joined to the log, and a
    crack line on air takes the mouth's clear air inside the log's hull over R_MOUTH_MM (a 6 mm window saw one side of
    the mouth; the mouth diag showed the hull False on every failing point);
  - `background.apply` gives a split-off half's layer bark back to its earlier label (`split_piece_restored`, pieces
    of at least SPLIT_MM2 on a log split by a through crack). Only DUB_13 has any (6,193 voxels), all under the user's
    bark band #16: a bark area now keeps the wood the layer calls bark (`pins.apply(..., layer=)`);
  - closed air bubbles in the bark (DUB_14 #35 "bubbles"): `background.air_in_bark` (at most 30 mm³, 80 % bark shell);
    0.25-4.4 cm³ per log on the 9 logs measured, the user's bark drawings lie on them, two insect pins too (re-applied
    by the pins step after). The refined layer is the material's: its air is OUTSIDE, also inside the bark. The first
    version required `layer == BARK` on the bubble and changed nothing on any log in a full run (`air_in_bark: 0` in
    every background.json); try a new rule on one real log (`bubble_try.py`) before a full run;
  - a note that names more frames than the pin's (DUB_10 #16 "the couple of last frames"): `pin_targets.BY_REACH`
    sets `z_from`, which `pins.layer_hints` reads.

## Review page: drawing along the log (2026-11-08)

- **Round 4 page (2026-11-12): TsXbdczB7wn4g9aPSu5oJt**, the dthub account's page, now carries the drawing page
  (version 7, three publishes of `data/annotation/review2`, release 2026-10-29). Its `pins` db holds all 730 earlier
  pins (504 of round 1 + the 226 of 28 Oct, seeded from `human_review2/raw_2026-10-29/pins`); new pins have release
  "2026-10-29". Read round 4 from there. Pins the user may have made on DmXbTGYaXBzQoBmNCddXWk after 29 Oct are not
  in it: ask for that page's "Download JSON".
- **Two claude.ai accounts.** The review page DmXbTGYaXBzQoBmNCddXWk (and its `pins` db) belongs to the user's gmail
  account; TsXbdczB7wn4g9aPSu5oJt (round 1, 504 pins) to oliver.morgan@dthub.cz. A session signed in to the other one
  gets "no such artifact" for both reading the db and publishing. Check `Artifact list` first; ask the user to share
  the page with edit access, or to press "Download JSON" on it, before planning a round.
- **Why planes along the log.** 134 of the user's 715 cross-section pins (19 %) repeat one fix on 3+ consecutive frames
  at the same place (DUB_16's edge band on 17 frames, DUB_13's split on 10). Within 8 voxels of a plane: the two old
  centre planes reach 103 pins, 8 radial 264, 16 radial 398, 16 parallel 502. Radial planes were chosen (the user, with
  a 3 mm reach): they cut the bark square, contain knot axes and radial cracks. Prototype renders (DUB_16 176 deg,
  DUB_13 46 deg) showed the edge band as one stretch of edge and DUB_13's "crack" as one split along the whole log.
- **Geometry, shared by render.py, page.html and pins.py:** plane a through (cx, cy) at theta = 180 a / 16 degrees; row
  r is s = R - r voxels from the axis along theta, column c the slice z0 + c z_step. A drawing is stored as points
  [s, z] with `plane` {a, theta, cx, cy} and view "radial"; pins.py never needs the page's image geometry. The
  even-odd fill (`areaOf` / `pins.area`) runs on [s, z] as on [x, y].
- **Pipeline:** a radial line's points reach LINE_R_MM along the log (a click's frame reach would smear a stroke drawn
  along it); an area paints a slab RADIAL_W_MM each side of the plane over its own slices and is judged on the plane;
  bark and wood become `layer_hints` on every slice they cross (lines densified to one point per slice), nothing beyond.
  `paint` now works on a 3D mask for both kinds of area.
- **Size:** 16 planes are 1.2-2.1 MB per log as one JPEG sprite (less than the 36 cross-sections); the page is 157 MB
  (256 MB per version, publish in three batches under 64 MB). Rendering all 52 cases takes 5 minutes (`rv5_render.sh`).
- **Test the page headless** before publishing: Chrome and Playwright are on this machine (`pip install playwright` in
  the scratch venv, `chromium.launch(executable_path="/usr/bin/google-chrome-stable")`, open index.html from disk).
  Pins live in localStorage there (no db); seed earlier pins with `add_init_script`.

## Review 2, round 4 (2026-11-12): the user's 117 drawings of 6-8 November

The user switched to the gmail claude.ai account, so DmXbTGYaXBzQoBmNCddXWk (and its db, 847 pins) was readable again.
Their 117 new pins (release "2026-10-29", all cross-section drawings): 111 on DUB_4 frames 17-36, 6 on DUB_2. Their
words: "they are not perfect but good approximation ... get the idea and fix issues ... improve the labelling process".
Read with `ArtifactData list pins out_dir=data/annotation/human_review2/raw_2026-11-12`, then `pin_targets.py` ->
`pins_2026-11-08.json`. Cluster run home `~/rv6/` (code copied as a tarball to `~/rv6/code`, not pushed; backups
`final_before/`, scripts `run/`).

- **Read a batch of drawings as one idea before treating them as pins.** On DUB_4 the 111 pins were one statement
  repeated over 20 frames: the log is partly debarked (rays run up to the surface on the bare sides; the bark left is
  bright plates without rays, 4-15 mm thick, over an air gap), plus crack mouths and a few insect spots. The pins alone
  would have fixed z 600-1282 (each frame reaches half the frame spacing) and left the 16 undrawn frames as they were.
  It was the fourth time the user said DUB_4's only bark is the plates; the round-2 ruling (bark at most 3.5 mm) was
  wrong both ways (a bark band on the bare sides; plates cut in half, their lower part Healthy wood, frame 8).
- **Drawings as training data** (`bark.refine.learn_presence`, ruling `learn`): the drawn columns (bark at the surface,
  or wood up to it) train a logistic regression on four polar features; it is used on every slice only when held-out
  stretches of the log score >= LEARN_MIN_ACC. DUB_4: 77k bark and 179k wood columns, 0.958 held out (per frame
  0.92-0.99; a prototype by frame gave 0.966). The single best feature was the outer 3 mm brighter than the wood 5-9 mm
  down (AUC 0.92), then a dark seam (0.90) and ray continuity from the surface layer to 4-6 mm (0.88, as a correlation
  of the angular high-pass between the two depths over +-3 degrees). Earlier sessions found ray texture too noisy per
  column; over +-3 degrees and between two depths it is not, at least on DUB_4.
- **Depth of a plate**: down to the seam (darkest grey 2-16 mm under the surface), to the air when the seam is an air gap
  (halfway to the seam's grey left a line of wood between plate and gap). The user's plate bottoms are 0.0 mm from it
  (median; 61 % within 1 mm, against 21 % for the old layer); their drawing noise is about +-1.5 mm.
- **Crack mouths** (`background.crack_mouths`): a crack reaching the surface left its last 2-5 mm (the open mouth) as
  Background, since the mouth air joins the outside and the void step calls it under-bark or surface air. In the polar
  frame the mouth is the air above the crack's top, followed upward through air and widening at most 30 degrees; a gap
  under a plate that the crack opens into becomes Crack only over the crack's width (the user's lines across it).
  The frame's outline comes from the log mask with its cracks, closed over 8 mm: the mask leaves a wide crack and
  its notch out, so the outline dipped into the notch and the mouth stopped short of the lips (DUB_13 #5, where the
  user's click of 26 Oct had filled the mouth up to the lips).
- **A new rule before the pins can undo a pin.** Crack mouths made the middle of DUB_13's drawn mouths Crack, so
  the crack lines of round 3 found their points already Crack and stopped taking the air beside them: 0.82 cm³
  of the user's mouths went back to Background. Fixed in `pins._rule` (a crack line on a Crack mouth still takes
  the clear air beside it, `_mouth_air`); the rest, a click's along the log, showed that the rule itself missed the
  mouth's tip between the lips (fixed in `background.crack_mouths`, above). Then DUB_16 #34 (a wood area over the
  dim wedge beside a mouth, and a wood line whose points slipped into the air) showed the general fix: the pins
  read the labels without the new rule's voxels (`pins.apply(mouths=...)`), so every earlier drawing does what it
  did, and the mouths come back where the pins left Background. Do the same for any new rule that runs before
  the pins. After any new rule, compare each log's `pins.json` with the previous round's (records whose rule,
  voxels or label changed; pins that held and no longer do), and look at every `x->0` change no pin explains.
- Insect spots and short galleries the user circled (26 pins) stay local fixes: round 3 showed no pocket rule separates
  them from thousands of look-alikes.
- `insect_check.py` and the round-3 QA scripts hard-code `~/rv4` or read `FINAL_RUN_HOME`: copy them per round (the round-4
  pilot was cancelled and resubmitted before its insect check would have written into round 3's QA folder).
- The VPN drops while waiting on long jobs (DNS failures from ssh); a waiter loop must reconnect, or check by hand.

## Review 2, round 5 (2026-11-14/15): the user's 106 drawings of 12-14 November

106 new pins on DmXb (release "2026-11-12": DUB_36 46, DUB_40 41, DUB_39 18, DUB_4 1), raw dump
`data/annotation/human_review2/raw_2026-11-14`, targets `pins_2026-11-14.json` (all 953). Spec
`docs/superpowers/specs/2026-11-14-round5-design.md` (with a Calibration section), plan `docs/superpowers/plans/2026-11-14-round5.md`.
Cluster run home `~/rv7/` (code tarball `~/rv7/code`, backups `final_before/` = the 2026-11-12 state, scripts `run/`).

- **Calibrate on the drawings before coding a rule** (`scripts/review2/round5_probe.py`, `round5_porosity.py`,
  `round5_knot_probe.py`). Two of the four spec rules turned out not to reach what the user drew: DUB_36's "the cracks
  here are rot" are crack networks of 100-280 cm3 in a decayed knot with no rot label near (3-10 % within 2 mm), and no
  CT measure separates them from real cracks (porosity, crack share, darkness all overlap the user's crack drawings on
  DUB_13); DUB_39's knot over the stripe was "deep" for the 8 mm zone. The knot probe (the category of `near_bark` each
  drawn voxel falls into) showed the fix was the stripe logs' zone (12/14/14), not a new rule.
- **Closed pockets are a defect** (`voids` step 4, the user's answer "pockets yes, gap no"): judged on the air left after
  the dim-tissue split, not on the walled component (that skipped DUB_16's band split). A piece wider than 6 mm at one
  depth under the surface is a gap (`pocket_gap`; `along_surface`'s PCA misreads short curved gaps). Air running into
  the first/last slice or label 7 is not a pocket (gold parts are crops). Pockets do not seed `reconcile.grow` (on DUB_4
  they grew into 4x their volume of the dried band) and are hidden from the pins like the crack mouths
  (`pins.apply(pockets=...)`), restored except inside the user's wood and bark areas.
- **Cracks in rot** (`reconcile.crack_to_rot`): per voxel within 2 mm of rot; judged on the labels given (rot made from
  one speck chained into the next, order-dependent, before the review).
- **Knot specks** (`knot.near_bark`, PARAMS SPECK_*): pieces the SMALL_MM rule kept go when small or shallow, whole.
  `knot.revision` changed with PARAMS; `knot_review.effective` falls back to the decision on the earlier revision, so
  apply/leave decisions stand. The old "epicormic knots are real" test now expects wood (the user's #97).
- **A drawn knot grown along the log flooded** (`pins.grow_knot`): 117-353 cm3 from earlier knot areas on DUB_13/15/36,
  then speckled discs on DUB_36 #89 (tissue beside decay barely brighter than wood). It now runs only for `scope: "log"`
  and is limited (floor, 2x widening, thin-arc stop, 40 mm); no pin has that scope in this release. Do not grow from
  a threshold near the wood grey.
- **The learned appearance filter** (`annotation/appearance.py`) is built and tested but used on no log: at most 4 knot
  drawings per log. It needs about 20 drawings of each side on a log.
- **Page**: hold Space for the old labels (V labels), earlier pins editable (the user's class wins over Claude's reading),
  plane drawings as dashed strips on the cross-section, "Where to look" from `render.disagreement_blobs`.
  Headless check `scratchpad/pagetest/test_page5.py` (inject pins into localStorage `oak-review2-<release>-pins`).
- The fresh whole-branch review found five real bugs the unit tests missed (grow along a band, chaining, open-ended
  air, half specks, pins reading pockets); the pilot on 4 logs found two more (floods, pocket growth). Run both before
  any release.

## Review 2, round 6 (2026-11-17/18): the user's 271 drawings of 15-17 November

271 new pins on DmXb (release "2026-11-14": DUB_23 110, DUB_25 38, DUB_26 36, DUB_28 35, DUB_35 13, DUB_24 10, DUB_30 9,
DUB_27 8, DUB_31 6, DUB_34 4, DUB_29 2), raw dump `data/annotation/human_review2/raw_2026-11-17`, targets
`pins_2026-11-17.json` (all 1,224; DUB_24 #2 was edited Crack -> Insect on the page). Spec with calibration
`docs/superpowers/specs/2026-11-17-round6-design.md`. Cluster run home `~/rv8/` (code tarball `~/rv8/code`, backups
`final_before/` = the 2026-11-14 state, scripts `run/` copied from ~/rv7 with rv7 -> rv8).

- **Crops first, per pin** (scratchpad `r6crops.py`: the page's own images, CT | labels, cropped around each part of
  each pin; `r6radial.py` for plane drawings): five ideas in an hour, and one log's 110 pins were one idea (galleries).
- **The drawn bottom against the line, per column, held out by stretch** (`round6_probe.py ramp`): a constant offset
  per log beat a grey-fraction boundary on every log. The user's bark on DUB_23/24/27/28/31/34 includes the inner bark.
- **A 3-D component test cannot see galleries that join a network**: on DUB_23 the holes joined the furrow air and the
  gap under the bark into components of hundreds of cm3 (`round6_probe.py voids`: "box edge"). Per cross-section they
  are small enclosed holes (`voids.galleries`). Dry-run a new void rule on all 31 released logs and look at crops of
  random hits on logs the user never marked (`round6_galleries_dry.py`, `round6_gallery_samples.py`) before the
  pilot: the first version also took specks and slits in the outer bark.
- **Plane drawings cover 3 mm**: the user samples a bare stretch plane by plane (DUB_30, 11.25 degrees apart) and
  expects the stretch fixed (`pins._between_planes`).
- **Pilot misses became rules, not exceptions**: a Crack pin over a cavity the gallery step made Insect (the pins now
  read such pieces as Crack: `gallery_crack`), insect lines along faint grey tunnels (a fallback takes the voxels
  beside the points darker by DARK_CRACK), galleries 2-4 mm into bark plates (GAL_WOOD_MM 2).
- **Audit every log, not only the drawn ones** (`scripts/review2/audit_logs.py`, `crops_at.py` with `bZ` boundary
  and `aZ:DEG` points): what the user corrected on a few logs was there on others. A presence model pooled over the
  drawn columns of six logs flagged bare stretches on DUB_9/20/8 (never drawn on); crops showed the gap step of round 2
  had painted bark over bare wood. Validate a pooled model on what it was not fitted on: held out by log, on the
  user's own clicks of earlier rounds (`round6_presence.py pins`), and leave out the families where it fails (stripe
  logs: 0.38/0.69).
- **Both models agree and the label differs** is the most useful audit list: it found the 153 insect keeps the
  insect/crack rule overruled (an open point since 2026-10-29) and the knot pieces; most of its crack volume is the
  crack redraw and crack-in-rot, by design.
- **Speckle**: thousands of knot pieces under 5 mm3 on the stripe logs (fragments of the removed stripe) and insect
  scatter around galleries; `reconcile.tissue_specks` (step 7).
- Seen, not changed: thin bright radial lines (pin knots or broad rays) are Knot on some logs (DUB_8) and wood on
  others (DUB_12/21/22); a conical knot at the surface of DUB_13 (381,133,560) the knot step removed; a small knot at
  DUB_21's pith (233,250,938). Listed for the user.

## Round 9 (2026-12-01): Claude's own review of every log

No new drawings; the author asked for a review of all logs, fixes, missing labels added by hand, a better labelling
interface, and noted that DUB_18 was "missing half of the bark somewhere in the middle". Cluster run home `~/rv12/`
(code dirs `code`, `code_b`, `code_c`; scripts in the repo under `scripts/review2/r9/`).

- **Per-slice "largest piece" struck again, in the bark layer itself.** `bark/surface.slice_geometry` builds each
  slice's layer from the largest piece of material; where a crack through the pith splits the section (DUB_18 z1278-1521,
  58 slices that come and go along the log) the other half was OUTSIDE, its bark became wood, and the bark ran down
  the split's face. The background step had long joined such pieces for the log mask (`log_slice`), the layer never
  did. `bark.refine` now joins split-off parts (>= 5,000 mm2 and >= 10 mm thick: a bark plate is never that thick)
  before refining and fills their missing line from unsplit neighbours (`split_pieces`, `fill_split`). Rebuilding the
  approved layer (`annotate bark`) was not an option: it would void the author's line choices.
- **Find a reported problem by measuring it on every log.** `scripts/review2/bark_coverage.py` (bark within 6 mm of the
  outline, per slice and degree) found DUB_18 only after its hole test allowed holes that come and go (bark on >= 80 %
  of one side's 20 mm window and >= 50 % of the other's) and per-slice drops below 80 % of the local median. The
  `valid_range.json` per-slice areas show split sections too (area halves).
- **Specks are the noise left by rules that run after the speck rules.** The seam rule (round 7) left ~6,500 air specks
  per seam log; insect pins, acting within their reach, left crack remnants touching the new insect (DUB_14 133). Both
  are now cleaned after their step (`seam.SEAM_MIN_MM3`, `reconcile.after_pins`, never a pinned voxel). Check specks
  per class after any new step (`scripts/review2/r9/specks.py`, audit_logs.py speckle).
- **Claude's manual labels are exact edits, not pins** (`annotation/edits.py`, `configs/edits.json`): component, box
  and area (frames interpolated by signed distance) ops, restricted by class and CT window, each with a reason, before
  the author's pins; "undone" ids (the author's Undo on the page, db collection `claude`) are skipped. Dry-run each on
  the release with `r9/edits_dry.py`, render before/after with the review service (`labels_dir`), then add it.
- **Review workflow that worked:** one sheet per log (6 sections + 2 planes, `r9/ov_sheet.py`) for gross errors; zoom
  crops with a voxel grid (`r9/grid.py`) and `r9/locate.py` (pieces on a slice, a 3-D component's extent, the pins
  near) for coordinates; detectors for what the eye misses (`r9/dark_wood.py`: decayed tissue left as wood; it found
  DUB_35's pocket again on its own). Most "boxes" in planes along the log are radial cracks lying in the plane, and
  most model-agree disagreements are conventions or the author's pins: check before calling them errors.
- The render service (sawmill-layers `scripts/review_kit/serve.py`) stops after 2 days; restart it with
  `sbatch ~/val/code_saw/scripts/review_kit/serve.sbatch`. Its stock client hangs when the VPN drops; use
  `scripts/review2/r9/rq.sh`, which reconnects while waiting.
- The render service caches volumes by path (case, release, labels_dir), not by file time: after a rebuild, a crop
  with the same `labels_dir` can show the earlier build (rendered in under a second). Change the path string
  (`./data/...`) to force a reload.
- Never name a script after a standard-library module: `scripts/review2/r9/numbers.py` shadowed `numbers` for every
  script in that folder (numpy failed to import; six log rebuilds died in 3 s, and the "FAILED" was easy to miss among
  the finished logs). Grep the logs for `Traceback` after every array.
- Order-dependent edits: an exact edit dry-run on the release must run at the same point of the build as the release's
  labels, i.e. after the pins (round 9: before the pins DUB_35's pocket joined 35 cm3 and its cap skipped it). The
  background step's split-piece undo was written for whole-piece fragments; a real bark ring on a split half is not one.
- `srun` for a quick look must exclude the render service's node (when any of your jobs ends on a node, your other
  processes there die): `--exclude=<service node>,cf-prod-node-038`.

## Round 10 (2026-12-02): six pins on DUB_36, a second review of every log

The author drew #140-#145 on DUB_36 (draft page 3PBst, dthub account), asked for #145 ("seems off") and the balance of
crack and rot on DUB_36 to be checked, then a careful review of every log; later "from DUB_36 delete the pin 116". Run
home `~/rv13/` (code dirs `code_l` .. `code_n`; scripts `scripts/review2/r10/`).

- **What the author saw is what the pins must read.** Every rule added before the pins changes the labels the earlier
  pins were drawn on. Voxels a round-10 rule took from Healthy wood (rot_zone's air pockets, voids.wood_air's insect)
  go into `seen_wood`: the pins read them as wood and they get their class back afterwards (`pins.apply(seen_wood=)`).
  Hidden as Background instead (the `pockets` mechanism, right for voxels that were Background), a hole under DUB_23
  #123's Bark area stayed Background. An earlier Rot click (DUB_36 #15) had found its voxel "already" Rot.
- **A rule that adds a class changes what later rules decide about the OLD labels.** wood_air filled the models' wood
  gaps in galleries along the log (DUB_17 z424-458, DUB_18); the gallery then touched a crack tip as one 18 mm object
  and `reconcile.unify_insect_crack` (Crack when >= 15 mm along the log) made the old insect Crack. Check the per-log
  transitions from the old classes (`insect_lost_vox`, 6->5, 6->1 in `rv13_apply.py`'s diff) after any new rule, and
  render the pieces (`~/wood-review/r10/pieces.py` lists them by transition).
- **A pin probed alone on the release is not the pin in the build.** #145's reading took 3,273 voxels on the release
  labels and 21 in the build: earlier Rot pins at the same junction had painted rot that cut the tissue at the click in
  pieces (later clean-up removes those cuts in the release). To see a pin in the build's state, monkeypatch
  `pins.apply` inside `_apply_case`, save a window and stop with SystemExit before anything is written
  (`~/wood-review/r10/p145_spy.py`, sbatch, ~80 min for DUB_36); then emulate fixes locally on the window.
- **Deleting a pin**: every pins_*.json export holds all pins of its page at the time and `pins.load` merges them, so a
  deletion is a tracked list, `configs/pins_deleted.json` (id, why); keep the pin's document under
  `data/annotation/human_review2/deleted/` and delete it from the page's db too (other pages, e.g. DmXb, still hold it).
- The author's "hints and marks" on a page can be pins, OK/Undo in db collection `claude`, `reviews`, or artifact
  comments: read all four (`ArtifactData list`, `ArtifactComments read`).
- The cpu partition gave only ten nodes to exclusive jobs on 2026-12-02: throttle an array (`scontrol update
  JobId=<id> ArrayTaskThrottle=9`) so the longest log (DUB_36, ~80 min) is not left for last.
- **A script's default round directory is a trap.** `insect_check.py` defaulted to `RUN_HOME=rv12`; `rv13_log.sh` did
  not set it, so round 10's insect QA was taken against the 11-26 labels and written over round 9's `~/rv12/qa`, and
  `~/rv13/qa` kept the first build's files (`rv13_post.sh` only fills missing ones). RUN_HOME is now required
  (`insect_check.py`, `pins_cmp.py`); `rv13_insect.sh` redid both. Check the timestamps of every QA file a summary reads
  against the last rebuild before quoting it.
- **Deleting a pin removes more than its drawn area.** #116's first area painted 44,473 voxels for a 9,841-voxel area
  on its plane (fills take the connected tissue around them); deleting it turned 600 voxels beside #100's line at
  z897-903 to wood. `pin_regress.py` finds such losses; check them against a build that keeps the pin
  (`~/rv13/d36_with116`) before calling them regressions.

## The Slicer edit mode (2026-12-12): the author fixes labels by hand

`scripts/slicer_edit.sh DUB_36` (docs/SLICER.md, "Editing labels"; `slicer/edit_labels.py`,
`slicer/wood_effects/RelabelPieceEffect.py`, `wood_seg.annotation.slicer_edits`). The author's edits are exact voxels in
`data/annotation/slicer_edits/<log>.npz` (+ `.json` summary), applied **last** in `cli._background_step` (after the
pins, Claude's edits and `reconcile.after_pins`); push them with `annotation_sync.sh push-slicer-edits` before a
rebuild, and check `background.json` "slicer_edits" (changed, partial, skipped) after it. They are not pins: never
reinterpret them, and a new rule cannot change them. Read the `.json` (changes, regions, session notes) to learn what
the author fixed and look for the same error on other logs.

Slicer facts found while building it (5.12):

- The release's seg.nrrd loads as **one shared layer whose label values are the class ids**, over exactly the CT's
  grid; `arrayFromSegmentInternalBinaryLabelmap` is a view (k, j, i) equal to SimpleITK's array of the file. After an
  in-place write call `image.Modified()` and every segment's `Modified()`, or the views do not redraw and undo breaks.
  An undo swaps the buffer: never keep the array across edits.
- A scripted Segment Editor effect is imported as a module **named after its folder**: a file in `slicer/` would
  replace Slicer's own `slicer` module. The class name must be the file name.
- The editor's "editable area" set on the node before its masking combo is filled is reset to Everywhere; set it
  after the widget is set up, and again on each class change (`_apply_masks`).
- Slicer binds Ctrl+S (Save Data), Ctrl+Z/Y (scene undo), Ctrl+W (close scene). An app-level event filter that
  accepts the ShortcutOverride event takes a key from them; QShortcuts with the same keys would be ambiguous.
- **A Python event filter left installed crashes Slicer at exit** (exit code 1, "exit abnormally"): remove it on
  `aboutToQuit`. The main window's close goes through Slicer's own questions ("save modified data?" would write
  into the release; after "are you sure?" -> No the scene was gone): the editor saves, ignores the close and quits.
- Undo/redo does not fire `SourceRepresentationModified`: mark the log unsaved on undo/redo too.
- Memory on DUB_36: 2.8 GB open, +0.42 GB per undo step (each holds a copy of the labels), 4 steps kept.

## Rounds 12 to 15 (2026-12-17 to 2026-12-24): voxel edits on top of the round-11 builds

- The rounds are exact voxel lists in `configs/edits.json` (`"op": "voxels", "stage": "final"`, files in `configs/edits/`). A
  voxel changes only while it has the class the list expects, so a stale list cannot overwrite a later decision.
- Round 13 is documented in `scripts/review2/r13/README.md`: what was found, what each automatic fix did wrong at first,
  and what is left to the author. Read it before writing another automatic label fix. Round 14 (`scripts/review2/r14/`) corrected
  four logs in small boxes from the reviewers' notes. Check the author's pins of a place before calling its label wrong.
- **Run `scripts/review2/r14/pins_held.py` before every release.** It compares every point the author pinned or drew in two label sets. Rounds 12 and 13
  had overwritten whole drawn defects (DUB_13, 27, 28, 35) without anyone noticing. **Then look at every lost place in the CT** (`scripts/review2/r15/lost15.py`,
  `lost_sheet15.py`): round 14 passed over "bark edges that moved a little", and round 15 found that the CT agreed with the author at nearly all of them.
- Round 15 (`scripts/review2/r15/README.md`) looked at all 31 logs. The unrolled bark map (`barkmap15.py`) shows false patches and slits at once. Bark or Wood cannot be
  told by grey alone on every log: a dried rim looks like bark on bare wood, porous bark looks like dry sapwood. View random places of a rule, weighted by volume, on each kind of log.
- Never let two of your jobs share the `amd` node, and look at the queue before you submit.
- The order matters: verdicts, fixes, one class per cavity, hand decisions, and the frame-to-frame smoothing always last.
- The author asked for "flawless" labels. No check here can show that. State the audited precision (2026-11-20) and
  say that rounds 12 to 15 were checked by AI review sessions only.
- To compare a rebuild with the reviewed state: `scripts/review2/r13/rebuild13.sh` (every log must print SAME).
