# Crack Labels from the CT Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Redraw every crack label from the CT (gap plus a one-voxel margin) with rule-based clean-up, first on the 21 annotated
parts to measure it (go/no-go), then on the 31 logs with a short review page.

**Architecture:** A new package `wood_seg/annotation/crack/`, where each module does one job: darkness against the local wood,
redraw from seeds, rules, writing codes into labels, and metrics. It is driven by `annotate crack`, `crack-eval` (Phase 1) and later
`crack-report` / `crack-apply` (Phase 2). The redraw writes a code volume (`crack/codes.nii.gz`), and applying it to labels is a
pure function. This mirrors bark's `layer.nii.gz` and `apply_layer`.

**Tech Stack:** numpy, scipy.ndimage, nibabel, typer; tests with pytest on synthetic volumes (no GPU, no poetry).

**Spec:** `docs/superpowers/specs/2026-10-11-crack-labels-design.md`

## Global Constraints
- Crack = gap (darkness ≥ 0.5 against the local wood) ∪ the centre line of sub-voxel cracks, plus a one-voxel in-plane margin.
- Darkness d = (w_local − CT) / (w_local − air); w_local = mean of non-dark material over about 10 mm in-plane × 4 mm along the
  log. The per-log `meta.json` "wood" value is never used (it is broken on DUB_24/28).
- Gap on a 3-slice mean; centre line on a 5-slice (2 mm) mean.
- Minimum crack: ≥ 10 mm along the log, unless it touches the first or last processed slice. Specks < 25 mm³ are dropped.
- Transverse network → Insect: ≤ 5 mm along the log, ≥ 15 mm across, sheet normal within 20° of the log axis (|cos| ≥ 0.94).
- Pith core → dropped: ≤ 6 mm across in every slice, centroid within 0.15 R of the log centre, ≥ 20 mm along the log.
- Gap under lifting bark → Background: crack voxels coded OUTSIDE in the bark layer, ≤ 25 mm below the outline, whose 2-D
  component has arc extent ≥ 2 × radial extent. Radial check mouths stay Crack.
- New crack voxels may overwrite Healthy wood, Background inside the envelope, Bark and Knot; never Rot, Insect or ignore (7).
- `data/raw/labels/` is never written. Gold v2 crack goes to `data/raw/labels_crack_v2/`, built from `data/raw/labels_bark_v2/`.
- Heavy work runs only via `sbatch` on `cpu` (≤ 16 GB). No agents, no GPU.
- Phase 2 starts only after the user's go on Phase 1's numbers.

## Review Focus
- **CT stored as uint8 (dub_3_part0):** air and wood levels come from the data, never assumed to be −1024 and −220. Test with a
  uint8 phantom in Task 1.
- **A crack crossing the part or scan boundary:** shorter than 10 mm inside the volume but real, so it must be kept (Task 3,
  `test_min_along_exempts_volume_ends`).
- **A crack inside a knot or touching rot:** crack may overwrite Knot, never Rot (Task 4, `test_apply_codes_protects_rot_insect`).
- **A log whose consensus labels air as Healthy wood (DUB_28):** the envelope comes from the CT, not the labels, so the redraw does
  not seed or grow in that air (Task 3, `test_redraw_ignores_air_outside_envelope`).
- **Seeds on a slice with no log** (scan ends, partial slices): the envelope is empty there and nothing is written (Task 3,
  same test).

---

## Phase 1: core and measurement on the 21 annotated parts

### Task 1: Darkness against the local wood

**Files:**
- Create: `src/wood_seg/annotation/crack/__init__.py`, `src/wood_seg/annotation/crack/darkness.py`
- Test: `tests/test_crack.py`

**Interfaces:**
- Produces:
  - `air_level(ct: np.ndarray, outside: np.ndarray) -> float`: the 5th percentile of CT where `outside` (strided sample).
  - `local_wood(ct, material, zooms, axis, air: float, win_mm=(10.0, 4.0), dark_frac=0.25) -> np.ndarray[float32]`.
  - `darkness(ct, wood, air) -> np.ndarray[float32]`.
  - `slab_mean(vol, axis, n) -> np.ndarray[float32]`.

- [ ] **Step 1: Write the failing tests**
  - `test_darkness_is_air_fraction`: wood −200, air −1000, CT −600 → 0.5; CT −200 → 0; CT −1000 → 1.
  - `test_local_wood_ignores_crack_and_dark_band`: a 40³ wood block at −200 with a dark plane (−900) and a slab at −450 (dried
    band) → `local_wood` within 5 % of −200 at the plane, and within 10 % of −450 inside the slab.
  - `test_darkness_on_uint8_ct`: the same phantom rescaled to uint8 (air 0, wood 180) gives the same darkness to 0.02.
- [ ] **Step 2:** Run `PYTHONPATH=src $VENV/bin/python -m pytest tests/test_crack.py -q`. Expected: ImportError.
- [ ] **Step 3: Implement.**
  - `local_wood`: global g = median of CT in `material`. Trusted = material & darkness against g < `dark_frac`. Then
    `uniform_filter(ct*trusted)/uniform_filter(trusted)`, with sizes from `win_mm` (in-plane on both in-plane axes, the along
    size on `axis`). Fall back to g where the trusted share is < 0.05.
  - `darkness` divides by `max(w − air, 1)`.
  - `slab_mean` is `uniform_filter1d(…, size=n, axis=axis, mode="nearest")`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(crack): darkness against the local wood`.

### Task 2: Centre line of thin cracks

**Files:** Create `src/wood_seg/annotation/crack/redraw.py`; Test: `tests/test_crack.py`

**Interfaces:**
- Produces: `ridge(d: np.ndarray, axis: int, d_min: float) -> np.ndarray[bool]`, which is True where d ≥ d_min and d is a local
  maximum across at least one of the four in-plane directions (0°, 90°, ±45°). Local maximum means ≥ both neighbours and > at
  least one of them. It works on 2-D and 3-D arrays; 3-D treats each slice along `axis`.

- [ ] **Step 1: Write the failing tests**
  - `test_ridge_marks_one_voxel_line`: a 2-D zero image with a straight 1-voxel line at 0.3 (horizontal, then diagonal) → `ridge`
    equals the line.
  - `test_ridge_ignores_flat_and_below_threshold`: a constant 0.3 plateau → no ridge. A line at 0.1 with `d_min=0.15` → no ridge.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement with `np.roll` shifts on the in-plane axes (edges: pad with −inf so borders never win).
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(crack): centre line of sub-voxel cracks`.

### Task 3: Redraw from seeds

**Files:** Modify `src/wood_seg/annotation/crack/redraw.py`; Test: `tests/test_crack.py`

**Interfaces:**
- Consumes: Task 1 and Task 2 functions.
- Produces:
  - `@dataclass Params: d_gap=0.5, d_line=0.15, margin_vox=1, corridor_mm=3.0, corridor_along_mm=10.0, gap_slices=3,
    line_slices=5, min_along_mm=10.0, speck_mm3=25.0, chunk=64`.
  - `envelope_and_material(ct, axis, zooms) -> (envelope: bool, material: bool, centre: (n,2) float, radius: (n,) float)`, per
    slice via `bark.surface.slice_geometry` (`log` = envelope, `material` = material). NaN centre and radius on empty slices.
  - `redraw(ct, seeds, envelope, material, zooms, axis, air, p=Params()) -> (core: bool, crack: bool)`. `core` is the gap ∪
    centre line kept before the margin; `crack` is after the margin and the size rules.

- [ ] **Step 1: Write the failing tests.** Phantom: a disc-shaped log (radius 60 voxels, 80 slices, spacing 0.77 × 0.77 × 0.4)
  of wood −200 in air −1000.
  - `test_redraw_thin_crack_is_three_voxels_wide`: a radial line, 1 voxel wide, at darkness 0.3 over all slices. Seeds are a
    5-voxel band offset by 1 voxel (CVAT style). Every processed slice gets crack exactly 3 voxels across the line (cross
    margin).
  - `test_redraw_wide_crack_is_gap_plus_margin`: a 4-voxel gap at darkness 1 → 6 voxels across.
  - `test_redraw_drops_seed_on_grey_wood`: a seed band on plain wood → crack empty.
  - `test_min_along_drops_short_and_exempts_volume_ends`: a dark line over 15 slices (6 mm) in the middle → dropped. The same line
    over slices 0–14 → kept.
  - `test_redraw_grows_along_log_within_corridor`: seeds on slices 20–40, a dark line on slices 10–60 → crack on slices 10–50
    (10 mm corridor along), none beyond.
  - `test_redraw_ignores_air_outside_envelope`: seeds placed in outside air and on an all-air slice → crack empty there.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3: Implement `redraw`.**
  - Process chunks of `p.chunk` slices along `axis`, with a halo of `max(line_slices, along window)` slices: d →
    gap = `slab_mean(d, gap_slices) ≥ d_gap`, line = `ridge(slab_mean(d, line_slices), d_line)`.
  - Corridor = seeds dilated in-plane by `ceil(corridor_mm / min(in-plane spacing))` cross iterations, then along `axis` by
    `corridor_along_mm`.
  - core = (gap | line) & corridor & envelope. Keep the 26-connected components that touch the seeds (dilated by 1).
  - crack = core dilated in-plane by `margin_vox` (cross), & envelope. Then drop components with along extent < `min_along_mm`
    (unless the bbox touches slice 0 or n − 1) or volume < `speck_mm3`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(crack): redraw cracks from seeds as gap plus margin`.

### Task 4: Rules and codes

**Files:** Create `src/wood_seg/annotation/crack/rules.py`; Test: `tests/test_crack.py`

**Interfaces:**
- Consumes: `redraw`, `envelope_and_material`.
- Produces:
  - `CODE_NONE, CODE_CRACK, CODE_INSECT, CODE_BACKGROUND, CODE_WOOD = 0, 1, 2, 3, 4`.
  - `transverse(core, zooms, axis) -> bool`: core components that are transverse networks (constants in Global Constraints).
  - `pith(core, zooms, axis, centre, radius) -> bool`: core components that are a pith core.
  - `under_bark_gap(crack, layer, envelope, zooms, axis, centre) -> bool`: voxels to Background (layer codes from
    `bark.layer`: OUTSIDE 0, WOOD 1, BARK 2).
  - `codes(labels, crack, insect_from, to_background, material, envelope) -> np.ndarray[uint8]`. Old crack voxels not in
    `crack` become CODE_WOOD on material inside the envelope, CODE_BACKGROUND otherwise. Old crack voxels within 2 voxels of
    `insect_from` become CODE_INSECT. `to_background` becomes CODE_BACKGROUND. `crack` voxels become CODE_CRACK.
  - `apply_codes(labels, codes) -> np.ndarray[uint8]`: removals first, then additions. CODE_CRACK writes only over {0, 1, 2, 4, 5};
    CODE_INSECT only over {1, 5}.
  - `crack_case(ct, labels, layer, zooms, axis, p=Params(), extra_seeds=None) -> (codes, stats: dict)`. Seeds = labels == 5,
    plus longitudinal insect pieces (insect components touching crack, ≥ 15 mm along or with sheet normal |cos| ≤ 0.5 to the
    axis), plus `extra_seeds`. Then: redraw → drop pith → transverse to insect → under-bark gap → codes. `stats` holds voxel
    counts per rule and the crack volume before and after (mm³).
- [ ] **Step 1: Write the failing tests.**
  - `test_transverse_network_goes_to_insect`: a dark branched sheet in 4 slices spanning 40 mm, seeded as crack → its old crack
    voxels are coded CODE_INSECT, with no CODE_CRACK there.
  - `test_pith_core_dropped_but_attached_check_kept`: a dark tube 4 voxels across at the centre over 80 slices → no crack. The same
    tube with a radial line attached → crack kept.
  - `test_under_bark_gap_is_background_mouth_is_crack`: a layer with a 6-voxel bark ring, a tangential air sheet just inside it (seeded
    crack) → background. A radial air wedge through the bark to the outline → stays crack.
  - `test_apply_codes_protects_rot_insect`: `apply_codes([1, 3, 6, 5, 5, 2], [1, 1, 1, 4, 3, 1]) == [5, 3, 6, 1, 0, 5]`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement. Sheet normal = the smallest-variance eigenvector of the component's voxel coordinates in mm (as in
  the study's `pca_features`). The under-bark test runs per slice on 8-connected 2-D components of the candidate voxels: radial
  extent = max r − min r, arc = Δθ · mean r.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(crack): rules (pith, transverse networks, gap under bark) and label codes`.

### Task 5: Metrics

**Files:** Create `src/wood_seg/annotation/crack/metrics.py`; Test: `tests/test_crack.py`

**Interfaces:**
- Produces:
  - `scores(pred: bool, gold: bool, zooms, axis) -> dict`. Poolable counts:
    `{"dice": [tp, fp, fn], "nsd1": [ok, total], "cl": [skelP_inG, skelP, skelG_inP, skelG]}`. NSD uses 1 mm on the 26-border
    voxels, and clDice uses 2-D skeletons per slice.
  - `summarize(counts_list) -> {"dice", "nsd1", "cldice"}`.
- [ ] **Step 1: Write the failing tests.**
  - `test_scores_identical_masks`: all three = 1.
  - `test_scores_one_voxel_shift`: a 3-voxel band shifted by 1 in-plane voxel (0.77 mm) → nsd1 == 1, dice < 0.8.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement, porting the study's `crack_eval.py` logic (cropped to the bbox of pred | gold, padded by 3).
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(crack): crack metrics (Dice, surface Dice 1 mm, clDice)`.

### Task 6: `annotate crack --gold` and `annotate crack-eval`

**Files:**
- Create: `src/wood_seg/annotation/crack/commands.py`
- Modify: `src/wood_seg/annotation/cli.py` (register next to bark)
- Create: `scripts/submit_crack.sh`
- Test: `tests/test_crack_commands.py`

**Interfaces:**
- Consumes: `crack_case`, `apply_codes`, `scores`, `summarize`; `bark.commands.jobs(..., gold=True)`; `cli._held_out_prediction`,
  `cli.PAIR`; `postprocessing.rules.postprocess`; `consensus.majority_vote`.
- Produces:
  - **`annotate crack --gold [--index i | --only case]`:** reads `labels_bark_v2/<case>` and `gold_bark/<case>/bark/layer.nii.gz`.
    Writes `gold_crack/<case>/crack/codes.nii.gz`, `stats.json` and `labels_crack_v2/<case>.nii.gz`.
  - **`annotate crack-eval [--index i | --only case]`:** for one part, model seeds = the held-out consensus (postprocessed voters),
    redrawn the same way. Writes `gold_crack/<case>/crack/eval.json` with `scores` for (a) raw consensus vs raw CVAT and (b)
    redrawn model vs gold v2, plus 1 random crop PNG of each kind (cross-section: CT, CVAT outline, gold v2, model v2).
  - **`annotate crack-eval-report`:** pools per log and writes `gold_crack/report.html` (table + up to 20 crops) and `report.json`.
  - **`scripts/submit_crack.sh`:** array on `cpu`, 16G, 1 h. Env `GOLD=1` → `crack --gold`; `EVAL=1` → `crack-eval`.
- [ ] **Step 1: Write the failing test.** `test_crack_gold_writes_v2` runs `crack --gold --only P` on a tiny phantom tree in
  `tmp_path` (images, labels_bark_v2, gold_bark layer) through `CliRunner`. It asserts `labels_crack_v2/P.nii.gz` exists,
  `data/raw/labels` is untouched, and its non-crack, non-insect voxels equal the input's.
- [ ] **Step 2:** Run the test. Expected: FAIL.
- [ ] **Step 3:** Implement the three commands and the script, with option names and defaults following `bark.commands`.
- [ ] **Step 4:** Run the full local suite:
  `PYTHONPATH=src $VENV/bin/python -m pytest tests -q -p no:cacheprovider --ignore=tests/test_smoke_pipeline.py --ignore=tests/test_losses.py`.
  Expected: all pass.
- [ ] **Step 5:** Commit `feat(crack): gold v2 crack labels and the held-out measurement`. Push the `crack-labels` branch.

### Task 7: Run Phase 1 on the cluster and report (the go/no-go gate)

- [ ] **Step 1:** On the cluster: `git fetch && git checkout crack-labels`. Test on one part first:
  `GOLD=1 sbatch --array=15 scripts/submit_crack.sh` (dub_3_part0, uint8 CT). Check its log and `stats.json`.
- [ ] **Step 2:** Run `GOLD=1 sbatch --array=0-20%6 scripts/submit_crack.sh`, then `EVAL=1 sbatch --array=0-20%6
  --dependency=afterok:<id> scripts/submit_crack.sh`, then `crack-eval-report` (sbatch --wrap).
- [ ] **Step 3:** Pull `gold_crack/report.html` and the crops. Look at the crops yourself first, then tune `d_line` (try 0.10, 0.15
  and 0.20) only if the crops show missed or spurious centre lines. Report to the user per log: Dice, surface Dice at 1 mm and clDice
  before and after, crack volume before and after, and the 20 crops. Against the spec's bar: ≥ 18/20 crops follow the gap, and no
  log's clDice is worse except dub_5. **Stop here for the user's go.**

## Phase 2: the 31 logs (go given by the user, 2026-10-12)

### Task 8: Detector candidates (possible misses) — `crack/candidates.py`
- `radial_lines(d, axis, centre, d_min, reach=2) -> bool`: per slice, d ≥ d_min and a local maximum along the tangential direction
  (perpendicular to the radius from the slice centre), ±reach voxels, above at least one direct neighbour. Rings run along the
  tangent, so they are never a maximum along it.
- `misses(ct, labels, layer, envelope, material, zooms, axis, air, centre, p=Params(), d_line=0.3, top=3) -> (cand: uint8 volume,
  rows: list[dict])`: candidates = (gap in the 3-slice mean | radial_lines of the 5-slice mean) inside the envelope. Exclude labels
  {2, 3, 5, 6, 7} dilated by 2 voxels in-plane, and the bark zone (layer BARK dilated by 4 mm). Keep components ≥ 10 mm along the log
  (or touching an end) and ≥ 25 mm³. Rank by along_mm × mean darkness and keep the top `top`, numbered 1..top in `cand`. Each row
  is {id, k, mm3, along_mm, cross_mm, c, mean_dark, score}.
- Test `test_misses_finds_an_unlabelled_radial_crack_not_rings`: rings (d 0.25), a labelled crack, and one unlabelled radial line
  (d 0.35 over 40 slices) give exactly one candidate, on that line.

### Task 9: `annotate crack` on the logs, decisions, review page
- `crack_case(..., keep_crack=None)`: components overlapping `keep_crack` are exempt from the transverse→insect rule.
- `decisions.py`: `read_docs(human_dir) -> list` (kind "crack", oldest export first), and
  `log_decisions(docs, case, rev) -> {"status": open|approved|flagged, "note": str, "candidates": {id: keep|delete},
  "reversal": accept|reject}`. The latest export wins, and docs whose `revs[case]` differs from `rev` are ignored.
- `annotate crack --index i | --only LOG` (no --gold) runs on `final/<log>.nii.gz` with `bark/layer.nii.gz`. Extra seeds are the kept
  candidates of the previous revision; `keep_crack` is the user's 6→5 relabelled components when that log's reversal was rejected.
  It writes into `crack/`: codes.nii.gz, stats.json, candidates.nii.gz, candidates.json, reversals.json (the user's 6→5 relabels
  now coded Insect), qa.png (unrolled cylinders at 0.3/0.55/0.8/0.95 R plus 3 polar strips, old vs new outline), spot_*.png (6 crops
  where the redraw changed most), cand_*.png. Revision = sha1(codes.nii.gz)[:12].
- `annotate crack-report` writes `data/annotation/crack_review/` (index.html from `crack/crack_page.html`, tasks.js, img/). Per
  log: the QA image, approve/flag with a note, candidates keep/delete (default: not added), the reversal accept/reject (default
  accept), and spot crops. The export has kind "crack", with revs, logs, notes, candidates and reversals.
- Tests: rev binding in `log_decisions`; the report writes index.html and tasks.js listing logs, candidates and reversals.

### Task 10: `crack-apply` and `_apply_case`
- `crack-apply --index i`: if the log's decisions keep a candidate or reject the reversal, rerun the redraw with them. Then write
  `crack/status.json` {"applied": true, "rev", "status", "kept", "reversal"} and run `_apply_case`.
- `_apply_case` applies `crack/codes.nii.gz` after `apply.build` and before the bark layer, **only if status.json says
  applied**. Any rebuild by another session then leaves cracks untouched until the user's review has been applied.
- `scripts/submit_crack.sh`: no flag → `crack --index`; `APPLY=1` → `crack-apply --index`. `annotation_sync.sh`:
  `pull crack_review` and `push-crack FILE` (→ data/annotation/human_crack/).
- Tests: codes present but not applied → final unchanged; applied → crack written, insect human decisions preserved.

### Task 11: Docs
Write the definitions into `docs/ANNOTATION_GUIDELINE.md` (Crack, the bark-gap convention, transverse networks = Insect). Add the
commands to `docs/AGENTIC_ANNOTATION.md`. Add the lessons to `docs/AGENT_NOTES.md` and `docs/DEFECT_ANNOTATION_GUIDE.md`.
