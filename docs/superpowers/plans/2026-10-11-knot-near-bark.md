# Knot Labels Near the Bark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove false knot bands under the bark and keep real branch stubs as Knot inside the bark layer, gated by a per-log user review.

**Architecture:** A per-slice radial-run rule in the bark frame (`annotation/knot.py`) gives a band mask and a stub mask. `_apply_case` runs it between component decisions and the bark layer, for approved logs only. `apply_layer` takes a keep mask. A command writes per-log reports and images, and a static page collects approvals.

**Tech Stack:** numpy, scipy.ndimage, typer, matplotlib, the existing bark modules (`bark/layer.py`, `bark/polar.py`, `bark/pipeline.slice_of`).

**Spec:** `docs/superpowers/specs/2026-10-11-knot-near-bark-design.md`

## Global Constraints

- Thresholds (defaults until Task 1 tunes them): `Z_BAND_MM = 4.0`, `D_KEEP_MM = 10.0`, `D_STUB_MM = 6.0`, `GAP_MM = 1.0`, step 0.25 mm, direction smoothing σ = 1 mm.
- Layer codes stay `OUTSIDE, WOOD, BARK, UNTOUCHED = 0, 1, 2, 3`; UNTOUCHED slices are never changed.
- Consensus, components and component ids never change; human decisions stay keyed `<log>|<class>|<k>`.
- Human keeps of Knot are exempt from the band rule and are in the stub mask.
- Nothing is written to `final/` or `data/raw/labels_bark_v2/` before the user's knot review; logs without an approved knot review are assembled exactly as today.
- Revision = first 12 hex of sha1(json(thresholds, sorted keys) + sha1 of `bark/layer.nii.gz`).
- Heavy work only through `sbatch` on `cpu`, excluding `cf-prod-node-013`. No agents, no GPU.
- Volumes are Fortran-ordered: slice with `bark.pipeline.slice_of`, never `np.take`.

## Review Focus

- Slices with no WOOD pixels at all (a scan end inside the valid range): the rule must leave them unchanged, not crash on an empty EDT. Test in Task 2.
- A knot that touches the bark layer on a log without bark ("no bark" sectors, depth 0): no band removal where there is no layer, since `s` measures distance to air. Expected: the band rule only fires within `Z_BAND_MM` of BARK pixels. Test in Task 2.
- Two knots side by side under the bark, one deep, one band: only the band goes. Test in Task 2.
- A human keep that also lies in the band zone keeps every voxel. Test in Task 3.
- A log reviewed as "leave as is" assembles exactly like master. Test in Task 3.

---

### Task 1: Real slices and thresholds (spike)

**Files:**
- Create (scratch, not committed): `~/knot_diag/slice_dump.py` on the cluster, local analysis notebook-free scripts in the session scratchpad.

- [ ] **Step 1:** Dump 12 axial slices each (spread over the valid range) to `.npz`: CT, pre-layer labels (decisions merged and built as in `_apply_case`), bark layer, human-keep mask; for annotated parts also CVAT labels and the held-out 2-model vote. Logs: DUB_2, DUB_13, DUB_22, DUB_35, DUB_39; parts dub_37_part1, dub_11_part3, dub_11_part4, dub_37_part3, dub_1_part2, dub_5_part0.
- [ ] **Step 2:** Run the Task 2 functions on them; render the unwrapped bark frame with bands removed and stubs kept; look at every slice.
- [ ] **Step 3:** On the annotated parts, measure the share of CVAT knot 0–4 mm under the bark that the band rule removes (target ≤ 5 %) and how much CVAT knot inside the layer the stub rule keeps. Fix the thresholds; record them in the spec if they change.

### Task 2: The rule (`annotation/knot.py`)

**Files:**
- Create: `src/wood_seg/annotation/knot.py`
- Test: `tests/test_knot.py`

**Interfaces:**
- Produces:
  - `KNOT = 2`; constants from Global Constraints; `PARAMS: dict` of them.
  - `signed_depth(layer2d: np.ndarray, sp: tuple[float, float]) -> np.ndarray` (mm, >0 in WOOD, ≤0 elsewhere; NaN on UNTOUCHED).
  - `run_depth(knot2d: np.ndarray, s: np.ndarray, sp, pixels: np.ndarray) -> np.ndarray` (deepest `s` on the knot along the inward run from each (row, col) in `pixels`).
  - `slice_masks(labels2d, layer2d, sp, protect2d=None, params=PARAMS) -> tuple[np.ndarray, np.ndarray]` = (band, stub) bool masks.
  - `near_bark(labels, layer, axis: int, spacing, protect=None, params=PARAMS) -> tuple[np.ndarray, np.ndarray, dict]` = (labels with bands → `LABEL_WOOD`, stub mask, stats dict with voxel counts `band`, `stub`, `protected`).
  - `revision(layer_path: Path, params=PARAMS) -> str`.

- [ ] **Step 1:** Implement the functions (written against the Task 1 slices first, per the spec).
- [ ] **Step 2:** Write `tests/test_knot.py` on synthetic 2-D slices (disc log, 5 mm bark ring as layer BARK):
  - `test_radial_knot_crossing_bark_is_stub`: a 4 mm wide radial bar from 30 mm deep through the bark → `band` empty, `stub` covers the bar inside the bark.
  - `test_tangential_band_under_bark_is_removed`: a 3 mm thick arc at s ∈ (0, 3] → all in `band`.
  - `test_bark_knot_without_continuation_not_stub`: knot only inside the bark ring → `stub` empty.
  - `test_band_next_to_deep_knot`: the arc plus a radial bar touching it → arc pixels farther than 2 mm from the bar in `band`, bar pixels not.
  - `test_protected_pixels_are_never_band_and_always_stub`.
  - `test_no_bark_no_band`: same arc with no BARK pixels (layer WOOD up to the air) → `band` empty.
  - `test_untouched_and_woodless_slices_unchanged`: layer all UNTOUCHED, and layer with no WOOD → both masks empty.
  - `test_near_bark_volume_counts`: two slices along axis 0 → labels changed only at `band`, stats counts match.
- [ ] **Step 3:** Run `PYTHONPATH=src python -m pytest tests/test_knot.py -q` → all pass.
- [ ] **Step 4:** Commit `feat(knot): radial-run rule for knot bands and stubs near the bark`.

### Task 3: Assembly (`apply_layer` keep mask, human keeps, approval gate, gold v2)

**Files:**
- Modify: `src/wood_seg/annotation/bark/layer.py` (`apply_layer`, `write_gold_v2`)
- Modify: `src/wood_seg/annotation/apply.py` (new `kept_mask`)
- Modify: `src/wood_seg/annotation/cli.py` (`_apply_case`)
- Create: `src/wood_seg/annotation/knot_review.py` (reading approvals)
- Test: `tests/test_knot.py`, existing `tests/test_bark_layer*.py`

**Interfaces:**
- Consumes: `knot.near_bark`, `knot.slice_masks`, `knot.revision`.
- Produces:
  - `apply_layer(labels, layer, case="", keep=None)`: where `keep` is set, labels keep their value inside the layer.
  - `write_gold_v2(label_path, layer, affine, out_dir)`: computes the stub mask on the CVAT knot (no band rule) and passes it as `keep`.
  - `apply.kept_mask(voters, records, decisions, cls, sources=("human",)) -> np.ndarray`: the voxels `build` writes for keep decisions of *cls* from those sources.
  - `knot_review.HUMAN = Path("data/annotation/human_knot")`; `knot_review.read_docs(human) -> list[dict]` (kind `"knot"`, sorted by `exported_at`); `knot_review.state(docs, case, rev) -> str | None` (`"apply"`, `"leave"` or None; another revision does not count).
  - `_apply_case`: when `state(...) == "apply"`, runs `near_bark` with `protect=kept_mask(...)` and passes the stub mask to `apply_layer`; otherwise unchanged.

- [ ] **Step 1:** Tests: `test_apply_layer_keep_mask`, `test_kept_mask_matches_build_keeps`, `test_human_keep_in_band_zone_survives`, `test_state_ignores_other_revision`, `test_leave_assembles_like_master` (synthetic case dir through `_apply_case`), `test_gold_v2_keeps_cvat_stub`.
- [ ] **Step 2:** Run them → fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `tests/test_knot.py` and the full suite → pass.
- [ ] **Step 5:** Commit `feat(knot): knot step in the assembly, gated by review; stubs in gold v2`.

### Task 4: Command, images, review page

**Files:**
- Create: `src/wood_seg/annotation/knot_commands.py` (registered like `bark/commands.register`), `src/wood_seg/annotation/knot_page.html`, `scripts/submit_knot.sh`
- Modify: `src/wood_seg/annotation/cli.py` (register), `scripts/annotation_sync.sh` (`push-knot FILE`, `pull-knot-review`)
- Test: `tests/test_knot.py`

**Interfaces:**
- Consumes: `bark.commands.jobs`, `_select`, `knot.near_bark`, `apply.kept_mask`, `polar.frame` / `polar.unwrap`, `BarkResult`.
- Produces:
  - `wood-seg annotate knot [--gold] [--index i | --only CASE]` → `<case_dir>/knot/report.json` (`rev`, `params`, `stats`, `by_depth`, `restored_keeps`), `knot/strips.png` (six slices, unwrapped 6 mm above to 20 mm below the reference; removed bands red, kept stubs green, remaining knot outline magenta), `knot/spot_*.png` (≤ 4: axial crop 40 × 40 mm around the largest band and stub pieces). Gold: also `knot/gold.json` with knot Dice vs gold v2-with-stubs before/after and the CVAT share removed.
  - `wood-seg annotate knot-report` → `data/annotation/knot_review/index.html` + `tasks.js` + `img/`.
  - Export doc: `{"kind": "knot", "exported_at": ISO, "revs": {case: rev}, "logs": {case: "apply" | "leave"}}`.
  - `scripts/submit_knot.sh`: array over logs (`GOLD=1` for parts), `cpu`, 40 G, 1 h, `--exclude=cf-prod-node-013`; honours `CODE=<path to a checkout>` by putting `$CODE/src` first on `PYTHONPATH`.

- [ ] **Step 1:** Test `test_report_doc_roundtrip` (report.json fields, rev matches `knot.revision`).
- [ ] **Step 2:** Implement command, images, page (bark page pattern: per log proposal "apply", strips, spots, apply / leave buttons, export, import), sync and submit scripts.
- [ ] **Step 3:** Run the full suite → pass. `bash -n scripts/submit_knot.sh scripts/annotation_sync.sh`.
- [ ] **Step 4:** Commit `feat(knot): annotate knot / knot-report, review page, submit and sync scripts`.

### Task 5: Runs

- [ ] **Step 1:** Push the branch. The cluster repo `~/wood-defect-seg` is shared with other sessions' running jobs, so never switch its branch: `git fetch && git worktree add ~/wood-defect-seg-knot knot-bark`, and run from `~/wood-defect-seg` (data paths, poetry env) with `PYTHONPATH=$HOME/wood-defect-seg-knot/src` so the branch's code is imported.
- [ ] **Step 2:** `GOLD=1 sbatch --array=0-20%8 scripts/submit_knot.sh`; collect `knot/gold.json`: knot Dice must not drop; CVAT removed ≤ 5 %.
- [ ] **Step 3:** The five logs; look at the strips. Then all 31; `annotate knot-report`; pull the page.
- [ ] **Step 4:** Report to the user with the page; the apply run waits for their export.

### Task 6: Docs

- [ ] **Step 1:** `docs/ANNOTATION_GUIDELINE.md` (knot definition), `docs/DEFECT_ANNOTATION_GUIDE.md` (decisions, numbers, assembly order), `docs/AGENTIC_ANNOTATION.md` (knot review workflow).
- [ ] **Step 2:** Commit `docs(knot): definition, decisions and review workflow`.
