# Partial Scan Ends Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Mark the partially scanned ends of each unannotated log as label 7 ("ignore") so review,
training and scoring skip them, with a one-page visual check for the user.

**Architecture:** A new module `wood_seg/annotation/scan_range.py` finds each log's valid slice
range from the CT and owns the ignore helpers. `_write_final` applies the ignore mask whenever a
`valid_range.json` exists, so `case`, `apply` and `apply-all` all honour it. A new `scan-range`
CLI command computes the range, renders a QA image and rebuilds that log's final labels;
`scan-range-report` collects the images into one HTML page. Evaluation and `prepare` learn about
label 7.

**Tech Stack:** Python 3.12, numpy, scipy.ndimage, scikit-image (Otsu), matplotlib (Agg), typer,
nibabel, pytest. Slurm on ClusterFIT.

**Spec:** `docs/superpowers/specs/2026-10-07-partial-scan-ends-design.md`

## Global Constraints

- Ignore value is **7**, named exactly `Ignore (partial scan)`, Slicer colour grey `(128, 128, 128)`.
- Defaults: `T = 0.9`; per-end reference = median area of slices 10–25 % of the length in from that
  end; margin `M = 5.0` mm, applied only to an end that had at least one partial slice.
- Label 7 is **not** added to `config.CLASS_NAMES` / `NUM_CLASSES` (that would change the nnU-Net
  label set and every trainer). It is `config.IGNORE_LABEL`, separate.
- Ranges are half-open slice indices `[start, end)` along the log axis
  (`volumes.infer_log_axis`).
- Heavy work goes through Slurm (`cpu`/`serial`), never the login node.

## Review Focus

- **Tapering log**: a log whose area shrinks 30 % linearly over its length must not be cut beyond
  the margin rules. Test: `test_valid_range_ignores_taper` (Task 1).
- **Scan with clean ends**: no partial slices means `start == 0` and `end == n`, with no margin
  trimmed. Test: `test_valid_range_full_ends_untouched` (Task 1).
- **Bad override in `valid_range.json`** (out of bounds, or start ≥ end): fail with a clear error
  that names the log, rather than silently writing a broken label. Test:
  `test_effective_range_rejects_bad_override` (Task 1).
- **Label 7 in the middle of a staged volume**: `prepare` must raise, not crop wrongly. Test:
  `test_crop_ignored_ends_rejects_interior_ignore` (Task 3).
- **Featureless CT** (constant intensities, so Otsu cannot split): treat every slice as valid, and
  don't crash. Test: `test_areas_constant_volume` (Task 1).

---

### Task 1: Valid-range detection and ignore helpers

**Files:**
- Modify: `src/wood_seg/config.py` (add `IGNORE_LABEL = 7`, `IGNORE_NAME = "Ignore (partial scan)"`,
  `IGNORE_COLOR = (128, 128, 128)` next to the class map)
- Create: `src/wood_seg/annotation/scan_range.py`
- Test: `tests/test_scan_range.py`

**Interfaces:**
- Produces:
  - `cross_section_areas(ct: np.ndarray, axis: int, max_samples: int = 2_000_000) -> np.ndarray`
    float area in voxels of the largest connected region above the Otsu threshold, per slice.
  - `valid_range(areas: np.ndarray, slice_mm: float, t: float = 0.9, margin_mm: float = 5.0) -> tuple[int, int]`
    half-open `[start, end)`.
  - `range_doc(areas, slice_mm, axis, t, margin_mm) -> dict` keys: `axis, n_slices, start, end,
    cut_start, cut_end, t, margin_mm, ref_start, ref_end, areas (list[float])`.
  - `effective_range(doc: dict, case: str = "") -> tuple[int, int]` uses `doc["override"]`
    (`{"start": int, "end": int}`) when present; validates `0 <= start < end <= n_slices`, else
    `ValueError` naming the case.
  - `apply_ignore(labels: np.ndarray, axis: int, start: int, end: int) -> np.ndarray` (copy with 7
    outside).
  - `outside_fraction(bbox: list[list[int]], axis: int, start: int, end: int) -> float`
  - `load_doc(case_dir: Path) -> dict | None` reads `valid_range.json`.

- [ ] **Step 1: Write the failing tests**

```python
def _log_profile(n=200, full=1000.0, ramp=12):
    a = np.full(n, full); a[:ramp] = np.linspace(50, 0.8 * full, ramp); a[-ramp:] = np.linspace(0.8 * full, 50, ramp)
    return a

def test_valid_range_cuts_partial_ends_plus_margin():       # slice_mm=0.74 -> margin 7 slices
    assert valid_range(_log_profile(), slice_mm=0.74) == (12 + 7, 200 - 12 - 7)

def test_valid_range_full_ends_untouched():
    assert valid_range(np.full(150, 900.0), slice_mm=0.4) == (0, 150)

def test_valid_range_ignores_taper():                       # 30 % linear taper, no partial ends
    assert valid_range(np.linspace(1000, 700, 300), slice_mm=0.5) == (0, 300)

def test_valid_range_ignores_interior_dip():
    a = np.full(120, 800.0); a[60] = 100.0
    assert valid_range(a, slice_mm=0.5) == (0, 120)

def test_areas_constant_volume():
    ct = np.full((20, 20, 10), 5, np.int16)
    assert cross_section_areas(ct, 2).shape == (10,)          # no crash; valid_range then (0, 10)

def test_areas_count_only_the_largest_region():
    ct = np.zeros((40, 40, 6), np.int16); ct[5:25, 5:25, :] = 1000; ct[35:38, 35:38, :] = 1000
    assert np.all(cross_section_areas(ct, 2) == 400)

def test_effective_range_uses_override_and_rejects_bad_override():
    doc = {"n_slices": 100, "start": 5, "end": 95}
    assert effective_range(doc) == (5, 95)
    assert effective_range({**doc, "override": {"start": 10, "end": 90}}) == (10, 90)
    for bad in ({"start": 50, "end": 50}, {"start": -1, "end": 90}, {"start": 0, "end": 101}):
        with pytest.raises(ValueError, match="DUB_X"):
            effective_range({**doc, "override": bad}, case="DUB_X")

def test_apply_ignore_and_outside_fraction():
    lab = np.ones((4, 4, 10), np.uint8)
    out = apply_ignore(lab, 2, 2, 8)
    assert (out[..., :2] == 7).all() and (out[..., 8:] == 7).all() and (out[..., 2:8] == 1).all()
    assert outside_fraction([[0, 4], [0, 4], [0, 4]], 2, 2, 8) == 0.5
```

- [ ] **Step 2: Run** `poetry run pytest tests/test_scan_range.py -q` — FAIL (module missing).

- [ ] **Step 3: Implement** `scan_range.py` per the Interfaces. Otsu: `skimage.filters.threshold_otsu`
  on a strided sample; if the sample has a single value, return `np.full(n, slice_area)`. Per slice:
  `ndimage.label` (2D, 8-connected), keep the largest region's size. `valid_range` algorithm:

```python
n = len(areas)
lo, hi = max(1, int(0.10 * n)), max(2, int(0.25 * n))
ref_start = np.median(areas[lo:hi]); ref_end = np.median(areas[n - hi:n - lo])
start = first i with areas[i] >= t * ref_start      # scanning from 0
end = last i with areas[i] >= t * ref_end, plus 1   # scanning from n - 1
m = ceil(margin_mm / slice_mm)
if start > 0: start += m
if end < n: end -= m
if start >= end: raise ValueError("no valid slices")
```

- [ ] **Step 4: Run** the tests — PASS.

- [ ] **Step 5: Commit** `feat: detect partial scan ends from the CT`.

### Task 2: Ignore label in final labels, Slicer export and review queue

**Files:**
- Modify: `src/wood_seg/annotation/cli.py` (`_write_final`, `review_queue`)
- Modify: `src/wood_seg/inference/slicer.py` (`_write_seg_nrrd`: add the ignore segment when present)
- Test: `tests/test_annotation.py` (extend), `tests/test_slicer_roundtrip.py` (extend)

**Interfaces:**
- Consumes: `scan_range.load_doc`, `effective_range`, `apply_ignore`, `outside_fraction`;
  `config.IGNORE_LABEL/NAME/COLOR`.
- Produces: final labelmaps carry 7 outside the range whenever `<case_dir>/valid_range.json`
  exists. `provenance.json["class_volume_mm3"]` gains the key `"Ignore (partial scan)"`.
  `meta.json` gains `"axis"` (already written by `_run_case`).

- [ ] **Step 1: Write the failing tests.**
  `test_final_labels_get_ignore_outside_valid_range`: run the existing synthetic `case` from
  `test_case_and_apply_commands_end_to_end`, write
  `valid_range.json = {"axis": 2, "n_slices": 16, "start": 3, "end": 13}`, run `apply`, and assert
  that the slices `[..., :3]` and `[..., 13:]` are all 7, the middle has no 7, and provenance has
  the `"Ignore (partial scan)"` key.
  `test_review_queue_skips_items_outside_range`: with `valid_range.json` `start=10` and the insect
  component at z 4:8, `review-queue` contains no insect item.
  `test_seg_nrrd_writes_ignore_segment`: a labelmap containing 7 round-trips through
  `to_slicer`/`from_slicer` with value 7 intact and a segment named `Ignore (partial scan)`.

- [ ] **Step 2: Run** — FAIL.

- [ ] **Step 3: Implement.** In `_write_final`, before saving, `doc = load_doc(case_dir)`; if present,
  `final = apply_ignore(final, doc["axis"], *effective_range(doc, case))`. Count classes with
  `minlength=IGNORE_LABEL + 1`. In `review_queue`, per case, load `components.json` bboxes by id
  and the effective range; skip a task when `outside_fraction(...) > 0.5`. In `_write_seg_nrrd`,
  after the class loop, append the ignore segment when `np.any(labelmap == IGNORE_LABEL)`.

- [ ] **Step 4: Run** `poetry run pytest tests/test_annotation.py tests/test_slicer_roundtrip.py -q` — PASS.

- [ ] **Step 5: Commit** `feat: write ignore label for partial scan ends`.

### Task 3: Evaluation skips label 7; staging crops ignored ends

**Files:**
- Modify: `src/wood_seg/evaluation/metrics.py` (`evaluate_pair`)
- Modify: `src/wood_seg/data/prepare.py` (after writing a case's image and label)
- Test: `tests/test_metrics.py`, `tests/test_prepare.py` (extend)

**Interfaces:**
- Produces: `evaluate_pair` excludes voxels where `gt == 7` from Dice/IoU.
  `crop_ignored_ends(image_path: Path, label_path: Path) -> int` in `prepare.py` crops both files
  to the slices without 7 along the log axis, shifts the affine with
  `split_volumes._shift_affine`, and returns the number of slices removed.

- [ ] **Step 1: Write the failing tests.**
  `test_evaluate_pair_ignores_label_7`: with `gt` holding 7 on the end slices, where `pred` differs
  wildly, Dice equals the Dice computed on the middle slices only.
  `test_crop_ignored_ends_crops_and_shifts_affine`: label 7 on z<2 and z≥8 of 10 → both files end
  with 6 slices, the label has no 7, and the image origin moves by 2 × z-spacing.
  `test_crop_ignored_ends_rejects_interior_ignore`: 7 only at z=5 raises `ValueError`.
  `test_prepare_crops_labels_with_ignore`: `prepare_dataset` on one such pair writes the cropped
  pair.

- [ ] **Step 2: Run** — FAIL.

- [ ] **Step 3: Implement.** In `evaluate_pair`: `keep = gt != IGNORE_LABEL`; when anything is
  excluded, compute `dice_iou_per_class(pred[keep], gt[keep], ...)` (surface metrics keep full
  arrays). In `prepare_dataset`, call `crop_ignored_ends(out_img, out_lbl)` right after both files
  are written, and print the slice count when it is > 0.

- [ ] **Step 4: Run** `poetry run pytest tests/test_metrics.py tests/test_prepare.py -q` — PASS.

- [ ] **Step 5: Commit** `feat: evaluation and staging honour the ignore label`.

### Task 4: `scan-range` / `scan-range-report` commands, Slurm script, docs

**Files:**
- Modify: `src/wood_seg/annotation/cli.py` (two commands)
- Modify: `src/wood_seg/annotation/scan_range.py` (add `render_qa`)
- Create: `scripts/submit_scan_range.sh`
- Modify: `docs/AGENTIC_ANNOTATION.md` (section "Partial scan ends")
- Test: `tests/test_scan_range.py` (extend)

**Interfaces:**
- Consumes: Task 1 functions; `_apply_case(case_dir, [], [], 0.7)` from `cli.py`.
- Produces:
  - `render_qa(ct, areas, doc, window, out_path) -> Path`: top row is the area profile with the
    `t × ref` lines and the cut positions; bottom row is four cross-sections, at `start-1`,
    `start`, `end-1` and `end`, clamped and labelled "outside" or "inside".
  - `wood-seg annotate scan-range [--index i | --only LOG] [--cases-root ...] [--t 0.9] [--margin-mm 5]`:
    reads `meta.json["ct"]`, writes `valid_range.json` (keeping any existing `override`) and
    `qa/scan_range.png`, then runs `_apply_case` for that log.
  - `wood-seg annotate scan-range-report [--cases-root ...] [--out data/annotation/scan_ranges]`:
    `index.html` listing every log with its image, cut slices and mm at each end, and the override
    if set.

- [ ] **Step 1: Write the failing test**
  `test_scan_range_command_end_to_end`: synthetic case (reuse the Task 2 fixture) whose CT has a
  bright square that shrinks to 30 % on the first and last 3 slices. After `scan-range --only T`,
  `valid_range.json` has `start > 0` and `end < 16`, `qa/scan_range.png` exists, the final label
  has 7 on slice 0, and the report `index.html` mentions `T`. Running it again with an `override`
  in the JSON keeps the override.

- [ ] **Step 2: Run** — FAIL.

- [ ] **Step 3: Implement** the commands and `render_qa`. `scripts/submit_scan_range.sh` is a
  `cpu` array (2 CPUs, 48G, 02:00:00) running `wood-seg annotate scan-range --index $SLURM_ARRAY_TASK_ID`,
  with the PATH export used by the other scripts. In the docs: how to run it, how to read the page,
  how to set an override (`"override": {"start": s, "end": e}`) followed by
  `wood-seg annotate apply <case_dir>`.

- [ ] **Step 4: Run** `poetry run pytest tests/test_scan_range.py tests/test_annotation.py -q` — PASS.

- [ ] **Step 5: Commit** `feat: scan-range command, QA report and Slurm array`.

### Task 5: Run on the 31 logs and hand over the check

- [ ] **Step 1:** Push; on the cluster, `git pull --ff-only origin master` and
  `poetry run pytest -q --ignore=tests/test_smoke_pipeline.py` — all pass.
- [ ] **Step 2:** Confirm the user's review export is in `data/annotation/human/` (if it's empty, stop
  and ask the user to push it, because `scan-range` rebuilds the final labels from it).
- [ ] **Step 3:** `sbatch --array=0-30%6 scripts/submit_scan_range.sh`; when done,
  `sbatch --partition=serial --time=00:15:00 --wrap "poetry run wood-seg annotate scan-range-report"`.
- [ ] **Step 4:** Pull `data/annotation/scan_ranges/` with one tar stream; check that cut sizes
  look plausible (a few to a few dozen slices per end; flag any log with > 15 % of its slices cut,
  or 0 cut at both ends while the CT clearly starts mid-log). Hand the page to the user.
