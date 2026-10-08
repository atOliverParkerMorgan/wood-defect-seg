# Bark Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Relabel bark on all 36 logs as a geometric layer (outer surface → bark/wood boundary) found by classical image analysis, with agent and user review per sector/log.

**Architecture:** A new package `src/wood_seg/annotation/bark/`. Per slice: outer outline → depth profiles → per-log bark probability → boundary depths by dynamic programming → 3 candidates. Disputed sectors go to an agent queue (cloud route) and a review page. Decisions become a layer volume that `apply` writes into the final labels; for the annotated parts it produces gold v2.

**Tech Stack:** numpy, scipy.ndimage, scikit-image (`find_contours`, `threshold_otsu`), scikit-learn (`LogisticRegression`), matplotlib, typer; Slurm `cpu` partition.

**Spec:** docs/superpowers/specs/2026-10-08-bark-layer-design.md

## Global Constraints
- Branch `bark-layer`. Local tests: `V=/tmp/claude-1000/-home-olixandr-wood-defect-seg/6185fc78-b7e8-481b-b5f2-90ab99e50db0/scratchpad/venv/bin/python; PYTHONPATH=src $V -m pytest <tests> -q -p no:cacheprovider` (no torch locally: always add `--ignore=tests/test_smoke_pipeline.py --ignore=tests/test_losses.py` for the full suite). The full suite with torch runs on the cluster.
- No heavy work on the cluster login node: every real-data run goes through `sbatch` (`cpu` or `serial` partition, see CLAUDE.md).
- Numbers from the spec, used verbatim: outline step 0.5 mm; normals smoothed ±2 mm; profile depth 0–30 mm, step 0.25 mm; invalid sample when |EDT − t| > 1 mm; loose fragments within 10 mm; wood examples at depth 20–30 mm; bark examples at depth ≤ 1.5 mm where both voters say Bark over the first 2 mm; feature windows 1.5 mm (roughness) and 2 mm (ring smoothing); ≤ 200 000 examples per class; pooled fallback below 5 000 bark examples; boundary depth 0…20 mm; smoothness ≤ 0.5 mm per 0.5 mm outline step; λ_m = 0.2; z-prior median over ±2 mm along the log; depth < 0.75 mm → 0; sector 45° × 100 mm; disputed when > 20 % of a sector's outline points have two candidates > 2 mm apart; default candidate A; precedence user > agent > A.
- Class ids: Background 0, Healthy wood 1, Bark 4 (`volumes.LABEL_BARK`), ignore 7.
- Gold v2 goes to `data/raw/labels_bark_v2/`; `data/raw/labels/` is never written.
- Agent review uses the cloud route, never the user's subscription without asking; report the item count and image MB before any run.

## Review Focus
1. **Non-star cross-sections** (forks, e.g. DUB_28 slice 1448): the outline's polar angle is not monotonic, so the angle-matched z-prior may pull a boundary towards the wrong part of the outline. Expected: no crash, and accuracy on the convex part unaffected → test `test_peanut_section_keeps_accuracy` (Task 4).
2. **Slices with no log, or only a fragment** (ends of the valid range, empty slices): expected to be skipped, with no bark written there → tests `test_empty_slice_returns_none` (Task 1) and `test_run_log_skips_empty_slices` (Task 4).
3. **A log with almost no bark** (debarked log): too few bark examples. Expected: the pooled classifier is used, or a clear error naming the log when no pool exists yet, never a classifier trained on 3 examples → `test_scorer_falls_back_to_pool` and `test_scorer_without_pool_raises` (Task 2).
4. **Bright scanner support near the log** taken for a loose bark fragment. Expected: a nearby component brighter than the log's median grey is not bark → `test_bright_component_is_not_a_fragment` (Task 1).
5. **A stale layer** (`layer.nii.gz` from before a change of volume or valid range) applied to labels of another shape. Expected: an error naming the log, not a silent misalignment → `test_apply_rejects_layer_of_other_shape` (Task 7).

---

### Task 1: Outer surface, unwrapping, back-projection

**Files:**
- Create: `src/wood_seg/annotation/bark/__init__.py` (docstring only), `src/wood_seg/annotation/bark/surface.py`
- Modify: `src/wood_seg/annotation/scan_range.py` (`cross_section_areas` uses `surface.air_threshold`)
- Test: `tests/test_bark_surface.py`

**Interfaces:**
- Produces:
  - `air_threshold(ct: np.ndarray, max_samples: int = 2_000_000) -> Optional[float]`: Otsu over a strided sample (`ct.ravel(order="K")`); `None` for a constant volume.
  - `@dataclass SliceGeometry`: `log: np.ndarray` (bool, main log, holes filled), `fragments: np.ndarray` (bool), `outline: np.ndarray` (N×2 float, row/col voxel coords, ordered, closed, spaced 0.5 mm), `normals: np.ndarray` (N×2 float, unit inward, in mm space, row/col), `edt: np.ndarray` (float, mm, inside `log`).
  - `slice_geometry(sl: np.ndarray, thr: float, spacing: Tuple[float, float], step_mm: float = 0.5, frag_mm: float = 10.0) -> Optional[SliceGeometry]`
  - `profiles(sl: np.ndarray, geom: SliceGeometry, spacing, depth_mm: float = 30.0, dt_mm: float = 0.25, order: int = 1) -> Tuple[np.ndarray, np.ndarray]`: `P` (N×T float32, T = 121) and `valid` (N×T bool). `order=0` samples label maps.
  - `layer_mask(geom: SliceGeometry, depth_mm: np.ndarray, spacing) -> np.ndarray` (bool): log voxels with EDT ≤ depth of their nearest outline point, plus all fragments; no log voxel when every depth is 0.

- [ ] **Step 1: Write the failing tests** (spacing `(0.766, 0.766)` throughout; helper `disc(radius_mm, shape=(160,160))` returns a bright disc on a dark background)

```python
def test_disc_outline_and_depth():
    sl = disc(40.0)
    g = slice_geometry(sl, air_threshold(sl), SP)
    arc = np.linalg.norm(np.diff(g.outline * SP, axis=0), axis=1)
    assert abs(np.median(arc) - 0.5) < 0.05
    P, valid = profiles(sl, g, SP)
    assert P.shape == (len(g.outline), 121) and valid[:, :100].all()   # 25 mm < 40 mm radius

def test_profile_invalid_past_medial_axis():
    sl = disc(10.0)                                   # radius 10 mm: depths > ~11 mm cross the centre
    g = slice_geometry(sl, air_threshold(sl), SP)
    _, valid = profiles(sl, g, SP)
    assert valid[:, :30].all() and not valid[:, 60:].any()

def test_fragment_within_10mm_is_found():
    sl = disc(40.0); add_blob(sl, distance_mm=5.0, grey=0.6 * sl.max())   # darker than the log
    g = slice_geometry(sl, air_threshold(sl), SP)
    assert g.fragments.sum() > 0 and not (g.fragments & g.log).any()

def test_bright_component_is_not_a_fragment():
    sl = disc(40.0); add_blob(sl, distance_mm=5.0, grey=2.0 * sl.max())   # scanner support
    assert slice_geometry(sl, air_threshold(sl), SP).fragments.sum() == 0

def test_empty_slice_returns_none():
    assert slice_geometry(np.zeros((50, 50)), 0.5, SP) is None

def test_layer_mask_back_projects_depths():
    sl = disc(40.0)
    g = slice_geometry(sl, air_threshold(sl), SP)
    m = layer_mask(g, np.full(len(g.outline), 5.0), SP)
    assert m.any() and (g.edt[m] <= 5.5).all() and (g.edt[g.log & ~m] > 4.5).all()
    assert not layer_mask(g, np.zeros(len(g.outline)), SP).any()
```

- [ ] **Step 2: Run them; expect ImportError (no module `wood_seg.annotation.bark`)**

Run: `PYTHONPATH=src $V -m pytest tests/test_bark_surface.py -q -p no:cacheprovider`

- [ ] **Step 3: Implement `surface.py`**
  - Main log: largest 8-connected component of `sl > thr`, `binary_fill_holes`. Fragments: other components with EDT-to-log ≤ `frag_mm` and median grey ≤ the log's median grey.
  - Outline: longest `skimage.measure.find_contours(log.astype(float), 0.5)`, resampled to 0.5 mm arc length in mm space. Normals: the contour tangent rotated 90° and smoothed over ±2 mm, then oriented inwards (the point + 1 mm along the normal lies inside `log`).
  - `profiles`: `scipy.ndimage.map_coordinates` at `outline + t·normal/spacing`. A sample is valid when |`edt` at the sample (linear interpolation) − t| ≤ 1 mm; no separate inside-the-log test, since samples on the outline itself must count.
  - `layer_mask`: nearest outline point by `scipy.spatial.cKDTree` (mm coordinates) for log voxels with EDT ≤ 20 mm.
  - `scan_range.cross_section_areas`: replace its threshold lines with `air_threshold`; its behaviour is unchanged.

- [ ] **Step 4: Run Task 1 tests plus `tests/test_scan_range.py`; expect all pass**

- [ ] **Step 5: Commit** `feat(bark): outer surface, depth profiles, back-projection`

---

### Task 2: Per-log bark probability

**Files:**
- Create: `src/wood_seg/annotation/bark/score.py`
- Test: `tests/test_bark_score.py`

**Interfaces:**
- Consumes: `profiles` from Task 1 (P, valid, and the voters sampled with `order=0`).
- Produces:
  - `FEATURES = ("grey", "rough", "rings")`; depth is deliberately absent.
  - `features(P: np.ndarray, valid: np.ndarray, wood_median: float, wood_iqr: float, step_mm: float = 0.5, dt_mm: float = 0.25) -> np.ndarray` (N×T×3 float32).
    - grey: `(P − median)/iqr`.
    - rough: local std over a 1.5 mm window.
    - rings: `log((E_t + ε)/(E_s + ε))`, where `E_t`, `E_s` are the squared differences along depth and along the outline, each smoothed over 2 mm.
  - `examples(feats: np.ndarray, valid: np.ndarray, bark_votes: np.ndarray, dt_mm: float = 0.25) -> Tuple[np.ndarray, np.ndarray]`:
    - wood: valid samples at 20–30 mm;
    - bark: valid samples at ≤ 1.5 mm on outline points whose `bark_votes` (both voters Bark) are True over the whole first 2 mm.
  - `MIN_BARK_EXAMPLES = 5000`
  - `@dataclass Scorer`: `model`, `cols: Tuple[int, ...]`, `pooled: bool`; method `predict(feats) -> np.ndarray` (N×T float32 in [0, 1]).
  - `fit_scorer(X: np.ndarray, y: np.ndarray, cols: Tuple[int, ...] = (0, 1, 2), pool: Optional[Tuple[np.ndarray, np.ndarray]] = None, case: str = "", max_per_class: int = 200_000, seed: int = 0) -> Scorer`: balanced `LogisticRegression` on standardised features. Below `MIN_BARK_EXAMPLES` bark rows it uses `pool`, or raises `ValueError` naming `case` when `pool` is None.
  - `wood_stats(P, valid, dt_mm=0.25) -> Tuple[float, float]`: median and IQR of valid samples at 20–30 mm.

- [ ] **Step 1: Write the failing tests.** The synthetic profiles have rows of bark (rough noise, grey 600, depth < 6 mm), a ringed sapwood band (grey 800 with 3 mm rings, 6–14 mm) and ringed wood (grey 1000, > 14 mm).

```python
def test_sapwood_band_is_wood_not_bark():
    P, valid, votes = ringed_profiles(n=400)
    med, iqr = wood_stats(P, valid)
    F = features(P, valid, med, iqr)
    X, y = examples(F, valid, votes)
    p = fit_scorer(X, y).predict(F)
    assert p[:, :20].mean() > 0.8              # 0-5 mm: bark
    assert p[:, 28:52].mean() < 0.3            # 7-13 mm: sapwood band
    assert p[:, 80:].mean() < 0.2              # wood

def test_depth_is_not_a_feature():
    assert FEATURES == ("grey", "rough", "rings")

def test_examples_need_both_votes_over_first_2mm():
    P, valid, votes = ringed_profiles(n=10)
    votes[:5, 4] = False                       # a gap at 1 mm on 5 outline points
    _, y = examples(features(P, valid, *wood_stats(P, valid)), valid, votes)
    assert (y == 1).sum() == 5 * 7             # 5 points × depths 0..1.5 mm (7 samples)

def test_scorer_falls_back_to_pool():
    X, y = np.random.rand(100, 3), np.r_[np.ones(10), np.zeros(90)]
    pool = (np.random.rand(20000, 3), np.r_[np.ones(10000), np.zeros(10000)])
    assert fit_scorer(X, y, pool=pool, case="DUB_X").pooled

def test_scorer_without_pool_raises():
    with pytest.raises(ValueError, match="DUB_X"):
        fit_scorer(np.random.rand(100, 3), np.r_[np.ones(10), np.zeros(90)], case="DUB_X")
```

- [ ] **Step 2: Run them; expect ImportError**
- [ ] **Step 3: Implement `score.py`** (scikit-learn `LogisticRegression(class_weight="balanced", max_iter=500)` inside a `StandardScaler` pipeline; subsample each class to `max_per_class` with `np.random.default_rng(seed)`)
- [ ] **Step 4: Run Task 2 tests; expect pass**
- [ ] **Step 5: Commit** `feat(bark): per-log bark-vs-wood probability`

---

### Task 3: Boundary solver

**Files:**
- Create: `src/wood_seg/annotation/bark/solve.py`
- Test: `tests/test_bark_solve.py`

**Interfaces:**
- Produces:
  - `MAX_DEPTH_MM = 20.0`, `MIN_DEPTH_MM = 0.75`, `STEP_LIMIT_MM = 0.5`, `LAMBDA_MODEL = 0.2`
  - `boundary_cost(p_bark: np.ndarray, valid: np.ndarray, dt_mm: float = 0.25, max_depth_mm: float = 20.0, votes: Optional[np.ndarray] = None, lam: float = 0.0) -> np.ndarray`: N×K, K = 81 depths 0…20 mm.
    - `C[s,k] = Σ_{t<k, valid}(1 − p) + Σ_{t≥k, valid} p` (cumulative sums; invalid samples add nothing).
    - plus `lam · (k − Σ_{t<k} votes)/max(k, 1)` when `votes` is given.
  - `solve_closed(C: np.ndarray, max_jump: int, prior: Optional[np.ndarray] = None, mu: float = 0.0, dt_mm: float = 0.25) -> np.ndarray` (N int depth indices), with |k(s+1) − k(s)| ≤ `max_jump` for every consecutive pair **including the wrap N−1 → 0**. Algorithm:
    1. DP (min-plus over the band of allowed jumps) on C tiled 3×; take `k0`, the solution at row N (the start of the middle copy).
    2. DP over one loop starting at s = 0 with the start state fixed to `k0`; only end states with |k − k0| ≤ `max_jump` are allowed.
    3. Prior term: `mu · |k − prior[s]| · dt_mm`.
  - `depths_mm(k: np.ndarray, dt_mm: float = 0.25) -> np.ndarray`: `k·dt`, with values < `MIN_DEPTH_MM` set to 0.
  - `z_prior(angles: List[np.ndarray], depths: List[np.ndarray], half_window: int) -> List[np.ndarray]`: for slice i, the median over slices j ∈ [i−w, i+w] of depth_j interpolated (periodic in angle, `np.interp` with `period=2π`) at angles_i.

- [ ] **Step 1: Write the failing tests**

```python
def test_recovers_a_step_boundary():
    p = np.zeros((200, 121)); p[:, :24] = 1.0          # bark to 6 mm everywhere
    k = solve_closed(boundary_cost(p, np.ones_like(p, bool)), max_jump=2)
    assert (np.abs(k * 0.25 - 6.0) <= 0.25).all()

def test_smoothness_holds_across_the_wrap():
    rng = np.random.default_rng(0)
    C = rng.random((150, 81)) * 5
    k = solve_closed(C, max_jump=2)
    assert (np.abs(np.diff(np.r_[k, k[0]])) <= 2).all()

def test_solve_is_optimal_on_small_case():           # brute force over all closed paths, N=5, K=4
    C = np.random.default_rng(1).random((5, 4))
    k = solve_closed(C, max_jump=1)
    assert np.isclose(C[np.arange(5), k].sum(), brute_force_min(C, max_jump=1))

def test_thin_depths_become_zero():
    assert depths_mm(np.array([0, 2, 3, 8])).tolist() == [0.0, 0.0, 0.75, 2.0]

def test_z_prior_is_the_median_of_neighbours():
    a = [np.linspace(0, 2 * np.pi, 50, endpoint=False)] * 5
    d = [np.full(50, v) for v in (2.0, 2.0, 9.0, 2.0, 2.0)]
    assert np.allclose(z_prior(a, d, half_window=2)[2], 2.0)

def test_model_term_is_weak():
    p = np.zeros((50, 121)); p[:, :24] = 1.0
    votes = np.zeros((50, 121), bool); votes[:, :60] = True    # voters say bark to 15 mm
    k = solve_closed(boundary_cost(p, np.ones_like(p, bool), votes=votes, lam=0.2), max_jump=2)
    assert (np.abs(k * 0.25 - 6.0) <= 0.25).all()
```

- [ ] **Step 2: Run them; expect ImportError**
- [ ] **Step 3: Implement `solve.py`**
- [ ] **Step 4: Run Task 3 tests; expect pass**
- [ ] **Step 5: Commit** `feat(bark): closed-outline boundary solver with z prior`

---

### Task 4: Per-log pipeline, candidates, sectors

**Files:**
- Create: `src/wood_seg/annotation/bark/pipeline.py`, `tests/bark_phantom.py` (test utility)
- Test: `tests/test_bark_pipeline.py`

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces:
  - `CANDIDATES = ("A", "B", "C")`:
    - A: features (0, 1, 2) with λ = `LAMBDA_MODEL`;
    - B: features (0, 1, 2) with λ = 0;
    - C: feature (0,) with λ = 0.
  - `@dataclass BarkResult`:
    - fields: `slices` (K int, index along the log axis), `offsets` (K+1 int), `outline` (M×2 float32), `normal` (M×2 float32), `angle` (M float32, polar angle around the slice's log centroid), `depth: Dict[str, np.ndarray]` (M float32 mm per candidate), `axis: int`, `spacing: Tuple[float, float, float]`, `pooled: bool`;
    - methods: `save(path)`, `@classmethod load(path)` (npz), `part(i) -> slice` (rows of slice i).
  - `run_log(ct: np.ndarray, axis: int, spacing: Tuple[float, float, float], voters: List[np.ndarray], start: int = 0, end: Optional[int] = None, pool: Optional[Tuple[np.ndarray, np.ndarray]] = None, case: str = "", example_stride: int = 4) -> Tuple[BarkResult, Tuple[np.ndarray, np.ndarray]]`. Returns the result and this log's examples (≤ 20 000 per class) for other logs' pool. Flow:
    1. Collect examples from every `example_stride`-th slice in [start, end), then fit the scorers for A/B and C.
    2. Pass 1: per slice, solve each candidate with no prior.
    3. Run `z_prior` with half_window = round(2 mm / axis spacing).
    4. Pass 2: recompute the costs per slice and solve with the prior, mu = 1.0.

    Never keep profiles of more than one slice at a time. Skip slices where `slice_geometry` is None.
  - `sectors(result: BarkResult, case: str, dispute_mm: float = 2.0, dispute_frac: float = 0.2) -> List[dict]`:
    - keys: `id` (`f"{case}:a{ai}:z{zi}"`, ai = angle // 45°, zi = (slice · axis spacing) // 100 mm), `case`, `a`, `z`, `n_points`, `disagree` (fraction), `disputed` (bool), `options` (the candidates in order A, B, C, dropping one whose depth is within 2 mm of an earlier kept option on ≥ 80 % of the sector's points);
    - sectors with no points are omitted.

- [ ] **Step 1: Write the phantom helper and the failing tests.** `tests/bark_phantom.py` provides `make_log(n_slices=24, shape=(200, 200), spacing=(0.766, 0.766, 0.4), peanut=False) -> dict` with keys `ct`, `voters`, `thickness(theta)` and `masks` (`sapwood`, `fragment`, `notch_angles`). It builds:
  - air ~ N(0, 20);
  - outer radius 60 mm;
  - bark thickness `6 + 4 sin θ` mm, except θ ∈ [0°, 60°) where it is 0; grey 600 + N(0, 120);
  - a sapwood band 8 mm thick under the bark: grey 800 + 150·sin(2πr/3 mm);
  - heartwood: 1000 + 150·sin(2πr/3 mm);
  - a 3×6 mm bark-grey fragment 5 mm outside the surface at θ = 300°;
  - a 10°-wide, 8 mm deep air notch at θ = 200°;
  - two voters: both mark Bark where thickness ≥ 2 mm, and also mark the sapwood band as Bark for θ ∈ [120°, 180°), imitating DUB_36.

  `peanut=True` replaces the disc with two overlapping discs (radii 45 and 35 mm, centres 50 mm apart) with constant 5 mm bark, no bare sector, no notch and no fragment; `notch_angles` then holds the two waist directions (90°, 270° around the combined centroid).
  The same module also provides:
  - `near(angles_rad, centres_deg, deg) -> bool array`;
  - `layer_volume_for_test(ct, res, cand) -> bool volume`: `surface.layer_mask` per processed slice;
  - `toy_result(depth_A, depth_B) -> BarkResult`: one slice, `len(depth_A)` outline points evenly spread over 360°, spacing (0.766, 0.766, 0.4);
  - `phantom_case(tmp_path, name="T", with_annotation=False) -> Path`: writes the phantom as CT/voter NIfTIs, a case dir with `meta.json` and `valid_range.json` (axis 2, n 24, start 3, end 21) under `tmp_path/cases`; with `with_annotation=True` it creates the case through the `case` command, as `_case_fixture` does in tests/test_annotation.py.

```python
def test_phantom_thickness_recovered():
    log = make_log()
    res, _ = run_log(log["ct"], 2, log["spacing"], log["voters"])
    th = np.concatenate([log["thickness"](res.angle[res.part(i)]) for i in range(len(res.slices))])
    keep = ~near(res.angle, log["notch_angles"], deg=10)
    assert np.mean(np.abs(res.depth["A"][keep] - th[keep]) <= 1.0) >= 0.95

def test_phantom_sapwood_band_not_bark():
    log = make_log(); res, _ = run_log(log["ct"], 2, log["spacing"], log["voters"])
    layer = layer_volume_for_test(log["ct"], res, "A")        # stacks surface.layer_mask per slice
    assert (layer & log["masks"]["sapwood"]).sum() <= 0.01 * log["masks"]["sapwood"].sum()

def test_phantom_bare_sector_and_fragment():
    log = make_log(); res, _ = run_log(log["ct"], 2, log["spacing"], log["voters"])
    bare = (np.degrees(res.angle) % 360) < 60
    assert np.mean(res.depth["A"][bare] == 0) >= 0.95
    assert layer_volume_for_test(log["ct"], res, "A")[log["masks"]["fragment"]].all()

def test_run_log_skips_empty_slices():
    log = make_log(); log["ct"][..., :3] = 0
    res, _ = run_log(log["ct"], 2, log["spacing"], log["voters"])
    assert res.slices.min() == 3

def test_peanut_section_keeps_accuracy():
    log = make_log(peanut=True); res, _ = run_log(log["ct"], 2, log["spacing"], log["voters"])
    convex = ~near(res.angle, log["notch_angles"], deg=25)     # the waist counts as the "notch"
    th = np.concatenate([log["thickness"](res.angle[res.part(i)]) for i in range(len(res.slices))])
    assert np.mean(np.abs(res.depth["A"][convex] - th[convex]) <= 1.0) >= 0.9

def test_sectors_flag_disagreement():
    res = toy_result(depth_A=np.full(400, 5.0), depth_B=np.r_[np.full(200, 5.0), np.full(200, 9.0)])
    s = {x["id"]: x for x in sectors(res, "T")}
    assert any(x["disputed"] and x["options"] == ["A", "B"] for x in s.values())
    assert any(not x["disputed"] and x["options"] == ["A"] for x in s.values())
```

- [ ] **Step 2: Run them; expect ImportError**
- [ ] **Step 3: Implement `pipeline.py`**
- [ ] **Step 4: Run Tasks 1–4 tests; expect pass.** If the phantom thresholds fail, debug with superpowers:systematic-debugging. Do not loosen the spec's acceptance numbers; a Ruling is needed to change any of them.
- [ ] **Step 5: Commit** `feat(bark): per-log pipeline, candidates and sectors`

---

### Task 5: `annotate bark` command, QA image, Slurm script

**Files:**
- Create: `src/wood_seg/annotation/bark/commands.py`, `src/wood_seg/annotation/bark/render.py`, `scripts/submit_bark.sh`
- Modify: `src/wood_seg/annotation/cli.py` (end of file: `from wood_seg.annotation.bark import commands as _bark; _bark.register(app)`)
- Test: `tests/test_bark_commands.py`

**Interfaces:**
- Consumes: `run_log`, `sectors`, `BarkResult`; `scan_range.load_doc/effective_range`; `cli._held_out_prediction`, `cli.PAIR`.
- Produces:
  - `register(app: typer.Typer) -> None`, adding `bark`, `bark-apply`, `bark-tasks` and `bark-report`. Tasks 7–9 add the last three to this module.
  - `GOLD_ROOT = Path("data/annotation/gold_bark")`
  - `jobs(cases_root: Path, gold: bool, images: Path, labels: Path) -> List[dict]`, sorted by case. Keys: `case`, `ct`, `voters` (paths), `out` (dir holding `bark/`), `label` (gold only), `range` ((axis, start, end) or None).
    - Unannotated: from `cases/<log>/meta.json` and `valid_range.json`.
    - Gold: parts in `data/raw/labels`, voters `_held_out_prediction(spec, part)` for `PAIR`, out `GOLD_ROOT/<part>`.
  - Command `bark --index N | --only CASE [--gold] [--cases-root] [--pool-root] [--qa/--no-qa]`. It writes into `<out>/bark/`:
    - `boundary.npz`, `sectors.json`, `examples.npz`;
    - `qa.png`: 6 cross-sections evenly spaced in the processed range, with A/B/C drawn as polylines `outline + depth·normal/spacing` in red/cyan/yellow;
    - gold only, `sanity.json`: `{"dice_A_vs_cvat": …}`, comparing the A layer with CVAT Bark.
    
    The pool is read from `<pool-root>/*/bark/examples.npz` of other cases (default: the same root), and only when the log needs it. Prints one summary line: `[bark] <case>: <K> slices, <n> sectors, <d> disputed[, pooled]`.
  - `render.qa_image(ct, result, out_path, case, window) -> Path`
  - `scripts/submit_bark.sh`: cpu array, 2 CPUs, 48G, 3h; runs `wood-seg annotate bark --index $SLURM_ARRAY_TASK_ID ${GOLD:+--gold}`. The header documents `sbatch --array=0-30%6` and `GOLD=1 sbatch --array=0-20%6`.

- [ ] **Step 1: Write the failing tests** (they use `phantom_case` from `tests/bark_phantom.py`)

```python
def test_bark_command_writes_outputs(tmp_path):
    case_dir = phantom_case(tmp_path)                     # helper in tests/bark_phantom.py
    r = CliRunner().invoke(app, ["bark", "--only", "T", "--cases-root", str(case_dir.parent)])
    assert r.exit_code == 0, r.output
    for f in ("boundary.npz", "sectors.json", "examples.npz", "qa.png"):
        assert (case_dir / "bark" / f).exists()
    res = BarkResult.load(case_dir / "bark" / "boundary.npz")
    assert res.slices.min() >= 3 and res.slices.max() < 21       # valid_range start=3 end=21

def test_jobs_lists_cases_sorted(tmp_path):
    for c in ("DUB_9", "DUB_10"): phantom_case(tmp_path, name=c)
    assert [j["case"] for j in jobs(tmp_path / "cases", False, Path("x"), Path("y"))] == ["DUB_10", "DUB_9"]
```

- [ ] **Step 2: Run them; expect failure** (no `bark` command)
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run the full local suite; expect all pass**
- [ ] **Step 5: Commit** `feat(bark): annotate bark command, QA image, Slurm array`

---

### Task 6: Go / no-go on real logs (gate)

No new code unless a Ruling says so.

- [ ] **Step 1:** Push the branch; check it out on the cluster. Submit one `cpu` job running, in sequence:
  - `bark --only DUB_28`
  - `bark --only DUB_36`
  - `bark --gold --only dub_3_part0`
  - `bark --gold --only dub_37_part2`
- [ ] **Step 2:** Pull the four `qa.png` and the two `sanity.json`; look at every image.
- [ ] **Step 3:** Judge against the spec:
  - DUB_36: candidate A sits at the rind/sapwood edge on ≥ 5 of 6 slices;
  - the other three: no gaps where rind is visible;
  - `dice_A_vs_cvat` ≥ 0.7 on both annotated parts.
  
  Record the run time per log.
- [ ] **Step 4:** **Go** → ledger the result and continue with Task 7. **No-go** → stop, and report to the user with the images and what failed. Do not start Task 7.

---

### Task 7: Layer volume, decisions, `bark-apply`, integration, gold v2

**Files:**
- Create: `src/wood_seg/annotation/bark/layer.py`
- Modify: `src/wood_seg/annotation/bark/commands.py` (`bark-apply`), `src/wood_seg/annotation/cli.py` (`_apply_case`: apply the layer after `apply_mod.build`, before `_write_final`)
- Test: `tests/test_bark_layer.py`

**Interfaces:**
- Consumes: `BarkResult`, `sectors`, `surface.slice_geometry/layer_mask/air_threshold`.
- Produces:
  - Layer codes: `OUTSIDE = 0` (not log material), `WOOD = 1` (log material, not bark), `BARK = 2`.
  - `choose(sector_list: List[dict], agent_rows: List[dict], human_docs: List[dict], min_conf: float = 0.7) -> Dict[str, str]`: sector id → `"A"|"B"|"C"|"no bark"`, with precedence human > agent > `"A"`.
    - Agent rows: `{"id", "choice": "A"|"B"|"C"|"no bark"|"none", "confidence"}`. `"none"`, or a confidence below `min_conf`, means no agent decision.
    - Human docs: `{"kind": "bark", "exported_at", "logs": {case: "approved"}, "sectors": {id: choice}}`, applied in `exported_at` order.
  - `chosen_depths(result: BarkResult, sector_list, choices: Dict[str, str]) -> np.ndarray` (M float32 mm).
  - `layer_volume(ct: np.ndarray, result: BarkResult, depth: np.ndarray) -> np.ndarray` (uint8 codes, CT shape). Slices outside `result.slices` get WOOD/OUTSIDE only.
  - `apply_layer(labels: np.ndarray, layer: np.ndarray, case: str = "") -> np.ndarray`:
    - BARK → 4;
    - OUTSIDE & label 4 → 0;
    - WOOD & label 4 → 1;
    - all other voxels unchanged.
    
    Raises `ValueError` naming `case` when the shapes differ.
  - Command `bark-apply --index N | --only CASE [--gold] [--rebuild/--no-rebuild]`:
    - reads agent rows from `data/annotation/bark_queue/agent_bark.jsonl` (rows of this case) and human docs from `data/annotation/human_bark/*.json`;
    - writes `<out>/bark/layer.nii.gz` (CT affine) and `<out>/bark/status.json` (`{"approved": bool, "choices": {choice: count}}`);
    - unannotated: rebuilds via `_apply_case(case_dir, [], [], 0.7)`;
    - gold: writes `data/raw/labels_bark_v2/<part>.nii.gz` = `apply_layer(cvat, layer)`.
  - `_apply_case`: if `case_dir/bark/layer.nii.gz` exists, `final = layer.apply_layer(final, layer_data, case)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_apply_layer_rules():
    labels = np.array([4, 4, 2, 3, 4, 1], np.uint8)
    layer = np.array([2, 2, 2, 1, 1, 0], np.uint8)
    assert apply_layer(labels, layer).tolist() == [4, 4, 4, 3, 1, 1]
    assert apply_layer(np.array([4], np.uint8), np.array([0], np.uint8)).tolist() == [0]

def test_apply_rejects_layer_of_other_shape():
    with pytest.raises(ValueError, match="DUB_X"):
        apply_layer(np.zeros((4, 4, 4), np.uint8), np.zeros((4, 4, 5), np.uint8), "DUB_X")

def test_choose_precedence():
    secs = [{"id": "T:a0:z0", "options": ["A", "B"]}, {"id": "T:a1:z0", "options": ["A", "C"]},
            {"id": "T:a2:z0", "options": ["A"]}]
    agent = [{"id": "T:a0:z0", "choice": "B", "confidence": 0.9},
             {"id": "T:a1:z0", "choice": "C", "confidence": 0.5}]
    human = [{"kind": "bark", "exported_at": "1", "sectors": {"T:a0:z0": "no bark"}},
             {"kind": "bark", "exported_at": "2", "sectors": {"T:a1:z0": "C"}}]
    assert choose(secs, agent, human) == {"T:a0:z0": "no bark", "T:a1:z0": "C", "T:a2:z0": "A"}
    assert choose(secs, agent, [])["T:a0:z0"] == "B"

def test_bark_apply_rebuilds_final(tmp_path):
    case_dir = phantom_case(tmp_path, with_annotation=True)   # also runs `case` so final/ exists
    runner = CliRunner()
    assert runner.invoke(app, ["bark", "--only", "T", "--cases-root", str(case_dir.parent)]).exit_code == 0
    r = runner.invoke(app, ["bark-apply", "--only", "T", "--cases-root", str(case_dir.parent)])
    assert r.exit_code == 0, r.output
    final = volumes.load(case_dir / "final" / "T.nii.gz").data
    layer = volumes.load(case_dir / "bark" / "layer.nii.gz").data
    inside = layer == 2
    assert inside.any() and ((final[inside] == 4) | (final[inside] == 7)).all()
```

Plus `test_gold_v2_keeps_other_classes`: a gold part with knot voxels inside the WOOD code keeps them unchanged, and `data/raw/labels` is untouched (compare file hashes before and after).

- [ ] **Step 2: Run them; expect failure**
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run the full local suite; expect all pass**
- [ ] **Step 5: Commit** `feat(bark): layer decisions, bark-apply, gold v2`

---

### Task 8: Agent queue (cloud route) and bark definition in the guideline

**Files:**
- Create: `scripts/cloud_bark.py`
- Modify: `src/wood_seg/annotation/bark/render.py` (task image), `src/wood_seg/annotation/bark/commands.py` (`bark-tasks`), `scripts/annotation_sync.sh` (`bark*` dirs pull the whole tree like `review*`; new `push-bark-agent` copies `data/annotation/bark_queue/agent_bark.jsonl` to the cluster), `docs/ANNOTATION_GUIDELINE.md` (the spec's Definition section replaces the current Bark bullet)
- Test: `tests/test_bark_queue.py`

**Interfaces:**
- Consumes: `BarkResult`, `sectors.json`, `layer.choose` row format.
- Produces:
  - `render.sector_task(ct, result, sector: dict, out_path: Path, window) -> Path`, one PNG:
    - top: the unwrapped ribbon (outline position × depth 0–30 mm, depth downwards) at the sector's first, middle and last slice, with the options drawn as lines numbered 1..n in option order;
    - bottom: the cross-section crop around the sector (the sector's outline points plus a 30 mm margin), with the same numbered lines;
    - a 5 mm scale bar.
  - Command `bark-tasks [--cases-root] [--gold-root] [--out data/annotation/bark_queue]`: renders every disputed sector and writes `tasks.json`, `{"set_id": "bark", "tasks": [{"id", "case", "options", "image", "a", "z"}]}`.
  - `scripts/cloud_bark.py export|prompt|status|import`. It reuses `run`, `git`, `to_jpeg` and `fetch_passes` from `cloud_annotation.py` by import; default dir `data/annotation/cloud_bark`; shards per case of 40.
    - The agent's row is `{"id", "choice": "1"|"2"|"3"|"no bark"|"none correct", "confidence", "reason"}`; the task markdown carries the guideline's bark definition and the numbered-line convention.
    - `import` maps numbers to option names through the local `tasks.json`, maps `"none correct"` → `"none"`, and writes `data/annotation/bark_queue/agent_bark.jsonl`.
    - `export` prints the item count and image MB (the estimate shown to the user before any run).

- [ ] **Step 1: Write the failing tests**

```python
def test_bark_tasks_lists_only_disputed(tmp_path):
    case_dir = phantom_case(tmp_path)
    runner = CliRunner()
    runner.invoke(app, ["bark", "--only", "T", "--cases-root", str(case_dir.parent)])
    r = runner.invoke(app, ["bark-tasks", "--cases-root", str(case_dir.parent), "--out", str(tmp_path / "q")])
    assert r.exit_code == 0, r.output
    tasks = json.loads((tmp_path / "q" / "tasks.json").read_text())["tasks"]
    secs = json.loads((case_dir / "bark" / "sectors.json").read_text())
    assert {t["id"] for t in tasks} == {s["id"] for s in secs if s["disputed"]}
    assert all((tmp_path / "q" / t["image"]).exists() and len(t["options"]) >= 2 for t in tasks)

def test_import_maps_numbers_to_options():
    local = {"T:a0:z0": {"options": ["A", "C"], "case": "T"}}
    assert cloud_bark.normalise({"id": "T:a0:z0", "choice": "2", "confidence": 0.9}, local)["choice"] == "C"
    assert cloud_bark.normalise({"id": "T:a0:z0", "choice": "none correct", "confidence": 0.9}, local)["choice"] == "none"
    assert cloud_bark.normalise({"id": "T:a0:z0", "choice": "7", "confidence": 0.9}, local)["choice"] == "none"
```

- [ ] **Step 2: Run them; expect failure**
- [ ] **Step 3: Implement** (`cloud_bark.normalise(row: dict, local: Dict[str, dict]) -> dict`; an out-of-range number counts as `"none"`)
- [ ] **Step 4: Run the full local suite; expect all pass**
- [ ] **Step 5: Commit** `feat(bark): agent queue via cloud route; bark definition in guideline`

---

### Task 9: Review page for the user

**Files:**
- Create: `src/wood_seg/annotation/bark/bark_page.html`
- Modify: `src/wood_seg/annotation/bark/commands.py` (`bark-report`), `src/wood_seg/annotation/bark/render.py` (thickness map, overview), `scripts/annotation_sync.sh` (`push-bark FILE` → `data/annotation/human_bark/`)
- Test: `tests/test_bark_page.py`

**Interfaces:**
- Consumes: `choose`, `chosen_depths`, `sector_task` images, agent rows.
- Produces:
  - `render.thickness_map(result, depth, out_path, case) -> Path`: polar angle (1° bins) × position along the log (mm), colour = depth, 0 drawn white.
  - `render.overview(ct, result, depth, out_path, case, window) -> Path`: 6 cross-sections with the chosen boundary.
  - Command `bark-report [--cases-root] [--gold-root] [--out data/annotation/bark_review]`. It writes `index.html` (a copy of `bark_page.html`), `img/` and `tasks.js`:
    - `tasks.js` is `window.BARK = {"logs": [{"case", "map", "overview", "status", "sectors": [{"id", "options", "image", "agent"}]}]}`;
    - `sectors` lists the disputed sectors where the agent answered `none` or gave no decision.
  - The page: per log, an **Approve log** button; per listed sector, buttons for its options plus `no bark`; **Export** downloads `{"kind": "bark", "exported_at": ISO time, "logs": {...}, "sectors": {...}}`, which `choose` reads.

- [ ] **Step 1: Write the failing tests**

```python
def test_report_lists_sectors_without_agent_decision(tmp_path):
    case_dir = phantom_case(tmp_path)
    runner = CliRunner()
    runner.invoke(app, ["bark", "--only", "T", "--cases-root", str(case_dir.parent)])
    disputed = [s for s in json.loads((case_dir / "bark" / "sectors.json").read_text()) if s["disputed"]]
    q = tmp_path / "data/annotation/bark_queue"; q.mkdir(parents=True)
    (q / "agent_bark.jsonl").write_text(json.dumps({"id": disputed[0]["id"], "choice": "A", "confidence": 0.9}) + "\n")
    r = runner.invoke(app, ["bark-report", "--cases-root", str(case_dir.parent), "--out", str(tmp_path / "rv"),
                            "--queue", str(q)])
    assert r.exit_code == 0, r.output
    page = json.loads((tmp_path / "rv" / "tasks.js").read_text()[len("window.BARK = "):].rstrip().rstrip(";"))
    ids = {s["id"] for s in page["logs"][0]["sectors"]}
    assert disputed[0]["id"] not in ids and ids == {s["id"] for s in disputed[1:]}
    assert (tmp_path / "rv" / "index.html").exists()

def test_page_export_format_is_read_by_choose():
    doc = {"kind": "bark", "exported_at": "2026-10-09T10:00:00Z", "logs": {"T": "approved"}, "sectors": {"T:a0:z0": "no bark"}}
    assert choose([{"id": "T:a0:z0", "options": ["A", "B"]}], [], [doc]) == {"T:a0:z0": "no bark"}
```

(`bark-report` and `bark-apply` take `--queue` with default `data/annotation/bark_queue` and `--human` with default `data/annotation/human_bark`.)

- [ ] **Step 2: Run them; expect failure**
- [ ] **Step 3: Implement** (page JS keeps decisions in `localStorage` wrapped in try/catch, like `review_page.html`)
- [ ] **Step 4: Run the full local suite; expect all pass**
- [ ] **Step 5: Commit** `feat(bark): review page and push-bark`

---

### Task 10: Docs and the full run

**Files:**
- Modify: `docs/AGENTIC_ANNOTATION.md` (a section "Bark as a layer": commands in order, what the user does, where the files are)

- [ ] **Step 1:** Write the docs section and commit `docs: bark layer workflow`.
- [ ] **Step 2:** Push; on the cluster run the full test suite (`sbatch` on `serial`, `poetry run pytest -q --ignore=tests/test_smoke_pipeline.py`). Expect all pass.
- [ ] **Step 3:** Submit `sbatch --array=0-30%6 scripts/submit_bark.sh` and `GOLD=1 sbatch --array=0-20%6 scripts/submit_bark.sh`. Rerun any log that stopped for lack of a pool once the others are done.
- [ ] **Step 4:** Run `bark-tasks` (sbatch `serial`) and pull `bark_queue` locally. Run `scripts/cloud_bark.py export` without `--push`, and report the item count and MB to the user. **Stop here for the user's go-ahead on the agent run.**
