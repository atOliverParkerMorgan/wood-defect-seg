# Rot Levels Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (native; the user asked to implement directly).

**Goal:** rot labels on the 31 logs chosen as outline levels per log with per-object exceptions, under the user's Q1–Q6 conventions.

**Architecture:** a new `wood_seg.annotation.rot` package (levels, objects, choices, apply step, rendering, page, commands) registered on the annotation CLI like `bark`; one new rule in `postprocessing/rules.py`; step 1b in `_apply_case`.

**Tech Stack:** numpy, scipy.ndimage, nibabel, typer, matplotlib; nnU-Net v2 for the probability run.

**Spec:** `docs/superpowers/specs/2026-10-11-rot-levels-design.md`

## Global Constraints

- Label ids: 0 bg, 1 wood, 2 knot, 3 rot, 4 bark, 5 crack, 6 insect, 7 ignore.
- `data/raw/labels/` is never written. Gold v2 lives in `data/raw/labels_bark_v2/`.
- Human decisions in `data/annotation/human/*.json` must keep winning.
- Default `postprocess()` behaviour stays unchanged (training, pseudo-labelling).
- Heavy work only through `sbatch`. Cluster runs use the worktree `~/wood-defect-seg-rot` via
  `PYTHONPATH`, from `~/wood-defect-seg` (data), never by switching the shared checkout.

## Review Focus

- A log with no rot at all: `annotate rot` writes an empty `objects.json` and apply is a no-op.
- An object entirely inside a human-decided component of another class: never changed.
- Revision change: an object choice from an older `objects.json` carries to the right new object.
- Probability maps missing: no SOFT level, page shows two buttons, choices of "soft" fall back to wide.
- Fortran-ordered volumes: slices via `slice_of`, never `np.take`.

---

### Task 1: probability run (GPU stage 1)
Files: `src/wood_seg/annotation/rot/probs.py`, `src/wood_seg/annotation/rot/commands.py` (`rot-probs`), `scripts/submit_rot_probs.sh`, `tests/test_rot_probs.py`.
- `held_out_cases(spec, fold) -> list[str]` from the trainer's `fold_<k>/validation/*.nii.gz`.
- `probs_to_maps(npz_path, label_path, out_dir, case) -> dict` — uint8 maps of rot/knot/crack (×255), orientation chosen so that argmax matches nnU-Net's own label file in ≥ 99 % of voxels, else raise.
- Test: a synthetic npz whose probabilities are stored in reversed axis order maps back correctly; a mismatch raises.

### Task 2: crack-in-rot rule
Files: `src/wood_seg/postprocessing/rules.py`, `tests/test_rules.py`.
- `apply_crack_in_rot_rule(prediction, rot_dilate_vx=2, max_outside_frac=0.1)`; `postprocess(..., rot_convention="object"|"enclosed")`.
- Tests: an enclosed slit becomes rot; a crack running from rot into wood stays crack and the rot stays rot; default convention unchanged.

### Task 3: levels and objects
Files: `src/wood_seg/annotation/rot/levels.py`, `tests/test_rot_levels.py`.
- `level_map(voters, probs=None, soft_t=0.3) -> uint8`; `objects(levels) -> (int32 labels, n)`; `describe(case, levels, lab, n, cons, ct, zooms, axis, inside) -> list[dict]` with the kinds of the spec; `propose_log(case, records) -> str`; `propose_object(rec, log_level) -> str`.
- Tests: nesting; kinds on toy volumes (one_model, small_knot_core, near_surface); dried-sapwood log proposal.

### Task 4: choices and the apply step
Files: `src/wood_seg/annotation/rot/choose.py`, `src/wood_seg/annotation/rot/apply_levels.py`, `src/wood_seg/annotation/cli.py` (`_apply_case`), `tests/test_rot_choose.py`.
- `rev_of(rot_dir) -> str`; `read_human_docs(dir) -> list`; `choices(records, docs, rev, history) -> (log_level, {oid: choice})`; `human_overrides(records, lab, comp_labels, human_d) -> {oid: "not rot"}` and a protected mask; `apply_levels(final, voters, levels, lab, records, choice, protected) -> final`.
- Tests: precedence; carry-over by sample voxels; protected voxels untouched; fallback labels.

### Task 5: commands, rendering, page, gold fix, score
Files: `src/wood_seg/annotation/rot/render.py`, `rot_page.html`, `commands.py` (`rot`, `rot-report`, `rot-score`, `rot-gold-fix`), `scripts/submit_rot.sh`, `scripts/annotation_sync.sh` (`push-rot`, `pull rot_review`), `tests/test_rot_page.py`.
- Test: the page's JS parses (node, if present) and `rot-report` writes `tasks.js` with the documented keys on a toy case folder.

### Task 6: run and document
Cluster: stage-1 GPU array; `annotate rot --gold`; `rot-gold-fix`; `rot-score`; `annotate rot` on the 31 logs; `rot-report`. Docs: `AGENTIC_ANNOTATION.md` section, `DEFECT_ANNOTATION_GUIDE.md` and `AGENT_NOTES.md` updates.
