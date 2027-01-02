# Submission checklist (dataset v1.0, paper, code)

Written 2026-12-12 for the VýLeT deliverable (Zenodo + arXiv + public GitHub). Items marked **you** need the author's
accounts or judgement; everything else is a command. State of each item: see the git log and `docs/VERSIONS.md`.

## 1. Results that are still computing (no action)

Cluster chain started 2026-12-12 (code `~/v1/code_7041f1d`, then `~/v1/code_6722c18`):

| job | what | writes |
|---|---|---|
| 20641 `p1-build` | Dataset016_WoodFinal (31 logs of release 2026-12-02 + 21 gold v10 parts), alias Dataset017_WoodFinalCV | `data/nnUNet_*/Dataset01[67]_*` |
| 20660 `p1-locs-cpu` | foreground sampling locations (done 03:38; it replaced 20642, which waited for the amd node and is held: `scancel 20642`) | `.../fg_sampling/` |
| 20643 `p1-train` | 12 runs of the baseline recipe: 16:5 official, 16:6 official without DUB_10/19, 17:0-4 CV by stem, 17:5-9 scaling | `nnUNet_results/Dataset01[67]_*` |
| 20675 `p1-score-early` (code `~/v1/code_1244bd6`, cpu; done 21:48, 25 min) | the official fold's scores as soon as it finishes | `results/bench/phase1/Dataset016_WoodFinal_2026-12-02/official_*.json` |
| 20650 `kmatch-v1` | the official fold knot by knot on the gold parts | `~/val/saw/knot_match_v1/` |
| 20676 `p1-score-parts` (cpu) | the other gold-part scores (without the stem-mates, scaling) against gold v10 and the hand labels | `results/bench/phase1/Dataset016_WoodFinal_2026-12-02/` |
| 20677 `p1-score-cv` (cpu, one worker) | the stem-grouped CV, whole logs against their own labels | `.../cv_stems_labels.json` |
| 20644 `p1-score` (amd) | fallback: scores whatever the cpu jobs left (it skips existing files) | same folder |
| 20679 `v1-model` (code `~/v1/code_17b9f2c`, after 20675; gpu2 or gpu, never the P100/V100 nodes; done, smoke 0.99998) | the baseline's zip, model card, checksums, smoke prediction | `~/v1/model/` |
| 20648 `v1-docs` (after 20676) | rc2 documents refreshed with the baseline | `~/v1b/oak-ct-defects-v1.0.0-rc2/` |

The two jobs after the scoring were tried beforehand. `export_model.sh` on b05 (Dataset012 fold 5, gpu2, 4:48): the
zip installed into an empty results folder predicted dub_3_part0 with nnU-Net 2.9.0's streaming predictor at 0.99998
voxel agreement with the fold's own validation output. `baselines.py` with stand-in final scores wrote the baseline
rows and the two paired questions.

The scores were first queued on the single amd node (job 20649), which another user's jobs hold until about
Monday; on 2026-12-12 they moved to the cpu partition: the gold parts need about 10 GB, and the whole logs fit
with one worker (`score.sh` `PARTS=0`/`LOGS=0`, `SCORE_WORKERS_LOGS`).

When 20676 and 20677 have finished, refresh the paper (the commands in `docs/paper/v1/README.md`) and check that no `[pending]`
is left.

## 2. Author-only items (you)

1. **Audit repeat round** (about 5 minutes): the repeat of 100 points is open on the audit page
   (https://claude.ai/artifact/UcfdqhXTtnFEgzpdeYxPzv, gmail account). Then a session on that account exports the
   page's `answers` collection (round 1 is in doc `meta/round1`, the repeat round lands as `<pid>-r2`) to a folder and
   runs `python scripts/release_v1/audit_analyze.py ~/v1/audit/key.json ANSWERS_DIR docs/release_v1/AUDIT_<date>`;
   its `repeat` block is the intra-rater agreement for the paper's audit section (`key.json` stays private).
2. **Paper TODOs** (`grep -n TODO docs/paper/v1/main.tex`): who labelled and reviewed the gold parts, whether a ČZU
   expert checked labels, the dataset's and the model's DOIs, the repository. In `refs.bib`, the edition (Czech adoption year) of ČSN EN 1310 and
   1311 that you consulted; every other entry was checked against Crossref, arXiv or the ML Anthology on 2026-12-12.
3. **Zenodo token**: zenodo.org > Applications > Personal access tokens, scope `deposit:write`. A sandbox token
   (sandbox.zenodo.org) for a dry run is optional.
4. **GitHub**: make `atOliverParkerMorgan/wood-defect-seg` public (Settings > General > Danger zone). A scan of the
   whole history on 2026-12-12 found no keys, tokens or passwords (only placeholders such as `<your Z.ai key>`; the
   once-tracked `.claude/settings.local.json` holds none). What becomes public: the commit authors' two email
   addresses (gmail and the work address), the work address in `pyproject.toml:5` and `docs/AGENT_NOTES.md:355`, the
   cluster user name, and claude.ai artifact ids (the pages stay private unless shared). Change `pyproject.toml` and the
   note first if the work address should not be public; rewriting the commit authors needs a history rewrite.
   `final-prep` adds `.github/workflows/tests.yml`: the unit tests on every push (about 4 minutes; free on a public
   repository, counted against the account's Actions minutes while it is private).
5. **Merges** into master: `final-prep` (release scripts), `paper-v1` (paper), `slicer-partial-scan` (Slicer).

## 3. Zenodo (both records published on 2026-12-30)

| record | DOI | licence | contents |
|---|---|---|---|
| dataset v1.0.0 | 10.5281/zenodo.25773471 | CC BY 4.0 | labels of release 2026-12-24 (`labels`), the benchmark labels of 2026-12-02 (`labels_benchmark`), CT, the test labels (gold v10) with the hand labels |
| baseline model | 10.5281/zenodo.25773545 | CC BY-SA 4.0 | the zip, its card, training provenance and checksums |

The dataset is being replaced by the same volumes in a clearer layout (`train/`, `test/`, `docs/`, `tables/`, `benchmark/`,
`viewer/`, `labelling_records/`, in numbered zips). It is built in `~/v1c/layout` on the cluster by `build_layout.sh`. The first upload used the old
layout and lies in `~/v1c/oak-ct-defects-v1.0.0`.

Zenodo lets the owner replace the files of a published record under the same DOI for 30 days after publication, so until about
2027-01-29. After that, a change needs a new version with its own DOI. The steps:

1. Done on 2 January 2027: the 3D Slicer and working-time TODOs in `scripts/release_v1/docs/LABELLING.md` are filled in.
2. Done on 2 January 2027: the documents are rebuilt on the cluster (`DOCS=1`, job 24833). `check_package.py` prints OK and all 187 volumes are
   identical to the published ones. Repeat this only after another change to the documents.
3. **You:** on the dataset's Zenodo page, press *Edit*, then *Edit published files*. Create an access token (scope `deposit:write`).
4. On the cluster (`zenodo_state.json` is already in `~/v1c/layout`):

       read -rs ZENODO_TOKEN && export ZENODO_TOKEN   # paste the token, Enter; it is not shown and not in the history
       python3 ~/v1c/layout/code/scripts/release_v1/zenodo.py upload ~/v1c/layout/oak-ct-defects-v1.0.0.zenodo   # only changed files are sent
       python3 ~/v1c/layout/code/scripts/release_v1/zenodo.py metadata ~/v1c/layout/oak-ct-defects-v1.0.0        # title, description

5. **You:** remove the 17 other files of the old layout from the record (`croissant.json` has the same name in both, keep it), look at the preview, publish, and delete the token.

The model needs its own record because a Zenodo record has one licence: the model is fine-tuned from nnFoundationCNN (CC BY-SA 4.0).

## 4. Paper and arXiv

1. Refresh the numbers (section 1), fill the TODOs, upload `docs/paper/v1/` to Overleaf and compile.
2. arXiv does not run BibTeX: download the `.bbl` from Overleaf and include it with `main.tex` and the figures.
3. Category: cs.CV (cross-list eess.IV). Licence: CC BY 4.0.
4. Put the arXiv number and the DOIs into the README front page, the repository's `CITATION.cff` (under
   `references`; it cites the code, MIT) and the slides.

## 5. Slides (dthub account, https://claude.ai/artifact/KMWsrYEwMDdeYZsVK9J72H)

Changes the paper of 2026-12-12 makes necessary (the deck is on the other account, so a session there must edit it):

- Benchmark slide: the headline model is now the baseline trained on v1.0 (Dataset016 fold 5), not b05 on the labels
  of 2026-11-18: mean Dice 0.780 [0.717-0.843] against gold v10 and 0.741 [0.682-0.795] against the hand labels
  (per class vs gold v10: wood 0.983, knot 0.825, rot 0.785, bark 0.808, crack 0.818, insect 0.461). Against b05 the
  review rounds 7-10 change it by -0.004 (gold v10, 0/5 logs better) and +0.000 (hand): no claimable change. Per knot:
  93 % of the 201 knots of >= 10 mm found, diameter error 1.6 mm. Training: 17.3 h on one L40 (about 12.5 h on an A100).
- Prediction slide (new): `~/v1/figpred_final/fig_pred.png` on the cluster, the paper's figure of the baseline on three
  test logs (CT | hand labels | gold v10 | prediction; slices chosen by a rule, not by hand).
- Title or data slide: `docs/images/logs.jpg` (three logs, CT and labels, the README's picture).
- Scaling slide: against the hand labels the curve is flat from 8 logs (0.738 to 0.741). The rise against gold v10
  after 8 logs is the conventions (galleries at the cambium).
- Label-quality slide: the reviewed labels score higher against gold v10 (+0.028, 4/1 logs) but lower against the hand
  labels (-0.019, 0/5 logs), both almost all insect: the reviews changed what counts as a gallery.
- Data slide: the stem finding with its effect on cross-validation (stem-grouped vs random folds).
- Related work: Gergeľ 2026 (oak, 2-D, 1 x 1 x 10 mm, no public data) and Vacek 2024 (91 logs, 7 species, CT.LOG,
  data on request) are the closest oak work; VoroCrack3d is concrete, not wood.
