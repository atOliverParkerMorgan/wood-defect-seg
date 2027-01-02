# Dataset v1.0: scripts

Items 1-6 of [docs/NEXT_PHASE.md](../../docs/NEXT_PHASE.md) (phase 0, the freeze), run on a finished label release.
Decisions of 2026-11-20 (the author): keep the inner bark per log with a boundary tolerance in the evaluation; keep
the bark/wood seam per log as drawn; both marked in convention masks.

| script | item | what |
|---|---|---|
| `conventions.py` | 2 | `conventions.csv` (the per-log rulings and drawings), convention masks (bit 1 inner-bark band, bit 2 seam), notes for the audit page |
| `audit_sample.py`, `audit_page.html`, `audit_analyze.py` | 1 | the blind point audit: sample and render, the page, the statistics |
| `metadata.py` | 4 | DICOM acquisition fields (from the scans' zips) and log geometry |
| `package.py` + `docs/`, `viewer/`, `LICENSE.md`, `CITATION.cff`, `CHANGELOG.md` | 5 | the package and its Zenodo set (numbered zips), Croissant metadata. `docs/` holds the texts of the package: `README.md`, `DATASHEET.md`, `LABELLING.md`, `BENCHMARK.md`, `TABLES.md` (shipped as `tables/README.md`) and `RECORDS.md` (`labelling_records/README.md`) |
| `evaluate.py` | 5, 6 | the standalone official scoring (tested to match `wood-seg bench-eval`) |
| `baselines.py` | 6 | the baseline table and paired comparisons for the README |
| `v1_build.sh` | 1-5 | the cluster driver (REL, BEN, SHA, VERSION required; DOI, DATE once the DOI is reserved) |
| `check_package.py` | 5 | run before every upload: layout, placeholders and TODOs, DOI, private details, checksums, splits and trees, tables, the zips against the package, Croissant |
| `zenodo.py` | 5, 6 | DRAFT Zenodo records: reserve the DOI with the package's metadata, resumable upload of the Zenodo set, metadata refresh; the model's own record (`model`, CC BY-SA 4.0, linked to the dataset's DOI); never publishes |
| `export_model.sh` | 6 | the baseline trained on the release (Dataset016 fold 5): nnU-Net zip, model card with its scores, checksums, a smoke prediction from the zip with nnU-Net 2.9 |
| `phase1/` | phase 1 | training datasets and folds: `build.sh` (dataset + "bench" folds), `alias.sh` (second id with the stem-grouped CV and scaling folds), `train.sh`, `locs.sh`, `score.sh` (see `splits.py` for the fold layouts) |

`wood-seg bench-eval` gained `--ignore-dir` (convention masks), Bark surface Dice at 4.5 mm and the insect split
(cambium / wood) for item 3. Label 6 is called *Insect galleries* in the package; the code keeps the key
`Insect damage` so earlier result files stay comparable.

## Order

1. Release the labels (round 7: `~/rv9/run/rv9_release.sh <sha>`), so `data/release/final_labels_<date>` exists.
2. Locally: `python metadata.py dicom acquisition.csv data/raw/unlabeled/*.zip`, then copy it to `~/v1/`.
3. Cluster: `git archive` this branch into `~/v1/code`, then
   `REL=data/release/final_labels_<date> BEN=data/release/final_labels_2026-12-02 SHA=<commit> VERSION=1.0.0 sbatch ~/v1/code/scripts/release_v1/v1_build.sh`.
   It writes `~/v1/masks`, `conventions.csv`, `geometry.csv`, `audit/` and `oak-ct-defects-v<version>[.zenodo]`.
4. The audit page: publish `audit_page.html` with `~/v1/audit/{points.json,conventions.json,img/}` (never
   `key.json`: it holds the labels) and the capability `db`. Answers land in the collection `answers`
   (`<point>-r<round>`).
5. After the author's answers: `ArtifactData list answers` into a folder, then
   `python audit_analyze.py ~/v1/audit/key.json ANSWERS audit` and rebuild the package documents with
   `package.py ... --docs-only --audit audit.md --baselines baselines.md`.
6. Baselines: `python baselines.py results/bench/v9 results/bench/hand_v1 baselines.md` once the arms are scored
   (`scripts/benchmark/score.sh` with `GOLD=data/raw/labels_final_v9 GOLD_TAG=v9 HAND_TAG=hand_v1`).
7. Before the upload: reserve the DOI on Zenodo (`ZENODO_TOKEN=... python zenodo.py reserve <package>`: a draft with
   the package's metadata; `--sandbox` for a dry run on sandbox.zenodo.org), rebuild the documents with
   `DOI=... DATE=... VERSION=1.0.0` (`v1_docs.sh`, `ZENODO=1`), then `python check_package.py <package>` must print
   OK. Then `python zenodo.py upload <package>.zenodo` (re-runnable; skips files already uploaded) and
   `python zenodo.py metadata <package>`. Reserve on the folder you upload (the draft is keyed by its name): build
   the v1.0.0 package first. The model: `python zenodo.py model ~/v1/model --package <package>` (its own record,
   since the licence differs). The script never publishes: check the drafts on Zenodo and press Publish.
   The full command sequence is in `docs/SUBMISSION.md`.
8. Publishing: ČZU has permitted publication (the author, 2026-11-21). The email draft in `docs/release_v1/` is only for the optional metadata (trees, missing scans).
