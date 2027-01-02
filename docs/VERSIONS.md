# Versions

What carries a version in this project, where each version lives, and how to make the next one. The facts are in
[`configs/versions.json`](../configs/versions.json); `wood-seg versions` prints them, and scripts take their defaults
from it (`wood_seg/versions.py`). The project's history in dates is in [TIMELINE.md](TIMELINE.md).

## The schemes

| what | version | example | where |
|---|---|---|---|
| Label release (31 logs + 21 gold parts) | date `YYYY-MM-DD` | `2026-11-18` | `data/release/final_labels_<id>/` (cluster), git tag `labels/<id>`, the review page's `release` field |
| Published dataset | `v<major>.<minor>` | `v1.0` | chosen at the freeze (`NEXT_PHASE.md`, phase 0): one dated release and its gold; git tag `dataset/v1.0` on the same commit as its `labels/<id>`; a later round that changes labels is v1.1 |
| Gold parts (the 21 hand-labelled parts through the rules; the paper and the published dataset call them the *test labels*) | integer `vN` | `v8` | `data/raw/labels_final` (v1), `data/raw/labels_final_v<N>`; scores `data/annotation/final_gold[_v<N>]` |
| Code | git commit | `labels/2026-11-18-36-g97b73b3` | `wood-seg --version` (`git describe` against the release tags) |
| Python package | `0.<releases>.<fix>` | `0.9.0` | `pyproject.toml`; the minor version counts the label releases (0.9 is the code line of the ninth, 2026-11-20) |
| The author's drawings | dated dump | `pins_2026-11-17.json` | `data/annotation/human_review2/` (raw dumps `raw_<date>/`) |
| Review page | artifact version | DmXb v20 | claude.ai artifact `DmXbTGYaXBzQoBmNCddXWk` (gmail account); round 1 was `TsXbdczB7wn4g9aPSu5oJt` (dthub account) |
| Models | nnU-Net dataset + config | `d2:e02_baseline` | `data/nnUNet_results/` (cluster) |
| Benchmark | dataset + arm + code tag | Dataset012, b05, `bench/2026-11-18` | `results/bench/<gold>/<model>.json` (cluster) |

A release names the code that built it (the README's commit, the tag), its gold version and the drawings it read.
A gold version changes whenever any rule that `annotate final-gold` runs changes the 21 parts; a release can keep the
previous gold only if none did. Scores are only comparable against the same gold version.

## Releases and gold versions

Generated from the registry (`wood-seg versions --markdown`; `tests/test_versions.py` fails when this block is stale).
"Pipeline vs its gold" is the zero-labour procedure scored against that release's gold (mean Dice of classes 1-6, and
insect damage), as written by `annotate final-gold`.

<!-- versions:begin -->
| release | code | branch | gold | pipeline vs its gold: mean (insect) | drawings in | run home |
|---|---|---|---:|---|---:|---|
| 2026-10-13 | `26c2bf6` | master | v1 | 0.797 (0.359) | – | `~/final_run` |
| 2026-10-19 | `1d4a431` | review-fixes | v2 | 0.784 (0.282) | – | `~/review_fix` |
| 2026-10-26 | `d426d11` | review-2 | v3 | 0.796 (0.353) | – | `~/rv2` |
| 2026-10-27 | `013f571` | review-2 | v4 | 0.792 (0.327) | 504 | `~/rv3` |
| 2026-10-29 | `7670ea0` | review-2 | v5 | 0.791 (0.327) | 226 | `~/rv4` |
| 2026-11-12 | `47e82d4` | review-2 | v6 | 0.791 (0.328) | 117 | `~/rv6` |
| 2026-11-14 | `74db461` | review-2 | v7 | 0.793 (0.340) | 106 | `~/rv7` |
| 2026-11-18 | `62b6e9e` | review-2 | v8 | 0.831 (0.569) | 271 | `~/rv8` |
| 2026-11-20 | `d4ac6a7` | review-2 | v9 | 0.822 (0.568) | 227 | `~/rv9` |
| 2026-11-26 | `b6c085c` | review-2 | v10 | 0.819 (0.553) | 22 | `~/rv10` |
| 2026-12-01 | `2d043d9` | review-2 | v10 | 0.819 (0.553) | 0 | `~/rv12` |
| 2026-12-02 | `ba83dcd` | review-2 | v10 | 0.819 (0.553) | 6 | `~/rv13` |

| gold | folder | date | what changed |
|---:|---|---|---|
| v1 | `data/raw/labels_final` | 2026-10-13 | CVAT + bark layer + dub_37 rot fix (labels_bark_v2) + knot stubs + crack redraw + background/wood |
| v2 | `data/raw/labels_final_v2` | 2026-10-18 | void step, crack transverse fix (dub_37_part4 false insect), speckle fix |
| v3 | `data/raw/labels_final_v3` | 2026-10-26 | review 2 round 1 rules (reconcile, bark trim, knot stripe) |
| v4 | `data/raw/labels_final_v4` | 2026-10-27 | round 2 rules (bark refine, insect holes); dub_11 gains gold insect |
| v5 | `data/raw/labels_final_v5` | 2026-10-29 | round 3 rules (dim tissue split, air bubbles in bark) |
| v6 | `data/raw/labels_final_v6` | 2026-11-12 | round 4 rules (crack mouths) |
| v7 | `data/raw/labels_final_v7` | 2026-11-15 | round 5 rules (pockets, crack in rot, knot specks) |
| v8 | `data/raw/labels_final_v8` | 2026-11-18 | round 6 rules (galleries, tissue specks); insect now agrees with the rules, not with the hand labels (vs hand 0.215) |
| v9 | `data/raw/labels_final_v9` | 2026-11-20 | gold bark audit: bark over bare wood removed on dub_11/dub_37/dub_3 (bark-refine --gold --gold-gate, veto = hand bark); approved by the author |
| v10 | `data/raw/labels_final_v10` | 2026-11-22 | gold v9 with the hand annotators' insect kept in the insect/crack one-object step (final-gold --spare-hand-insect, the author's choice of 2026-11-21): 108,414 of 108,433 hand insect voxels stay Insect (dub_37 had 70 % turned to Crack) |

Scripts default to release **2026-12-02** and gold **v10** (`current`).
<!-- versions:end -->

**Dataset v1.0.0 (Zenodo, 10.5281/zenodo.25773471)** ships label release `final_labels_2026-12-24` as `labels.nii.gz` and release 2026-12-02
as `labels_benchmark.nii.gz`: every benchmark number belongs to models trained on 2026-12-02 (`current` above) and gold v10, the
published *test labels* (`test/*/labels.nii.gz`).

**Newer label folders, not registered and not tagged**: `final_labels_2026-12-18b` (round 12; the training data of the architecture runs in
the paper, `Dataset018_WoodR12`), `final_labels_2026-12-23` (round 13), `final_labels_2026-12-23b` (round 14: the reviewers' open notes and the
author's overwritten drawings, nine logs) and `final_labels_2026-12-24` (round 15: the final review of all logs; **the newest labels**, the ones in
dataset v1.0.0). `scripts/slicer_review.sh` opens the newest folder it finds.

Inputs that are never rebuilt: `data/raw/labels` (the CVAT hand labels, never written), `data/raw/labels_bark_v2`
(CVAT + the bark layer + the dub_37 rot fix, 2026-10-11/12), `data/raw/labels_crack_v2` (the crack study, 2026-10-12).

## Making a release

1. Rebuild and QA as the round's spec says. The run home `~/rv<N>/` holds the drivers (`run/`), the labels before the
   run (`final_before/`) and the code tarball. Make the tarball with `git archive` (it stamps the commit into
   `src/wood_seg/_commit.txt`), not `tar` of a working tree.
2. Write `scripts/review2/RELEASE_README_<id>.md` and commit it; the README names that commit.
3. `build_release.py data/release/final_labels_<id> <sha>` (it writes `release.json` with the id, commit, gold version
   and inputs; `PINS_FILE=` and `GOLD_PREV=` fill in the rest), then check `SHA256SUMS`.
4. `git tag -a labels/<id> <sha> -m "..."`, add the release (and the gold version, if it changed) to
   `configs/versions.json`, set `current` once the release is final, and regenerate the table above
   (`wood-seg versions --markdown`). Bump the package's minor version.
5. Copy the run home's drivers into `scripts/runs/<home>/` (see its README) so the recipe outlives the cluster account.
6. Pushing the branch and the tags (`git push origin <branch> --tags`) and merging into master are the author's call.

## Known gaps (2026-11-20)

- Releases before 2026-11-20 have no `release.json`; the registry and the tags stand in for it.
- The per-log `final/provenance.json` does not name the code. Add `versions.code_version()` to `_write_final`
  (`annotation/cli.py`) after the round-7 release.
- Some cluster code tarballs were made with `tar` from a working tree, so only their folder names say which commit
  they hold: `~/rv8/code.tar` and `~/rv9/code_g.tgz` (d67ba78 per the round-7 session). The benchmark tarballs and
  `~/rv9/code_c99.tgz` came from `git archive`; `git get-tar-commit-id < file.tar` prints their commit.
- Nothing after `labels/2026-10-29` is pushed: `master` (with the round 1-5 merge), `review-2`, `tidy-2026-11`,
  `cleanup-2026-11-20` and every tag exist only on this laptop.
