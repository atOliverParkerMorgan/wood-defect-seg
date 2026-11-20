# Run homes: the drivers that built each release (verbatim, do not run)

Each review round ran from its own cluster home (`~/rv<N>/run/`, `~/final_run/`, `~/review_fix/`), with drivers
copied from the previous round and edited (`rv7 -> rv8`). Those drivers lived only on the cluster. They are copied
here unchanged, as the record of how each release and gold version was built. Paths, job ids and case lists are
hard-coded for that round. To run something again, start from the current round's copy, not from here.

Copied 2026-11-20 (only `*.sh`, `*.py`, `*.md`). `~/rv9` (round 7) was still running and is not here yet; copy it after
the 2026-11-20 release. `~/rv5` had no drivers (page renders only).

| folder | cluster home | built | entry points |
|---|---|---|---|
| `final_run/` | `~/final_run` | release 2026-10-13, gold v1 | `run.sh`, `final_apply.sh`, `final_gold.sh`, `qa.sh`, `build_release.py` |
| `review_fix/` | `~/review_fix` | release 2026-10-19, gold v2 | `amd_full.sh`, `rv_all.sh`, `release.sh` |
| `rv2/` | `~/rv2/run` | release 2026-10-26, gold v3 | round 1 (`run_all.sh`, `release.sh`) |
| `rv3/` | `~/rv3/run` | release 2026-10-27, gold v4 | round 2, 504 pins (`rv3_log.sh`, `rv3_gold.sh`, `rv3_post.sh`, `release.sh`) |
| `rv4/` | `~/rv4/run` | release 2026-10-29, gold v5 | round 3 (`rv4_post*.sh`, `release.sh`) |
| `rv6/` | `~/rv6/run` | release 2026-11-12, gold v6 | round 4 (`rv6_log.sh`, `rv6_gold.sh`, `rv6_post.sh`) |
| `rv7/` | `~/rv7/run` | release 2026-11-14, gold v7 | round 5 (`rv7_full.sh`, `rv7_gold.sh`, `rv7_post.sh`, `rv7_release.sh`) |
| `rv8/` | `~/rv8/run` | release 2026-11-18, gold v8 | round 6 (`rv8_full.sh`, `rv8_gold.sh`, `rv8_post.sh`, `rv8_release.sh`) |
| `bench/` | `~/bench/run` | Dataset012 arms b05/b05c | `b05_prep.sh`, `b05_locs.sh`, `b05_train.sh`, `launch_r6.sh` |

Where a script also exists under `scripts/final_labels/`, `scripts/review_fixes/` or `scripts/review2/`, the copy
there is the maintained one. The versions of everything are in `docs/VERSIONS.md`.
