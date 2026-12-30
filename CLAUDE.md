# For agents: read first

- **Notes from earlier sessions:** [docs/AGENT_NOTES.md](docs/AGENT_NOTES.md). It covers the
  environment, data layout, bark physics, failed approaches and what the user expects.
- **Versions and history:** [docs/VERSIONS.md](docs/VERSIONS.md) (releases, gold versions, tags; facts in
  `configs/versions.json`, `wood-seg versions`) and [docs/TIMELINE.md](docs/TIMELINE.md). Scripts default to
  `current` in the registry, so a new release changes one line there.
- **Crack, rot or knot labels:** read [docs/DEFECT_ANNOTATION_GUIDE.md](docs/DEFECT_ANNOTATION_GUIDE.md)
  before planning (also the project skill `improving-defect-annotations`).
- **Cluster:** `nmcli connection up fit-vpn` before every ssh batch. Heavy work goes through
  `sbatch`, never the login node. `poetry` is in `~/.local/bin`.
- **Agent runs:** ask before any run that spends the user's Claude subscription or cloud credits,
  and give the item count. Merges into `master` are the user's decision.
- **Local tests:** use a scratch venv. `PYTHONPATH=src python -m pytest tests -q
  --ignore=tests/test_smoke_pipeline.py --ignore=tests/test_losses.py`.
- **Volumes:** NIfTI loads Fortran-ordered. Take slices with `bark.pipeline.slice_of` (a view),
  never `np.take`.

# ClusterFIT (Slurm) reference

Hard facts about `cf-frontend01-prod.cls.in.fit.cvut.cz` (and `02`), discovered the hard
way — check this before setting `--time`/`--mem`/`--partition` on any `sbatch` script.

## Partitions: MaxTime and RAM

| Partition | MaxTime | RAM/node | GPU | Notes |
|---|---|---|---|---|
| `fast` | 1 min | ~63GB | none | |
| `long` | 10 min | ~63GB | none | |
| `serial` | 25 min | ~63GB | none | |
| `gpu2` | 15 min | ~63GB | 1x a100_40 | |
| `gpu` | **7 days** | ~63GB | 1x (a100_40 / a100_80 / l40_48 / p100_16 / v100_32, varies by node) | main GPU queue for training/prediction |
| `cpu` | **7 days** | ~63GB | none | same RAM ceiling as `gpu` — does NOT help with OOM, only gives more time |
| `amd` | **14 days per `scontrol` on 2026-10-18 (it was 4h on an earlier check, documented "6h"; check again)** | **~500GB** | AMD Instinct MI210 (ROCm, NOT usable — our PyTorch is CUDA-only, `+cu124`) | **only 1 node right now** (`cf-prod-node-051`, `TotalNodes=1` per `scontrol show partition amd`) — despite two nodes being documented, only one was actually in the partition when checked. The only real high-RAM option, but the 4h cap is real and jobs requesting more just sit `PD (PartitionTimeLimit)` forever. Array-job concurrency (`%N`) is meaningless here beyond 1 — everything serializes on the single node regardless. |
| `vip` | 24h | ~63GB | | |

**Key gotcha #1**: `gpu`/`gpu2`/`cpu`/`fast`/`long`/`serial` nodes all have the same
**~63-64GB physical RAM** — this is a hardware ceiling, not a Slurm policy, so raising
`--mem` above ~62G on those partitions just fails to schedule ("Memory specification can
not be satisfied"). Only `amd` has more RAM, traded for a strict walltime.

**Key gotcha #2**: the written docs (and this file, once written) can drift from the live
cluster config. `scontrol show partition <name>` is the source of truth — `MaxTime`,
`TotalNodes`, `TRES` (mem/cpu totals) — check it before trusting a number here if a job
gets stuck `PD` for a reason that doesn't match what's written.

**Key gotcha #3**: when any of your jobs ends on a node, all your other processes on that node
are killed (SIGTERM, `ExitCode 0:15`, ends within seconds of the other job). Arrays need
`--exclusive` (one task per node). On the single `amd` node never run two of your jobs at once:
run one job that starts the items itself (`xargs -P`, see `~/rv6/run/rv6_fin.sh`). On 2026-11-12 a
gold array on `amd` lost 19 of 21 tasks this way.

## GPU gres names (for `--gres=gpu:<name>:1`)

`p100_16` (16GB) · `v100_32` (32GB) · `a100_40` (40GB) · `a100_80` (80GB) · `mi210` (64GB,
AMD/ROCm — not usable with this project's CUDA-only PyTorch build)

`~/venvs/nnunet-29` (torch 2.14.1+cu130) has no kernels for `p100_16`/`v100_32` (compute capability < 7.5;
"no kernel image is available" on node 024, 2026-12-12): its jobs need `--exclude=cf-prod-node-[021-026,038]`.

## Practical implications for this repo

- **nnU-Net prediction OOM** ("Segmentation export worker died... insufficient CPU RAM"):
  this is a CPU-RAM issue in the resample/export step, not GPU memory — happens on large
  CT volumes regardless of fold count. Options in order: reduce `-nps`/`-npp` to 1
  (`predict`/`pseudo-label` CLI flags), then fall back to `--device cpu` on the `amd`
  partition for cases that still fail (see `scripts/submit_pseudo_cpu_fallback.sh`) —
  **always as an array job** (one case per task), since 6h has to cover a single case,
  not the whole batch.
- **Training/large fold-ensemble jobs**: use `gpu` or `cpu` partitions (7-day cap), never
  `amd` — 6h is too short for a full training run.
- Before requesting unusual `--mem`/`--time`, check `sinfo -o "%P %m %G"` and
  `scontrol show partition <name> | grep -i maxtime` rather than guessing.

See [docs/CLUSTER.md](docs/CLUSTER.md) for the actual submission scripts and workflow.
