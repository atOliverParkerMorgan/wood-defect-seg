# Agent-reviewed annotation of the unannotated logs

The goal is labels for the 31 unannotated logs that are good enough for a benchmark, without
painting voxels by hand. Models produce the geometry. A small classifier, then a vision agent,
then a human decide only what is still in doubt, and every step is measured on the five
annotated logs before it is trusted.

This follows the AbdomenAtlas-8K design (Qu et al., NeurIPS 2023): several models to reduce the
bias of any single one, automatic error detection, and humans revising only the flagged
regions.

## The pipeline

```
teacher (Dataset002 e02, 5-fold) ──┐
student (Dataset011 e02, 5-fold) ──┴─► majority vote ─► consensus labelmap + agreement map
                                        │
                                        ▼
            components of each defect class (union of all voters, 26-connected)
                                        │  features in mm, intensities relative to the log's wood
                                        ▼
            real-vs-spurious filter (trained on the annotated logs' held-out predictions)
               p ≥ 0.85 keep · p ≤ 0.15 delete · < 1 mm³ delete · bark shell keep
                                        │ uncertain + 3 % random audit
                                        ▼
            review images ─► agent (Claude, or GLM first) ─► confident agent verdicts applied
                                        │ agent unsure / agent vs filter conflict / audit
                                        ▼
            human review page (keyboard, ~5 s per item) ─► final labelmap + provenance
                                        │
                                        ▼
            optional: Slicer + nnInteractive for the few real corrections
```

- **Consensus.** Ties go to healthy wood, so a defect needs a real majority. Components are
  taken from the *union* of voters, so a defect only one model saw is still reviewed rather
  than silently dropped.
- **Defaults.** Every component has a default decision, so each log has a complete labelmap
  (`final/<log>.nii.gz`) before anyone reviews anything. Review only changes decisions.
- **Precedence.** A human decision beats the agent, and the agent beats the default. An agent
  verdict contradicting a default the filter was confident about is *not* applied; it goes to
  the human queue instead.
- **Provenance.** `final/provenance.json` records how many components of each class were
  decided by which source, so the paper can say exactly how the labels were made.

## Commands (cluster, from the repo root)

```bash
# 1. benchmark on the annotated logs + train the filter  (cpu, ~1-3 h)
sbatch scripts/submit_annotation_gold.sh
cat data/annotation/gold_benchmark/summary.json data/annotation/filter/report.json

# 2. every unannotated log: consensus, components, filter, review images, first final labels
poetry run wood-seg annotate cases --list
sbatch --array=0-30%6 scripts/submit_annotation_cases.sh

# 3. after agent/human review: rebuild a log's final labels
poetry run wood-seg annotate apply data/annotation/cases/DUB_10 \
    --agent data/annotation/cases/DUB_10/agent_claude.jsonl \
    --human data/annotation/cases/DUB_10/human_decisions.json

# 4. collect whatever still needs a human into one review page
poetry run wood-seg annotate review-queue
```

## Agent review (your laptop, where Claude Code is logged in)

```bash
scripts/annotation_sync.sh pull DUB_10                       # tasks + images
python3 scripts/agent_review.py review data/annotation/cases/DUB_10/tasks.json \
    --out data/annotation/cases/DUB_10/agent_claude.jsonl
scripts/annotation_sync.sh push DUB_10                       # decisions -> cluster
```

- **Backend.** It uses the `claude` binary bundled with the VS Code extension (override with
  `WOODSEG_CLAUDE_BIN`) and your subscription.
- **Resumable.** If the usage limit is hit, the run stops cleanly. Run the same command again
  after the reset and it continues where it stopped.
- **Second subscription.** Log in once in a separate config directory:
  `CLAUDE_CONFIG_DIR=~/.claude-second <claude> /login`. Then run
  `CLAUDE_CONFIG_DIR=~/.claude-second python3 scripts/agent_review.py review ... --shard 1/2`
  while the first account runs `--shard 0/2`, each writing its own `--out` file.
- **GLM.** Put the following in `~/.config/wood-seg/glm.env` (outside the repo, never
  commit it):

  ```
  ANTHROPIC_BASE_URL=https://api.z.ai/api/anthropic
  ANTHROPIC_AUTH_TOKEN=<your Z.ai key>
  Z_AI_API_KEY=<your Z.ai key>
  API_TIMEOUT_MS=3000000
  ```

  Then run with `--backend glm --env-file ~/.config/wood-seg/glm.env`. The images go through
  Z.ai's vision MCP server (`npx @z_ai/mcp-server`, which needs Node ≥ 22).
- **Scoring an agent.** `python3 scripts/agent_review.py evaluate
  data/annotation/gold_benchmark/tasks.json <decisions.jsonl>` compares it with the old
  annotation and with the filter, on the same items.

## Human review page

`scripts/annotation_sync.sh pull review` fetches the page; open
`data/annotation/review/index.html` in a browser (it works offline).

- **Keys.** `K` keep, `D` delete, `2`–`6` relabel to Knot / Rot / Bark / Crack / Insect,
  `U` unsure, `←`/`→` move, `Z` undo.
- **Saving.** Progress is saved in the browser. When you are done, **Export decisions** and
  push the file with `scripts/annotation_sync.sh push-human <file> <log>`.

## Corrections in 3D Slicer with nnInteractive (optional)

```bash
ssh cluster.in.fit.cvut.cz 'cd wood-defect-seg && sbatch scripts/submit_nninteractive_server.sh'
scripts/nninteractive_tunnel.sh          # prints the URL and API key for Slicer
scripts/annotation_sync.sh pull-slicer DUB_10
```

1. In Slicer, install **NNInteractive** from the Extensions Manager and paste the URL and
   key into its Configuration tab.
2. In the Python console, run `exec(open("slicer/load_prediction.py").read())` and then
   `load_annotated("data/annotation/slicer/DUB_10")`.
3. Red marks where the models disagreed. A click inside a missed defect gives its 3D outline.
4. Export with `export_correction(...)` and push it with
   `scripts/annotation_sync.sh push-corrected <file> DUB_10`.

## What the numbers mean

The only reference is the old CVAT annotation of five logs, and it is imperfect. Every
accuracy below is agreement with that annotation, not with the truth. Where a model and the
reference disagree, either can be wrong, and some disagreements are the model being right.

## Results

(Filled in by the gold benchmark and the pilot; see the end of this file.)
