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

## Agent review in Claude Code cloud sessions (uses the cloud credits)

The cloud credits only apply to cloud sessions, which cannot see this laptop or the cluster. So
`scripts/cloud_annotation.py` packages the review queue into a separate **private** GitHub repo, a
cloud agent works through it and commits its decisions, and `import` brings them back. The local
`agent_review.py` route above is unchanged.

What the cloud agent sees: the image (as ~80 KB JPEGs), the proposed class and the size. It does
not see the filter probability, the default decision or any answer. The queue is split into 67
shards of up to 40 items, plus a 60-item **calibration shard** taken from your annotated logs.

```bash
# once: create an EMPTY PRIVATE repo on GitHub, e.g. wood-annotation-queue, then
scripts/annotation_sync.sh pull review                     # the queue pages/images (if not already local)
scripts/cloud_annotation.py export --repo git@github.com:<you>/wood-annotation-queue.git --push
scripts/cloud_annotation.py prompt --sessions 4            # prints the prompts to start sessions with
```

1. **Calibration first.** Start ONE cloud session on the queue repo with the `SHARD gold` prompt.
   When it finishes: `scripts/cloud_annotation.py import`. It prints the agent's accuracy against
   the old annotation, per class. Trust it only where it clearly beats the filter.
2. **Then the queue.** Start up to 4 sessions with the `SESSION k/4` prompts (web: claude.ai/code,
   pick the queue repo; CLI, untested here: `cd data/annotation/cloud_batch && claude --cloud "<prompt>"`).
   A session that runs out of allowance simply stops; start a new one with the same prompt and it
   skips what is done.
3. **Bring the decisions back:** `scripts/cloud_annotation.py status` shows progress;
   `scripts/cloud_annotation.py import --push` writes `agent_cloud.jsonl` into each log, sends them
   to the cluster and queues the label rebuild. Then pull and open the review page as usual: only
   what the agent left unsure or that conflicts with the filter remains.

The images stay in the queue repo (private, ~185 MB). Delete the repo when you are done.

## Human review page

`scripts/annotation_sync.sh pull review` fetches the page; open
`data/annotation/review/index.html` in a browser (it works offline).

- **Keys.** `K` keep, `D` delete, `2`–`6` relabel to Knot / Rot / Bark / Crack / Insect,
  `U` unsure, `←`/`→` move, `Z` undo.
- **Saving.** Progress is saved in the browser. When you are done, **Export decisions** and
  push the file with `scripts/annotation_sync.sh push-human <file> <log>`.

## Partially scanned ends (label 7 = ignore)

At both ends of a whole-log scan, the log is entering or leaving the field of view: only part of
the cross-section is there and the CT is blurred. The annotated logs contain no such slices, so
the models never learned them. Those slices are marked **7, "Ignore (partial scan)"** in the
final labels (a grey segment in Slicer). The CT is kept whole. Review queues skip blobs that lie
there, evaluation does not score them, and `wood-seg prepare` crops them off a training case,
because the trainer's losses do not handle an ignore label.

How a slice is judged: the log's cross-section (the largest bright region) must reach 80 % of a
reference (the clean ends of the annotated logs dip to 86 % in CT area, so 90 % would cut them). The reference is the median 10–25 % of the length in from that end, so a tapering log
is not cut. An end that had partial slices loses 5 mm more, for the blur. An end that starts on
a full cross-section is not trimmed.

```bash
sbatch --array=0-30%6 scripts/submit_scan_range.sh          # per log: range, QA image, rebuilt labels
poetry run wood-seg annotate scan-range-report               # data/annotation/scan_ranges/index.html
```

Scroll the report once. Logs marked **CHECK** have an end whose reference already looks partial
(e.g. an obliquely cut end), so look at those first. To correct a cut, add
`"override": {"start": s, "end": e}` (half-open slice range) to that log's
`data/annotation/cases/<log>/valid_range.json`, then run
`poetry run wood-seg annotate apply data/annotation/cases/<log>`. Re-running `scan-range` keeps
the override.

## Bark as a layer

Bark is relabelled on every log, the annotated ones included, as the layer between the log's outer
surface and the bark/wood boundary (definition in `ANNOTATION_GUIDELINE.md`). Per log there are three
candidate boundaries:

- **D**, the default, is a smooth curve under the bark at its grey step. It is solved in a polar
  frame where the rings run level, lies below the furrows, and goes under air gaps of lifting bark
  (`bark/polar.py`).
- **A** is the nnU-Net models' inner bark edge, smoothed.
- **B** is classical image analysis.

D is right on bright furrowed bark over dark sapwood (DUB_14/16/18/22/40), where the models miss
about half the bark. A is right on two-layer bark (dub_11), where D stops at the first grey step,
about 5 mm too shallow. Each log gets a proposed line, D where A misses more than 30 % of D's bark
and A otherwise, and you confirm it on the review page next to unwrapped strips of the log.

A sector (45 degrees x 100 mm) is listed where D and A differ by more than 3 mm. You open it only
to make an exception; otherwise it gets the log's line. What was learned on real data is in
`AGENT_NOTES.md`. The design and the decisions taken while building it are in
`docs/superpowers/specs/2026-10-08-bark-layer-design.md` and the plan.

On the cluster:

```bash
sbatch --array=0-30%6 scripts/submit_bark.sh            # candidates + QA image per log (~25 min each)
GOLD=1 sbatch --array=0-20%6 scripts/submit_bark.sh     # the 21 annotated parts
# a log that stops for lack of bark examples: rerun it once the others are done
sbatch --partition=cpu --time=04:00:00 --mem=32G --wrap "poetry run wood-seg annotate bark-tasks"
```

Agent review (cloud credits), on the laptop:

```bash
scripts/annotation_sync.sh pull bark_queue
scripts/cloud_bark.py export --repo git@github.com:<you>/wood-bark-queue.git   # prints item count + MB
scripts/cloud_bark.py prompt --sessions 4        # start the sessions with these
scripts/cloud_bark.py status
scripts/cloud_bark.py import --push              # -> bark_queue/agent_bark.jsonl on the cluster
```

Your review, then writing the bark into the labels:

```bash
# cluster
sbatch --partition=cpu --time=04:00:00 --mem=32G --wrap "poetry run wood-seg annotate bark-report"
# laptop
scripts/annotation_sync.sh pull bark_review      # open data/annotation/bark_review/index.html
scripts/annotation_sync.sh push-bark ~/Downloads/human_bark_<date>.json
# cluster
APPLY=1 sbatch --array=0-30%6 scripts/submit_bark.sh            # final labels of the 31 logs
APPLY=1 GOLD=1 sbatch --array=0-20%6 scripts/submit_bark.sh     # gold v2 -> data/raw/labels_bark_v2/
```

Per log, `bark/` holds:

- `boundary.npz` (candidates);
- `sectors.json`;
- `qa.png` (the three candidates on six slices);
- `layer.nii.gz` (0 outside, 1 wood, 2 bark);
- `status.json`, with the applied default line.

Precedence per sector: you > agent (confidence >= 0.7) > the log's line (yours, otherwise the
proposal). Inside the layer every class becomes Bark; outside it,
old Bark becomes Healthy wood or Background. `data/raw/labels/` is never written.

Known limits. Dice against the old CVAT bark on the 21 annotated parts (2026-10-11):

| | dub_1 | dub_3 | dub_5 | dub_11 | dub_37 | mean |
|---|---|---|---|---|---|---|
| D | 0.80 | 0.77 | 0.81 | 0.68 | 0.26 | 0.643 |
| A | 0.80 | 0.76 | 0.84 | 0.81 | 0.26 | 0.682 |

All 21 parts are proposed A. The models were trained on this annotation, so it favours A. On
dub_37 the old annotation labels air gaps under loose bark as bark, which the guideline calls
background. The bright-bark logs, where D is right and A is not, have no CVAT labels at all.

The review page shows at most 6 spot-check sectors per log (229 of 940 disputed). Sectors where all candidates agree are not reviewed, so the QA sheets
and the review page's overview images are where such misses show. Bark thinner than 1.5 mm is not
labelled. Ingrown bark is not labelled. The deviations from the original design are listed at the
end of the spec.

## Knots near the bark

Two knot problems sit at the bark (the conventions are yours, 2026-10-11; the measurements are in
`DEFECT_ANNOTATION_GUIDE.md`):

- the models call a thin bright band directly under the bark "knot": on DUB_2/35/39 it holds 13–21 %
  of the final knot and chains real knots into one long component;
- since the bark layer took over, real branch stubs that cross the bark became Bark, including four
  of your knot keeps.

The knot step fixes both, per log. A knot voxel up to 4 mm under the bark is real when a path through
knot leads from it 10 mm deep with at most 6 mm of sideways travel; otherwise it becomes Healthy wood,
unless its piece is no larger than 12 mm (a small knot), and it takes the ring rim below it down to 8 mm.
A knot voxel in the bark layer stays Knot when it lies straight out (within about 25°) from a knot at
least 6 mm below the bark/wood boundary. Your knot keeps are never removed and always stay Knot in the
bark. Nothing else of the knots changes: away from the bark the models' outlines stay (a knot-axis
outline solver was tested and lost to them). The images draw only knot that stays Knot.

`apply` runs the step unless you chose "leave as is": your decision on the current version counts,
else your latest one on an earlier version, else the proposal, apply (2026-10-13). The page proposes
your earlier decision and has "Accept all proposals".

On the cluster (the step writes `knot/report.json` and images per log; no labels change):

```bash
sbatch --array=0-30%8 scripts/submit_knot.sh               # the 31 logs (~10 min each)
GOLD=1 sbatch --array=0-20%8 scripts/submit_knot.sh        # the annotated parts: knot Dice before/after
sbatch --partition=cpu --time=00:30:00 --mem=8G --wrap "poetry run wood-seg annotate knot-report"
```

Your review, then the labels:

```bash
# laptop
scripts/annotation_sync.sh pull knot_review      # open data/annotation/knot_review/index.html
scripts/annotation_sync.sh push-knot ~/Downloads/human_knot_<date>.json
# cluster: rebuild the final labels (the knot step runs for logs marked apply)
sbatch --partition=cpu --time=04:00:00 --mem=48G --wrap "poetry run wood-seg annotate apply-all"
sbatch --partition=cpu --time=01:00:00 --mem=24G --wrap "poetry run wood-seg annotate knot-gold"   # gold v2
```

`knot-gold` gives CVAT's knot stubs through the bark back to gold v2 (about 0.13 % of the gold knot)
and touches no other voxel. Do not use `APPLY=1 GOLD=1 submit_bark.sh` for this: it rebuilds gold v2
from the CVAT labels and would undo later fixes to gold v2, such as the rot fix on dub_37
(2026-10-12).

A decision belongs to one revision: the thresholds and the log's `bark/layer.nii.gz`. A new bark
layer or new thresholds void it, and the log is assembled as before until you decide again. When the
step ran, `knot/applied.json` holds its counts.

## Rot as outline levels

Rot (label 3) is chosen per log as a nested outline level, with exceptions per object. The design, the
user's conventions (Q1–Q6, 2026-10-11) and what was measured are in
`docs/superpowers/specs/2026-10-11-rot-levels-design.md`. In short:

- **Levels** per voxel: **Core** = both models (the consensus, today's labels), **Wide** = either model,
  **Soft** = the two models' mean rot probability ≥ 0.3 (only where probability maps exist). An object
  is a connected piece of all levels.
- **Conventions.** Rot is decayed tissue only (dark, mottled, rings broken, cavities). Stained wood with
  intact rings and the dried sapwood band are wood. A dark knot centre thinner than 3 mm is knot. Air
  enclosed in rot is rot; only a crack that runs on into sound wood is crack (`postprocess(...,
  rot_convention="enclosed")`). On the 31 logs the stored voters still carry the old rule (rot touching a
  crack becomes crack); that changes only with a re-prediction (GPU stage 2, not run).
- **Proposal.** Wide per log, Core on a dried-sapwood log whose Wide adds rot near the surface. Proposed
  not rot: a small dark knot centre (`small_knot_core`), an object off the log, outside the convex hull of
  its cross-section (`outside_log`, the scanner cradle), and an object mostly in rot the component filter
  deleted (`filter_deleted`). Objects mostly beyond the valid scan range (`scan_end`) become label 7 and
  are not shown.
- **Soft** is hidden on the page: on the annotated parts no probability threshold (0.05–0.3) beat Wide.
- **Q5 gold fix.** `rot-gold-fix` rebuilds dub_37's gold v2 as CVAT + bark layer + fix: CVAT rot pieces
  under 15 mm deep that the models call bark/air or knot, except voxels a model calls rot. 25.8 of 68.4
  cm³ removed. The gallery `data/annotation/rot_review/gold_fix/index.html` shows them. The crack
  session derives `labels_crack_v2` from `labels_bark_v2`: tell it before changing `labels_bark_v2`.
- **The old crack rule on the 31 logs** cannot be undone from the stored voters (turning tissue-dense
  crack voxels back into rot drops dub_1 from 0.80 to 0.11). Only GPU stage 2 (re-prediction, about 50
  GPU-hours) brings the Q3 convention to them.
- **Your earlier component decisions win.** An object mostly inside rot you deleted is not rot; voxels of
  any other component you decided, and all insect damage, are never changed.
- **Where it fits.** Step 1b of `apply`, after the component decisions and before the bark layer.

On the cluster (from the repo root):

```bash
sbatch --array=0-9%4 scripts/submit_rot_probs.sh        # GPU stage 1: probabilities of the 21 parts
GOLD=1 sbatch --array=0-20%6 scripts/submit_rot.sh      # levels of the 21 annotated parts (calibration)
sbatch --array=0-30%6 scripts/submit_rot.sh             # levels, objects, images of the 31 logs
poetry run wood-seg annotate rot-gold-fix               # Q5: dub_37's stub and band rot out of gold v2
sbatch --partition=cpu --time=01:00:00 --mem=8G --wrap "poetry run wood-seg annotate rot-report"
```

Review and apply:

```bash
scripts/annotation_sync.sh pull rot_review              # open data/annotation/rot_review/index.html
scripts/annotation_sync.sh push-rot ~/Downloads/human_rot_<date>.json
poetry run wood-seg annotate rot-score                  # your choices on the 5 annotated logs vs gold v2
APPLY=1 sbatch --array=0-30%6 scripts/submit_rot.sh     # rebuild final labels with your levels
```

Per log, `rot/` holds `levels.nii.gz` (0, 1 core, 2 wide, 3 soft), `objects.nii.gz` (object ids),
`objects.json` (per object: volumes per level, depth, thickness, shell classes, kinds, sample voxels),
`meta.json` (proposal, convention), `img/` (review images), `history/` (earlier revisions, so object
choices move to the new objects after a rerun) and `status.json` after `apply`.

## Cracks redrawn from the CT

A crack is labelled as its air gap plus one voxel on each side, computed from the CT the same way on every
volume (definition in `ANNOTATION_GUIDELINE.md`, design in `docs/superpowers/specs/2026-10-11-crack-labels-design.md`).
The models' (or CVAT's) crack labels are the seeds: they say where a crack is; the CT says its width.
Rules: the gap under lifting bark is background, the pith is not a crack, thin networks in one cross-section
go to Insect, a crack runs at least 10 mm along the log.

```bash
# the 21 annotated parts: gold v2 crack (data/raw/labels_crack_v2/) and the held-out check
GOLD=1 sbatch --array=0-20%6 scripts/submit_crack.sh
EVAL=1 sbatch --array=0-20%6 scripts/submit_crack.sh
sbatch --partition=cpu --time=00:20:00 --mem=4G --wrap "poetry run wood-seg annotate crack-eval-report"
# the 31 logs: redraw, possible missed cracks, review images (final labels are not touched)
sbatch --array=0-30%6 scripts/submit_crack.sh
sbatch --partition=cpu --time=01:00:00 --mem=8G --wrap "poetry run wood-seg annotate crack-report"
# laptop
scripts/annotation_sync.sh pull crack_review       # open data/annotation/crack_review/index.html
scripts/annotation_sync.sh push-crack ~/Downloads/human_crack_<date>.json
# cluster: mark the cracks applied (approved and unreviewed logs; flagged logs are held) and rebuild
APPLY=1 sbatch --array=0-30%6 scripts/submit_crack.sh
# or, for one later rebuild of everything: poetry run wood-seg annotate crack-apply --index i --no-rebuild
```

On the review page you approve or flag each log, keep or delete up to three possible missed cracks, and accept
or reject that your insect→crack relabels of thin cross-section networks go back to Insect. A relabel goes back
when the transverse rule takes it, or when the redraw keeps less than half of it as crack (a network under 15 mm
across and under 10 mm along the log); without that, its air became Background inside the wood (fixed 2026-10-13).
Rejecting keeps them as crack, spared from the transverse rule and from the size rules. Decisions belong to
a revision of the log's codes (`crack/stats.json` "rev"); a rerun makes a new revision. `crack-apply` reruns a log
whose review kept a candidate or rejected the reversal, then rebuilds its final labels. A rerun of a log whose redraw is
already applied starts from the labels before the redraw (`_decided` without the crack codes), not from `final/`.
Where you did not review a log, its proposal is applied (your decision of 2026-10-13); a flagged log is held, and an
earlier apply of it is undone.

Held-out check, 2026-10-12 (models against the old CVAT cracks → both redrawn):

| log | Dice | surface Dice 1 mm | clDice |
|---|---|---|---|
| dub_1 | 0.834 → 0.933 | 0.928 → 0.959 | 0.949 → 0.943 |
| dub_11 | 0.767 → 0.873 | 0.755 → 0.854 | 0.807 → 0.837 |
| dub_3 | 0.778 → 0.871 | 0.922 → 0.924 | 0.901 → 0.899 |
| dub_37 | 0.790 → 0.926 | 0.846 → 0.930 | 0.870 → 0.919 |
| dub_5 | 0.270 → 0.672 | 0.364 → 0.711 | 0.356 → 0.681 |

dub_5's old score was mostly the gap under lifting bark, which CVAT labelled Crack; under it, dub_5 has fine
radial drying checks the models still miss.

## Background and healthy wood

The models label air as Healthy wood. It happens in the image corners outside the reconstruction circle and around
the scanner support: DUB_18 8.8 L, DUB_14 7.1 L, DUB_13 4.2 L, DUB_16 3.0 L, DUB_15 2.8 L, and most of the field of
view on DUB_24 and DUB_28. They also put a one-voxel rim of wood outside the log surface. The cause is in the
training data: on dub_5_part0/1, CVAT filled the air of whole runs of slices as wood (1.0 L and 2.3 L). This also
broke the per-log wood grey in `meta.json` (about −900 on DUB_24/28).

The last step of `apply` (`annotation/background.py`) sets Background and Healthy wood from the CT, after every
other class:

- **The log**, per slice, is the largest material piece (CT above the Otsu air threshold, as for the bark) plus every
  piece of at least 1,000 mm² within 10 mm of it, closed with a 5 mm disc and filled. Cracks that split a section
  leave pieces of 13,000–28,000 mm² 1–2 mm away. Lifted bark plates are at most 2,144 mm². The scanner support
  lies 20–35 mm off the log.
- **Off the log**, Healthy wood and Knot become Background. Log material labelled Background becomes Healthy wood.
- **Air enclosed in rot** (a pocket whose shell is mostly Rot) becomes Rot. **A closed pocket thicker than 6 mm** labelled
  wood becomes Background. That last rule is an open question for you, and `background.json` lists each such
  cavity. **Specks** of Background under 1 mm³ in wood become wood.
- **Split pieces.** The bark layer's "fragment" rule (a loose piece near the log, darker than it) took a
  crack-split sector of gold dub_37_part4 (39 slices, 1.19 M voxels) and two slices of DUB_13 as Bark. A piece of at
  least 5,000 mm² gets back its labels from before the layer.

On the 21 annotated parts (held-out folds, mean over the 5 logs) the step moves the prediction towards the gold:
against gold v2, Background 0.9851 → 0.9856. Healthy wood was 0.9787 → 0.9791 before the split rule; with it,
0.9783, because gold v2 has the dub_37 sector as Bark. Against the corrected gold, Background 0.9980 → 0.9985,
Healthy wood 0.9889 → 0.9903 and Bark 0.9781 → 0.9960. No other class changes.

Per log, `background.json` holds the step's counts and cavities. `meta.json` gets the new wood grey, with the old one
kept as `wood_consensus`.

## Final gold and the zero-labour score

```bash
poetry run wood-seg annotate final-gold          # data/raw/labels_final/: gold v2 + knot stubs + crack redraw + background/wood
poetry run wood-seg annotate final-score         # each part's held-out prediction through every step, vs labels_final
poetry run wood-seg annotate final-score-report  # mean over logs per class; data/annotation/final_gold/summary.json
```

`data/raw/labels` (CVAT) and `data/raw/labels_bark_v2` (gold v2) stay as they are. `labels_final` is rebuilt from
them each time, so the command can be rerun.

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

## Results on the annotated logs (2026-10-01)

All numbers come from held-out folds only: each log is predicted by the models that did not
train on it. Dice is the mean over the five logs, measured against the old CVAT annotation.

**Which models to combine.** Combining the teacher and student by vote is best for rot. It
loses the student's gains on bark and insect damage, which the review recovers. Adding the
other ten configurations does not help: they are near-copies of the teacher and outvote the
student. So no extra GPU time is spent predicting with more models.

| | teacher | student | 2-model vote | 12-model vote |
|---|---:|---:|---:|---:|
| Knot | 0.787 | 0.812 | 0.801 | 0.793 |
| Rot | 0.679 | 0.593 | 0.700 | 0.702 |
| Bark | 0.766 | 0.866 | 0.811 | 0.767 |
| Crack | 0.668 | 0.688 | 0.688 | 0.678 |
| Insect damage | 0.277 | 0.393 | 0.282 | 0.277 |

**Real-vs-spurious filter.** The filter beats the plain vote only for knots (component
accuracy 0.83 vs 0.79) and rot (0.78 vs 0.74). It is worse for cracks and insect damage, and
useless for small bark fragments (AUC 0.32). The trained filter therefore records a per-class
policy (`use_filter`), and the vote decides the other classes.

**What review buys, end to end** (mean Dice over the 6 classes):

| | insect | rot | mean |
|---|---:|---:|---:|
| zero labour (pipeline defaults) | 0.282 | 0.699 | 0.709 |
| + Claude decisions from the 255-item test | 0.294 | 0.696 | 0.710 |
| perfect review of the rot + insect queue | 0.644 | 0.707 | **0.771** |
| perfect review of every component | 0.655 | 0.734 | 0.780 |

- **Where the gain is.** Nearly all of it is insect damage. A reviewer keeps the real
  tunnels only the student found, and deletes insect damage the models invent on logs that
  have none. Part of the insect jump is the scoring convention: a log with no insect damage
  scores NaN (not counted) once nothing is predicted there, instead of 0.
- **Focused queue.** Reviewing only rot and insect damage costs 361 items on the five
  annotated logs, against 1231 for every class, and keeps most of the gain.
- **What review cannot fix.** Defects no model proposed: 22 % of insect-damage volume, 12 %
  of rot, 8 % of cracks. Only a person looking for them (Slicer + nnInteractive) can add these.

**Agent accuracy** (`scripts/agent_review.py evaluate`, 255 balanced test items, Claude CLI
default model). When it commits (confidence ≥ 0.7), it agrees with the old annotation 84 %
of the time, against 81 % for the filter on the same items. It commits on about 43 % of items
and on only 14 % for rot. It is clearly better than the filter on insect damage (81 % vs 44 %
on the same items) and worse on cracks.

Its end-to-end effect is **not yet measured**: those 255 items were a random test sample,
not the review queue. The next step is
`wood-seg annotate gold-final --render-queue`, then an agent run on
`gold_benchmark/queue_tasks.json`, then `gold-final --agent ...`.

The 255-item test used up the rest of one Claude subscription's weekly limit. Budget agent
runs accordingly: try `--model sonnet`, or GLM for the first pass.

**Queue sizes on the unannotated logs.** 17–146 items per log, about 70 on average, so
roughly 2,000 items in total, or about 3 hours of human review at ~5 s each if no agent
helps. On logs with many candidate tunnels, insect damage reaches the 80-per-class cap.

## What is left for you (manual)

1. **Confirm the guideline.** Read `docs/ANNOTATION_GUIDELINE.md` (10 min). Fix the class
   wording against ČSN EN 1310 / 1311 and answer its three open questions. The agent reads
   this file, so corrections improve it.
2. **Check your Claude billing.** Make sure "extra usage" is off, so a run stops at the limit
   instead of billing you. The Claude CLI on this laptop uses whichever account Claude Code
   is logged into.
3. **Optional: second account.** Log the second subscription in once:
   `CLAUDE_CONFIG_DIR=~/.claude-second <path to claude> /login`.
4. **Optional: GLM key.** Put your Z.ai key in `~/.config/wood-seg/glm.env` (template under
   Agent review) to use GLM for the first pass.
5. **Run the agent rounds** after the weekly reset, in short sessions:
   `scripts/agent_round.sh` (or `BACKEND=glm scripts/agent_round.sh`, then
   `SECOND=claude scripts/agent_round.sh`). It stops cleanly at the limit; run it again later.
6. **Review in short sessions.** Pull the page with `scripts/annotation_sync.sh pull review`,
   open `data/annotation/review/index.html`, then **Export decisions** and push them with
   `scripts/annotation_sync.sh push-human <file>`. Then rebuild the labels with
   `ssh cluster ... sbatch scripts/submit_annotation_apply.sh`.
7. **Re-export DUB_32.** Its zip is truncated; copy it again from the source, then run
   pseudo-labelling and `wood-seg annotate case` for it.
8. **Optional: spot-check in Slicer** with nnInteractive (see above). A few logs is enough,
   ideally ones with insect damage, for the misses no model proposed.
9. **Optional: method text for the paper.** Use `final/provenance.json` and the numbers
   above. Describe the labels as model-generated, agent-reviewed and human-audited.
