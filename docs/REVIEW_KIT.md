# Review kit: looking at real crops in seconds

For checking any claim about the labels on the CT itself, without waiting for a batch job each time. Built 2026-11-29
on branch `sawmill-layers`.

## The render service

One small job (`scripts/review_kit/serve.sbatch`: 4 CPUs, 40 GB, 2 days) runs `serve.py` on a node. It polls
`~/val/rq/in/` for request files, keeps the last three logs in memory, and writes one PNG per item to
`~/val/rq/out/<id>/` with a `done.json`. `~/val/rq/alive` holds a heartbeat and the node's name.

```bash
scripts/saw/ship.sh                                   # code of this worktree -> ~/val/code_saw
ssh cluster 'sbatch ~/val/code_saw/scripts/review_kit/serve.sbatch'
scripts/review_kit/rq.sh ~/wood-review/req/phloem1.json   # submit, wait, fetch to ~/wood-review/rq/phloem1/
python scripts/review_kit/sheet.py out.png 1000 1 a.png b.png ...   # contact sheet
```

A request is `{"id": "...", "items": [...]}`; each item names a `case` and a `view` (section, radial, long, polar,
knot) with its parameters (see the docstring of `serve.py`). Each image shows the CT with label outlines above (or
beside) the same CT without them, at about 4 px/mm, with a 10 mm bar. Outline colours: knot orange, rot magenta,
bark cyan, crack red, insect green; instances red (the highlighted one) and yellow; layers in their own colours.

Seven logs, 28 polar strips: 38 s on the first request (loading included).

## Batch jobs beside it

`scripts/saw/submit.sh SCRIPT OUT "CASES" [P] [sbatch args]` runs any `scripts/saw` or `scripts/value` script over
cases with `run.sbatch`. It always excludes the service's node: when one of the user's jobs ends on a node, the
user's other processes there are killed (CLAUDE.md, gotcha #3). Pass more nodes to avoid with `EXCLUDE=a,b`, never a
second `--exclude` (sbatch keeps only the last one, which once put a job on cf-prod-node-038).

## Local

The local disk is nearly full and has 15 GB of RAM, so volumes stay on the cluster; only images come back
(`~/wood-review/`). The test venv is `~/.cache/wood-seg-venv` (survives the scratchpad being cleared).
