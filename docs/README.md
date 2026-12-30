# docs/

What each document is for, and whether it still describes the current state. "Historical" means
it records a stage the project has moved past; it is kept because later documents refer to it.

## Start here

| document | for | status |
|---|---|---|
| [AGENT_NOTES.md](AGENT_NOTES.md) | environment, data layout, what each labelling step learned the hard way | current, read first |
| [TIMELINE.md](TIMELINE.md) | the project in dates (2026-07 to now) and a review of where it stands | current (2026-11-20) |
| [VERSIONS.md](VERSIONS.md) | label releases, gold versions, tags, models, benchmark; how to make a release (facts in `../configs/versions.json`) | current; regenerate its table with `wood-seg versions --markdown` |
| [CLUSTER.md](CLUSTER.md) | running on ClusterFIT (with the partition table in `../CLAUDE.md`) | current |
| [BENCHMARK_MODELS.md](BENCHMARK_MODELS.md) | which architectures to benchmark and why (2026-10-18) | current |
| [SUBMISSION.md](SUBMISSION.md) | what is left before dataset v1.0, the paper and the code are published (2026-12-12) | current |
| [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md) | the experiment plan from the literature survey, by expected value per GPU-hour | current plan, written for the 5-log dataset |

## The labelling pipeline (`wood-seg annotate`)

| document | for | status |
|---|---|---|
| [AGENTIC_ANNOTATION.md](AGENTIC_ANNOTATION.md) | the pipeline, its commands and review pages, step by step | current |
| [DEFECT_ANNOTATION_GUIDE.md](DEFECT_ANNOTATION_GUIDE.md) | improving crack, rot and knot labels (also the `improving-defect-annotations` skill) | current |
| [ANNOTATION_GUIDELINE.md](ANNOTATION_GUIDELINE.md) | class definitions for reviewers of candidate components | draft |
| [superpowers/specs/](superpowers/specs/), [superpowers/plans/](superpowers/plans/) | design and progress record of each step (scan ends, bark layer, cracks, knots, rot, final labels, reviews) | records, dated |

## Earlier stages

| document | for | status |
|---|---|---|
| [LABELLING.md](LABELLING.md) | predicting a log and correcting it by hand in 3D Slicer | historical: the 31 logs were labelled by the pipeline instead; still how to look at a case in Slicer |
| [SELF_TRAINING.md](SELF_TRAINING.md) | teacher/student self-training on pseudo-labels | historical (2026-09): written for "6 labelled, 34 unlabelled" logs; the student it describes is a voter of the pipeline |

## Thesis and paper

| path | what |
|---|---|
| [thesis/text.tex](thesis/text.tex) | the bachelor thesis (6 logs; nnU-Net cascade vs MedNeXt vs SwinUNETR) |
| [thesis/dataset_paper/](thesis/dataset_paper/) | the dataset paper (VýLeT 2026): 5 logs, the 9-configuration screen, six silent defects; `research_expansion.tex` is the survey behind `NEXT_EXPERIMENTS.md` |
| [thesis/research_proposal/](thesis/research_proposal/) | the research survey for the benchmark (losses, augmentation, unlabelled data, evaluation) |
| [paper/v1/](paper/v1/) | the paper on dataset v1.0 (31 logs, the labelling procedure, the audit, the benchmark); numbers generated from the scores by `../scripts/paper/` |
