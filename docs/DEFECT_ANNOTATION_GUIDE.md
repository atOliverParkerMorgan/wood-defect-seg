# Improving the crack, rot and knot annotations: a guide for agents

This is for a Claude session whose task is better Crack (5), Rot (3) or Knot (2) labels on the
31 unannotated logs, and on the 21 annotated parts where that is needed. It collects what earlier
sessions learned, mostly on bark and insect damage, and says what carries over and what does not.

Read `AGENT_NOTES.md` first (environment, data, how the user works). This guide does not
repeat it.

## 1. Where things stand (2026-10-11)

**Pipeline.** `wood-seg annotate` covers the case folders, consensus, components, filter, review
queue and `apply`. It is described in `AGENTIC_ANNOTATION.md`.

**Label ids:**

| id | class |
|---:|---|
| 0 | background |
| 1 | healthy wood |
| 2 | knot |
| 3 | rot |
| 4 | bark |
| 5 | crack |
| 6 | insect |
| 7 | ignore (partial scan ends) |

**How `final/<log>.nii.gz` is built, in this order** (`cli._apply_case`, merged 2026-10-13; a test pins the order):
1. Component decisions are merged and applied: human > agent (confidence ≥ 0.7) > default.
2. Rot levels (step 1b, `rot/`): the chosen outline level per rot object, from the stage-2 voters (Q3: air
   enclosed in rot is rot). Human component decisions and insect damage are never changed.
3. The crack redraw (`crack/codes.nii.gz`, once `crack-apply` marked the log applied). Crack never overwrites
   Rot, Insect or label 7; transverse networks become Insect (the user's crack Q4).
4. The knot step for logs whose knot review says "apply" (`annotation/knot.py`): thin knot bands under the bark
   become Healthy wood, and real stubs keep Knot inside the bark layer.
5. The bark layer (`bark/layer.nii.gz`). Inside the layer, insect damage, cracks and rot keep their labels (the
   user's priority, 2026-10-11: insect > crack > rot > bark > knot > background > healthy wood). Knots and healthy
   wood become Bark. Outside the layer, old Bark becomes wood or background.
6. Background and healthy wood from the CT's log geometry (`annotation/background.py`, 2026-10-13): off the log
   Healthy wood and Knot become Background; log material is never Background; air enclosed in rot is Rot; closed
   air pockets thicker than 6 mm are Background; specks under 1 mm³ in wood are wood; a crack-split piece the bark
   layer took as a loose bark fragment gets its labels back. It changes only Background, Healthy wood and Knot
   (and Bark on such pieces). The log's healthy-wood grey in `meta.json` is recomputed from the result.
   Since 2026-11-12 the open mouth of a crack at the surface is Crack, up to the line between its lips
   (`background.crack_mouths`), and on logs with the
   bark ruling `learn` (DUB_4) where the bark is comes from the user's drawings (`bark.refine.learn_presence`).
   Since 2026-11-14 (round 5) a closed air pocket in the wood (sound walls, up to 20 cm³, not open to a scan end) is
   Rot in rot, Crack when it touches a crack or is long and thin, else Insect (`voids` step 4); the gap under
   lifting bark stays Background, except short galleries at the cambium (Insect); so do larger air, a gap at about one
   depth along the surface, and the air inside the user's Healthy wood areas.
7. Label 7 is written outside the valid slice range.

Steps 1–3 are `cli._decided` (also what `annotate knot` reads), 4–7 `cli._apply_case`.

Anything you produce has to fit into this order, or change it on purpose.

**Human decisions that must survive.** `data/annotation/human/human_decisions_insect1.json`
(exported 2026-10-07) holds 1,004 decisions on all 31 logs:
- 880 on insect damage: 830 keep, 37 relabelled to crack, 8 to rot, 5 delete;
- about 30 random audit items per class for knot, rot, bark and crack.

The file lives only on the cluster. `scripts/annotation_sync.sh pull <log>` fetches just a log's
`tasks.json` and crops, not `final/` and not `data/annotation/human/`. Read those on the cluster,
or `scp` them explicitly. Item keys are `<log>|<class>|<component id>`. If you change consensus or components, those ids
stop matching, and the user's work is silently lost. Any redesign must carry these decisions over,
for example by voxel overlap. Do not drop them.

**How good the classes are on the 5 annotated logs** (held-out folds, Dice against the old CVAT
annotation, 2-model vote):

| class | Dice |
|---|---:|
| knot | 0.801 |
| rot | 0.700 |
| crack | 0.688 |
| insect | 0.282 |

- Adding 10 more model configurations did not help: they are near-copies of the teacher.
- The real-vs-spurious filter beats the vote only on knots and rot. It is worse on cracks.
- Perfect keep/delete review of every component lifts the mean only from 0.771 to 0.780. No
  model proposed 12 % of rot volume and 8 % of crack volume.
- So **the remaining crack, rot and knot error is mostly in boundaries, extent and misses, not in
  wrong components.** Component triage, by agent or human, is the wrong main lever for these
  classes. It worked for insect damage because insect errors are whole wrong or missed tunnels.

**Precision on the unannotated logs**, from the user's random audit (keep / delete / relabel):

| class | keep | delete | relabel | kept |
|---|---:|---:|---:|---:|
| knot | 24 | 6 | 1 | 77 % |
| rot | 26 | 4 | 1 | 84 % |
| crack | 21 | 7 | 3 | 68 % |
| bark | 17 | 11 | 3 | 55 % (the reason bark was redone) |

The samples are small (about 30 each), but they are the only human-checked numbers on these logs.

**Agents:**
- The Claude CLI on 255 gold items agreed with CVAT 84 % of the time when it committed, but
  committed on only 43 % of items, 14 % for rot, and was worse than the filter on cracks.
- Cloud agents were rarely confident on bark sectors.
- The 255-item test used up a week of one subscription.
- Do not plan on agents deciding rot, crack or knot boundaries. Measure on a calibration shard
  first, and give the user the item count and cost before any run.

## 2. What each defect is, physically, and how it looks at this resolution

Voxels are about 0.8 mm in-plane and 0.4 mm along the log. Brighter means denser. Oak is
ring-porous with broad rays, which show as bright radial lines.

**Cracks** are air.
- *Radial checks and heart shakes* start at the pith and often follow the rays, which are planes
  of weakness.
- *Ring shakes* follow a growth ring and are common in oak.
- *Surface drying checks* are wedge-shaped, open at the surface, and taper inward.
- They are continuous along the log, so in a longitudinal view they are long lines.
- A crack narrower than a voxel is not black but only partly darkened (partial volume). A plain
  air threshold misses thin cracks and makes wide ones too wide. Decided 2026-10-11: the gap plus
  a one-voxel margin, computed from the CT (`annotation/crack/`, spec
  `docs/superpowers/specs/2026-10-11-crack-labels-design.md`).
- **Oak's earlywood rings are as dark as a thin crack** (darkness ≈ 0.25). A thin-line detector
  that is free to roam adds a ladder of ring pieces along every crack. The redraw keeps a thin
  crack's centre line inside the seed band (the models' or CVAT's label) and takes the darkest
  voxel along the band's normal; finding unlabelled cracks uses the tangential direction (a radial
  crack is a darkness maximum along the tangent, a ring never is).
- *Polar frame* (from the bark work, `bark/polar.py`): radial cracks become vertical lines and
  ring shakes horizontal ones. That makes orientation an easy feature and a good diagnostic view.
- Things that look like cracks:
  - reconstruction streaks;
  - the gap between lifting bark and wood, which is background by convention;
  - furrows in bark, which are air inside the bark layer and are notches, not cracks;
  - insect galleries: 33 of the 37 the user relabelled to crack are thin branched networks in one
    cross-section (1–3 mm along the log), the same shape as 362 kept as insect; decided: insect
    (ambrosia-beetle galleries), except pieces of longitudinal cracks;
  - oak's dark earlywood vessel bands, which mimic ring shakes.

  Bright rays crossing a radial crack can break it into pieces.
- Conventions in `postprocessing/rules.py`:
  - a gap hugging the bark is background;
  - rot touching a crack becomes crack (not used for the labels since 2026-10-11).

  The crack redraw sends the air sheet under lifting bark to Background by its orientation near
  the bark layer. The "8 % of crack volume no model proposed" above is mostly that gap, which CVAT
  labelled Crack on dub_5 (and Bark on dub_11 and dub_37).

**Knots** are embedded branch bases.
- They are cones from the pith outward, the axis roughly across the stem and tilted upward,
  widening outward.
- *Sound (intergrown) knots* are continuous with the rings. *Dead (encased) knots* have a thin bark
  rim or a gap around them.
- They are usually denser than the wood, so brighter. In wet sapwood the contrast can be small.
- Near the surface, an overgrown branch stub shows as a bulge in the outline. It can also break
  up the bark layer.
- Rot often enters through dead branch stubs, so knot and rot touch.
- **False knots along the bark (measured 2026-10-11).** On the bright-bark logs the models label
  the bright bark as Knot: 43 % of DUB_22's knot voxels, 36 % of DUB_40's and 26 % of DUB_18's lie
  inside the bark layer. On DUB_2/35/39 knot bands 0–3 mm under the bark hold 13–21 % of the final
  knot (gold: 6 %); on DUB_2 they chain dozens of knots into one 878 cm³ component. The knot step
  (`annotation/knot.py`, spec `docs/superpowers/specs/2026-10-11-knot-near-bark-design.md`) removes
  them: a knot voxel near the bark is real when a 3-D path through knot leads from it 10 mm deep with
  at most 6 mm of sideways travel, and a removed band takes the ring rim below it down to 8 mm. A ray
  in one slice fails (knots near the surface run tilted along the log); a path without the sideways
  limit keeps the bands (they touch the knots); an 8 mm zone removes real shallow knots (dub_37). Stubs
  through the bark keep Knot only straight out over their knot. Knot Dice on the parts: 0.7605 →
  0.7598; on the 31 logs 1,390 cm³ of band go (5.1 % of all knot, nearly all on DUB_2/29/35/39). On DUB_2/29/35/39 the band is a bright stripe 3–4 mm thick right under the bark layer; the
  user calls it wood (a growth ring, 2026-10-13).
- **Knot outlines are not the lever (measured 2026-10-11).** On the 21 parts, knot Dice is 0.786 and
  about 96 % of the error is outline, but the models' volume is 0.99× CVAT's and CVAT's outlines carry
  drawing artifacts (boxes, 1-voxel stripes, bridges, one hollow knot). In the knot's own axis frame,
  on 109 real knots, a CT-edge outline and smoothed model outlines both lost to the plain model
  outline (median polar Dice 0.63 / 0.72 vs 0.74). Where the two disagree, 64–70 % of the model-only
  voxels look like knot in the CT, against 35–44 % of the CVAT-only ones. The knot-axis solver idea
  was tested and dropped. The frame is still a good view for looking at knots.
- **User's conventions (2026-10-11):** one Knot class; a dead knot's bark rim is Knot; a knot ends
  at its bright core (CVAT's narrow trace to the surface is not followed); a stub through the bark is
  Knot inside the layer when it continues below the bark/wood boundary. No knot with a resolvable
  bark rim was found in about 130 inspected; dark rims were cracks beside knots, air or cavities.

**Rot** is fungal decay.
- *Heart rot* runs as columns along the log in the central heartwood. Other rot spreads from
  knots and wounds.
- *Incipient decay* barely changes density, so CT shows little.
- *Advanced decay* is darker, mottled, breaks the ring pattern, has diffuse edges, and may hold
  cavities. Small holes inside a defect belong to it by convention.
- Wet decay can be brighter.
- The diffuse edge means annotators disagree most on rot. Its Dice ceiling is lower, and it is
  the class where a choice of outline levels (presented to the user) makes most sense.
- **Things that look like rot:**
  - the dark, dried sapwood band on stored logs (DUB_14/16/17/18/22/23/36/40, about 12 mm thick
    under the bark, CT about −450 against wood at about −220). It keeps its rings, so it is wood.
    A "darker than wood" rule will fire on it;
  - discoloured but sound heartwood. Whether that counts as rot is an open question for the user.

**Rot: decided 2026-10-11** (the rot session; report https://claude.ai/artifact/SPRaDaEBemSukgPuAogwWR,
design `docs/superpowers/specs/2026-10-11-rot-levels-design.md`):
- Rot is knot rot here: dark mottled cores of dead knots, dark seams along a knot's flank, grey halos.
  No heart-rot columns were seen. Rot is the decayed tissue only (Q1, Q6); stained wood with intact
  rings and the dried sapwood band are wood. A dark knot centre thinner than 3 mm is knot (Q4).
- Seams are rot where they are tissue; open air in them is crack (Q2). Air enclosed in rot is rot; only
  a crack that continues into sound wood is crack (Q3). The old rule that turned a whole rot object
  touching a crack into crack cost 0.126 Dice on dub_11.
- dub_37's CVAT rot on surface branch stubs and on the band under the bark is not rot (Q5);
  `annotate rot-gold-fix` removes it from gold v2.
- Measured on held-out folds: rot error is 68 % outline, 30 % missed, 2 % false. On clear cores the
  models match CVAT within a voxel; dilating, eroding, CT thresholds and growing into the knot all lose.
- Done 2026-10-13: the user reviewed rot as levels per log with per-object exceptions (`annotate rot`,
  `rot-report`). Their choices score 0.761 against gold v2 on the annotated logs (proposal 0.763, Core
  0.756, Wide 0.760). They prefer Core, tighter than CVAT's style. The 31 logs' final labels were rebuilt
  from branch `rot-levels`; rebuild final labels only from a branch that contains it.

**Open questions only the user can answer.** Ask them early and in one message:
- Does discoloration without decay count as rot?
- Should types of crack be told apart (ČSN EN 1310/1311)? (Sound and dead knots: no, one class;
  bark around a dead knot: Knot. Answered 2026-10-11.)
- How wide should a crack label be? (Decided 2026-10-11: gap plus one voxel.)
- Are bark-zone insect galleries and surface checks labelled right? They keep their label over
  Bark since 2026-10-11.

## 3. What carries over from the bark work, and what does not

**Carries over:**
- **Look at real crops before designing anything.** Every useful bark fix came from looking at
  real slices. The synthetic phantoms passed while real data failed. Dump slices on the cluster
  (CT, the voters, CVAT) to `.npz`, `scp` them, and analyse locally. A slice is about 1 MB.
- **Use the right view.** For bark, the polar strips and local-contrast views (subtract a
  4 mm × 6° running mean, divide by the local standard deviation) showed the answer at once. For
  cracks and knots, also look along the log (longitudinal planes) and at oblique planes along a
  knot's axis.
- **Physics before features.** For bark, the boundary is the cambium: smooth, parallel to the
  rings, under the furrows. The method that worked used that structure. A per-pixel classifier
  trained on the models' own labels only learned the models' habits.
- **Logs come in families.** The bark work found bright-bark logs, where the models failed, and
  dark-bark logs, where the models were fine. Expect the same for other classes, for example dried
  sapwood that fakes rot. Measure per log, not just the mean.
- **CVAT is a style, not the truth.** The models learned it. "Dice against CVAT" rewards the
  models' habits. A method that is right where CVAT is wrong will score lower, as D did on dub_11.
  Use real crops and the user's judgment, for example a blind A/B on outlines.
- **Make the user choose, not paint.**
  - Offer candidates (outline levels, model vs refined) and propose a default per log or per
    object.
  - Let the user confirm it on one page with images that make the difference obvious.
  - Show a spread sample of spot checks, not every disagreement.

  The bark page went from about 1,200 disputed sectors to 52 choices plus 229 spot checks.
- **Bind decisions to a revision.** If you regenerate candidates, earlier choices refer to
  different lines or outlines. Key decisions to a hash of the candidate file, as `rev_of` does for
  bark. Carry over only decisions that stay true, like "no bark".
- **Solvers.** Dynamic programming in a frame where the target is smooth worked well and fast:
  0.04 s per slice. `solve.solve_closed` supports batches, per-row jump costs and a "no object"
  state.

**Does not carry over:**
- Bark is one closed layer per slice: a 1-D boundary per slice, solvable by dynamic programming.
  Cracks are thin sheets, knots are cones and rot is a diffuse 3-D region. They are many objects of
  varying number, so the layer formulation and its review unit (45° × 100 mm sectors) do not fit
  them.
- Bark's presence could be read from the surface (roughness). Internal defects have no such cue.
  Their misses (8–12 % of volume) need detection, such as a classical crack detector or
  low-probability model blobs, and then a review queue.
- Thin cracks make Dice unstable: a 1-voxel shift changes it a lot. Report surface Dice or a
  centreline measure alongside Dice.

## 4. Measuring progress

- Use held-out predictions only (`cli._held_out_prediction`). Compare against the same parts per
  class: Dataset011 folds 31–35 vs Dataset002 folds 0–4. Never report Dataset011 fold 0: it holds
  out a pseudo-labelled log, so its score is circular.
- There are n = 5 logs and a large spread between folds, so report per log and per class, not
  only the mean.
- A log annotated without a class scores NaN for that class once nothing is predicted there,
  instead of 0. Check the convention before comparing numbers.
- Exclude label 7 from scoring. The trainer cannot handle an ignore label, so `wood-seg prepare`
  crops it off.
- The root-level `summary.json` (untracked) scores every class 0. It came from an evaluation of
  empty predictions. Do not use it.

## 5. Process and etiquette

- The user approves each stage: design, then spec, then plan. Earlier sub-projects used the
  superpowers brainstorming, writing-plans and executing-plans skills, with specs in
  `docs/superpowers/specs/`.
- Show the user crops and numbers, and push back with evidence. They respond well to a clear
  recommendation.
- Ask before:
  - spending subscription quota or cloud credits on agents;
  - any GPU retraining round (a full LOLO campaign is days of GPU time);
  - merging into master.
- Do heavy work as CPU arrays on the `cpu` partition (63 GB RAM), never on the login node. Bark
  runs took about 25 min per log, six at a time.
- Order of operations: bark is finished first, and every other class is applied before it. If you
  change components, rerun `apply`, which re-applies the bark layer and label 7 automatically.
  Then check that the insect decisions still apply.
