# Sawmill layers and the log report (branch `sawmill-layers`)

The user's question (2026-11-29): the living phloem is labelled healthy wood though it is easy to see; is it, with
sapwood, pith and heartwood, a useful category for sawmills, and what does the saw industry need?

## What a sawmill wants from a CT scan of an oak log

A sawmill decides per log how to saw it: which way to turn it, where to put the first cut, which boards go to which
grade. For oak, the value lies in clear (knot-free, sound) wood. Industrial log CT scanners sell exactly these
outputs: knots in 3D with their sound/dead border, the pith, the heartwood, rot, cracks, foreign bodies and the log's
outline. The European grading standard for oak logs (EN 1316-1) grades by the same things: knots (sound or unsound,
how big, how many), epicormic shoots and pin knots, shakes (heart, star, ring and frost cracks), rot, insect holes,
sweep and an eccentric pith.

| Feature | Why a sawmill cares | In this CT? | Here |
|---|---|---|---|
| Outer bark | Removed by debarking; volume over vs under bark | yes, labelled (Bark) | released layer |
| **Inner bark (phloem)** | Also bark: the under-bark diameter, which log volume and price are measured by, ends at the cambium, under the phloem. Labelled wood now, so under-bark diameters run a few mm too big, and its bright band is sometimes called knot | visible where the bark is still wet (DUB_2: a 3-4 mm bright band); dried and gone on stored logs | **new: detected per angle** |
| Sapwood / heartwood | Oak sapwood is not durable and is cut off or downgraded; its width sets the yield of durable heartwood boards | the true boundary does **not** show in this CT (9b, 2026-11-27); only a dry outer band of 3-7 rings on 8 logs | reported as not visible; dry band kept |
| **Pith** | Sets the sawing pattern (boxed heart, free-of-heart boards), heart checks start there; an eccentric pith means reaction wood and tension | yes: the pith line on the ring centres (7.1), checked on all logs | **new: a pith tube in the layer, eccentricity in the report** |
| Knots | The main grading feature: position along and around the log, diameter, sound or dead, reaching the surface or not | yes (Knot label), now as instances | knot table v2 (kinds from the spot check) |
| Bud traces, epicormic shoots, pin knots | Oak grading treats them apart from knots; character-oak grades allow pin knots | yes: thin strands from the pith | kind `trace`, flag `shoot` |
| Cracks | Heart checks and star shakes ruin the heart boards; ring shakes split boards | yes (Crack label) | report: crack type by geometry |
| Rot | Unsound wood | yes (Rot label) | report: share of the cross-section, where |
| Insect galleries | Holes downgrade boards | yes (Insect label) | report: count and depth under the bark |
| Log shape | Sweep, taper and ovality decide the sawing pattern and the yield | yes (outline) | report |

## Layers (next to the 8-class labels, never in them)

`data/derived/anatomy/<release>/<log>.nii.gz`, uint8: 0 outside, 1 wood, 2 dry outer band (where 9b found it),
3 inner bark (where visible), 4 outer bark, 5 pith tube. Defects stay in the 8-class map; the layer says which tissue
lies under them. A JSON per log gives the inner bark's visibility and thickness per sector.

## The log report

Per log, a JSON and a page row: diameters over and under bark (each end, middle), taper, ovality, sweep (of the pith
line and of the outline), pith eccentricity, bark thickness (outer, inner), knots per metre and the largest knot
(sound/dead once item 8 is done), traces and shoots, cracks by type, rot share and position, insect galleries, the dry
band. An indicative grade follows the structure of EN 1316-1. It is not the standard's grade: the limits are written
down in `configs/sawmill_grade.yaml` and can be changed. Built 2026-11-30 (`src/wood_seg/analysis/log_grade.py`,
`scripts/saw/log_grade.py`): every log is graded twice, `visible` (the two end faces from the report's `ends`, the
mantle: knots reaching the surface, pinholes, sweep) and `ct` (all of it), with and without the diameter limit. The
standard's tables are not public and the Czech rules for oak were not found online, so the limits are placeholders;
covered knots (bark bumps a grader counts) are not in the visible view, which errs lenient.

## Order

1. The review kit (`scripts/review_kit`, docs/REVIEW_KIT.md): a render service on the cluster, so every claim here is
   checked on real crops in seconds.
2. Knot table v2 from the spot check (kinds `edge`, `trace` + `shoot`, `steep` flag, lobes for merged instances).
3. Inner bark: survey of all 52 cases, then the layer; knot pieces lying on it become `edge`.
4. Pith tube, anatomy layer.
5. The log report and its page.
6. Item 8 (sound vs dead knots) on the knot table v2.

## Findings (2026-11-29)

- **Spot check (40 answers):** "several knots merged" meant two errors: real merges (K05, K29, K31, K35: branches at
  different heights joined by the labels) and fragments of a neighbouring knot (K11, K21, K26, K27). Traces are
  strands long for their width (labels draw a 2-5 mm strand 8-12 mm wide); the user was right on K08. Kept as knots
  against the user's "trace": K25, K36 (25-40 mm branch knots). Knot labels on the inner bark of DUB_2: kind `edge`.
- **Inner bark:** a 5-6 mm band ~170 HU denser than the wood, without vessel rings (14 px/mm), visible on DUB_2/29/35/39
  (37-54 % of the circumference; the rest filled in as inferred); absent on the 8 dark-band logs and the other 19. Knot
  labels inside it: 1.6 % of the band on DUB_2 and DUB_39 (72 cm3 each), part of them real knots crossing it.
- **Fresh or stored:** inner bark and the dry band never occur on one log: a condition per log in the report.
- **Insect galleries:** 80-125 cm3 on each stored log, 0.5-20 cm3 elsewhere (bark beetles at the cambium). On the
  stored logs, round holes in the dry band and branched tunnels 30-60 mm deep, 88 % of them at most 10 mm along the log:
  pinhole galleries (ambrosia beetles), insect by the convention of 2026-10-25. A first reading as drying cracks, and a
  relabel the user approved on it, were withdrawn before anything changed; the galleries say nothing about the sapwood.
- **Bark along a split (DUB_18):** near slice 1349 the bark layer follows the face of a split running from the surface
  through the pith; 19 cm3 deeper than 20 mm. Against the conventions; a relabel is the user's call. Other logs < 0.5 cm3.
- **7.5:** b01 on the 21 held-out gold parts: 93 % of the knots >= 10 mm found, diameter MAE 1.6 mm; inclination
  unreliable on 0.12 m parts. The same on the 31 logs from Phase 1's 5-fold CV (b05).
- **10a:** at 1 x 1 x 10 mm the labels keep knots (96 % of volume; knots >= 10 mm all), rot, bark and the long cracks;
  insect galleries lose about half their volume.
- **Sound / dead knots:** air voids inside the knot are the dead-knot sign at 0.8 mm; the proposal agrees with
  Claude's reading on 18 of 20 knots (2 unsure).
- **Splitting merged knots:** 4/4 real merges split; of 13 flagged single knots, 1 still split (K20, a void).

## Findings (2026-11-30)

- **Sections share stems (`configs/stems.json`):** two sections sawn apart carry the two sides of one cut. End faces
  matched by outline over all turns and both mirrors, then pith, knots and cracks at that alignment, and every link
  checked by eye on the aligned CT (`scripts/saw/stem_sheet.py`). 7 stems hold 18 of the 31 logs: S1 DUB_18-22-40-36,
  S2 14-17, S3 35-2-39, S4 24-30, S5 6-26, S6 10-19 with gold dub_1, S7 21-27-34. Independent checks: all 11 links
  between logs pass the scan-direction parity (chance 1/2 each), and every stem is all stored, all fresh or all neither.
  16 of 31 logs in Dataset015's 5-fold CV had a stem-mate in training; fold 5's test log dub_1 shares S6 with training
  logs. Splits should hold out stems (NEXT_PHASE decision 8).
- **Log grade:** with the placeholder limits every log is D both from outside and with the scan (heart checks, drying
  checks and pinholes on the stored logs, dead knots at the surface on the fresh ones). Per defect group the scan
  lowers knots on 10 logs (dead knots that do not reach the surface), rot on 13 (rot that misses the end faces), shape
  on 4 (the pith wanders between the ends), insects on 2, cracks on 1 (cracks show on the end faces).
