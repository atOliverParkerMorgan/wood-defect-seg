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
down in `configs/sawmill_grade.yaml` and can be changed.

## Order

1. The review kit (`scripts/review_kit`, docs/REVIEW_KIT.md): a render service on the cluster, so every claim here is
   checked on real crops in seconds.
2. Knot table v2 from the spot check (kinds `edge`, `trace` + `shoot`, `steep` flag, lobes for merged instances).
3. Inner bark: survey of all 52 cases, then the layer; knot pieces lying on it become `edge`.
4. Pith tube, anatomy layer.
5. The log report and its page.
6. Item 8 (sound vs dead knots) on the knot table v2.
