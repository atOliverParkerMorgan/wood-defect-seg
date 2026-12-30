# Round 15 (2026-12-24): the final review of all 31 logs

Input: the state of release 2026-12-23b. Every log was looked at as a sheet of sections and planes (`sheet15.py`) and as an
unrolled map of its bark (`barkmap15.py`), and three scans listed the places where a class changes along the log and the CT does
not (`audit15.py`, `scan15.py`, round 13's `faces13.py`). A place was changed only after it was seen in the CT, and never at a point of the author.

## Tools

| file | what it does |
|---|---|
| `audit15.py`, `sheet15.py` | numbers and one picture per log |
| `scan15.py` | `thin`: Crack or Rot of a few slices; `notch`: a class with a gap along the log; `goon`: a crack that goes on in the CT past its label |
| `barkmap15.py` | the bark unrolled (angle against z). **Look at it first**: a false patch, slit or step has straight edges here and takes a second to see |
| `place15.py` (cluster), `spot15.py` (laptop) | one place in sections and planes with the author's points, `EDIT=file.npz` adds "after" |
| `gal15.py` | galleries across the grain that were still Crack or Rot -> Insect |
| `slab15.py` | gaps in the bark, blocks of bark in the wood, loose bark that is Background for a few slices, crumbs of bark on bare wood |
| `fix15.py` | `gall` (gal15 limited to the logs with beetles), `mouth`, `air`, `dome` |
| `hand15.py` | single places: DUB_8, 13, 16, 21, 23, 30, 34 |
| `lost15.py`, `lost_places15.py`, `lost_sheet15.py` | **the author's points that release 2026-12-02 held and the present state does not**, as places and as sheets (CT, then, now) |
| `taper15.py` | the author's bark line back on the drawn slice, fading over 45 slices on both sides |
| `stripe15.py` | Bark with the grey of the bright stripe beneath it -> Wood (DUB_2, 29, 35, 39 only) |
| `arb15.py` | tried and dropped, see below |
| `t_slab15.py`, `t_taper15.py`, `t_stripe15.py`, `t_arb15.py` | synthetic logs with known answers |
| `gaps15.py`, `gapsheet15.py`, `fill15.py`, `fillsheet15.py`, `t_fill15.py` | short holes in the bark along the log and short blocks of bark in the wood: list, view, fix, random places before/after, test |
| `prep15.sh` | the hand edits of the last step on a finished state |
| `chain15.sh` | edits -> flicker -> flat faces, bark maps, author's points, difference to the state before |
| `add_edits15.py` | one entry a log in `configs/edits.json` |

## What was wrong

1. **Half of a gallery network was Crack.** Round 12's rule worked on connected pieces, so a gallery that touched a check stayed Crack.
   `gal15.py` measures the thickness along the log voxel by voxel, which cuts the network from the check. Only on the beetle logs
   (DUB_4, 14, 16, 17, 18, 22, 36, 40). On other logs the same rule catches single dark spots in knots, which are not galleries.
2. **Bark that stops and starts.** Slits of 2-10 slices in a sound layer (DUB_31, 34, 30, 36), boxes of Bark in clean wood behind the saw notches
   of DUB_21 and DUB_34, and on the bare faces of DUB_24, 28, 23, 30 and 16. Growth rings and rays run through these boxes to the surface.
3. **Crack mouths as stripes.** At the open end of a check the label switched between Crack and Background every few slices.
4. **Flat ends of large knots**, left by the interval between two drawings. They are now rounded, half inside and half outside, so the volume stays about the same.
5. **DUB_8, slices 695-722**: the scan jumps by 2-3 voxels, a knot ends in one slice. Ignore, like DUB_6, 9 and 10 before.

6. **Bark over the bright stripe.** On DUB_2, 29, 35 and 39 the release convention calls the bright layer under the bark Wood, but large parts of it were
   Bark, on bare faces too. The grey separates the two layers there (about -70 against -330 HU).
7. **Rounds 12-14 had overruled the author.** About 4,000 of the author's points that release 2026-12-02 held were lost. On most of these places the CT
   agrees with the author: the rounds had cut a flat end by taking real bark away (22 logs, mostly near the scan ends), or had laid
   bark on a bare dry face that the author had outlined as Wood on five slices (DUB_23 z 85-388), or had turned a beetle chamber with the larva in it into Rot (DUB_23 z 1440-1511).
   Round 14 had checked the points once and given back four places; the rest were passed over as small. `pins_held.py` printed the counts in every round. **Look at the lost places before each release, not only at the count.**

8. **Bark missing for up to 24 slices** between bark at the same place in the section (`fill15.py`). A bare spot would be air at that radius, not tissue, so the
   tissue is bark unless the CT says wood or a knot lies under it. 42 closed gaps, chosen at random by volume on fresh and dried logs, were viewed before and after: none
   was worse, one (DUB_24 z 626) can be argued both ways. Of 14 removed blocks one left a remainder (DUB_30, next). Tissue labelled Background between bark is
   closed too: the loose flakes of DUB_36 were missing at z 1348-1353, 1388-1395 and 1422-1435. DUB_30 z 1284-1407 had Bark on the bare wood face under the lifting bark (`hand15.py`, `face`).

Points that stay lost on purpose: the seam under the bark on DUB_21, 23, 24, 28 and 34 (convention, see the last section), the rot core of
DUB_36 (the author's later decision), long checks that touch a gallery (DUB_16, 17, 22), the loose outline on DUB_4 z 688, scribbles of Crack in sound bark on DUB_13 z 1406.

## What did not work

- `arb15.py` let the CT decide between the labels of 2026-12-02 and the present ones everywhere. It passed its synthetic test and failed on the real logs: bare
  wood has a dark dried rim that looks like bark (DUB_24, 28, 15). Away from the author's points the present labels were nearly always the better ones.
- `stripe15.py` on other logs: on the dried ones it eats porous bark, which is as dark as the dry sapwood (DUB_16 z 999); on the fresh ones it took stones and mud
  for wood, and with those masked it still cut into the inner bark (DUB_6 z 572, DUB_10 z 514, DUB_26 z 1168). It stays on the four stripe logs.
- The gap rule first filled the space between two false blocks on bare wood. A piece now has to look like the bark beside it (`like_bark`), measured 2 voxels away from air.

- The gap rule without the `OWN` limit rewrote 46 cm3 on DUB_10: the inner edge of the bark moves in and out along the log, and that is not an error.
- Air by a threshold of -600 fails on the dried logs, where the sapwood itself is below it (DUB_4: 746 cm3). There it is -850.
- Letting `gal15` take Rot turned branches of DUB_36's decayed core into Insect. Rot is taken only on DUB_14, 17, 18 and 22.

## Left for the author

- DUB_13, angle 85-130 degrees: the bright inner layer is Bark at z 62-180, where it has lifted off, and Wood after that, like on the rest of the log.
- DUB_28 (261,176, z 1187-1250) and DUB_24 (230,90, z 230-500): the dark heart of a big dead limb with its own rings. On DUB_28 the stub is Knot, on
  DUB_24 it is Wood. One rule for both would be better.
- DUB_2 z 1370-1392: the author's points put Bark on the bright stripe that is Wood elsewhere on this log. The points were kept.
- DUB_13 (53,311, z 1511-1533): the author's Knot sits in what looks like bark.
- DUB_40 z 1470-1488 and DUB_28 (265,95, z 1188-1205): box-shaped knots drawn by the author.
- The class of the seam under the bark on DUB_21, 23, 24, 28 and 34: the author's points say Insect, the release convention says Crack (DUB_21) or Background.
