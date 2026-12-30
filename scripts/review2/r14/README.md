# Round 14 (2026-12-23): the reviewers' open notes

The blind review of round 13 left notes on places where neither the label nor the model was right. `hand14.py` corrects them inside
small boxes; it needs no cluster (`crops -> edits` in 10 seconds).

1. Cut crops of the CT, the labels and the author's pins on the cluster (`ct lab org pins sp` in one npz a box).
2. `sections14.py` draws one place in nine sections with the author's pins. **Look at the pins first**: the box-shaped Knot of DUB_40 at
   z 1470-1488 looks wrong and is the author's own (45 pins), and DUB_12's lobes had an unused pin.
3. `python hand14.py CROPS OUT`, view, then merge, the round-12 flicker pass (always last), `faces13.py`, `add_edits13.py notes`.

What failed first: growing a crack from its label by contrast alone ran into the growth rings (383 cm3 on DUB_8 instead of 4). A crack is now
followed in a corridor given by hand, and only a dark line that runs along the corridor counts. A threshold loose enough for the filled
galleries of DUB_40 took the dark sapwood with it, so it is strict and limited to the box.

## The author's points

`pins_held.py` checks every point the author ever pinned or drew against two label sets. 2 % of the points that held in 2026-12-02 had been lost in rounds
12 and 13: mostly bark edges that moved a little over 2 mm, but also whole defects. Those rounds guarded the pins of a piece only in some steps. **Run it
in every new round, before the release**, and look at each place it lists. `undone.py` finds the lost defect pieces, `restore14.py` gives back those where the CT
agrees with the author.

Looked at and left as they are: the seam under the bark (DUB_16/21/24/28/34, a question of convention), the ball around one click on DUB_27 z 1326, radial
cracks drawn as Insect on one slice (DUB_17 z 992, DUB_22 z 1214) and Crack along the rest, crack texture on DUB_13 z 1406, the gallery of DUB_23 z 1385 clicked
as Crack, the core of DUB_36 (reworked with the author), DUB_4 #16 and #45, DUB_15 #5, DUB_18 #49, DUB_28 #16.

Not changed: the foreign body in the bark of DUB_40, the ragged bark of DUB_4, and the author's open questions in `../r13/README.md`.
