# Round 5: systematic rules from the drawings of 12-14 Nov, and a faster review page

Agreed with the user on 2026-11-14. Input: 106 new pins on DmXb (release "2026-11-12": DUB_40 41, DUB_36 46,
DUB_39 18, DUB_4 1), raw dump `data/annotation/human_review2/raw_2026-11-14/pins`. The user's drawings are
approximate ("the accuracy is by hand and not perfect"): each rule is read from a pattern of drawings, checked on the
CT, and applied to whole logs; the pins still apply last as local fixes.

## Rules (all logs; gold too unless said)

1. **Closed air pockets in the wood are a defect** (DUB_40 #81: "inside the wood there should never be background").
   A Background component inside the log, closed by tissue in 3D, not touching the outside and not part of the gap
   under the bark layer, takes:
   - Rot when at least half of its shell is Rot;
   - Crack when it touches a Crack, or is long and thin in the cross-section (elongation >= 4, width <= 2 mm);
   - otherwise Insect.
   The gap between lifting bark and wood stays Background (user's choice, 2026-11-14), except short gallery-shaped
   pieces at the cambium (closed, <= 6 mm across in the cross-section, <= 30 mm along the log), which become Insect.
   This replaces "air with sound walls stays Background (the open question)" in the conventions.
2. **Cracks in rot are Rot** (DUB_36 #86, #91, #97, #98, #115). A 3D Crack component whose voxels lie mostly
   (>= 60 %) within 2 mm of Rot becomes Rot, except the part that runs on more than 5 mm into sound wood, which stays
   Crack.
3. **Knot specks along the bark are not knots** (DUB_40 #97, DUB_39 #27/#29). A Knot component that lies within
   4 mm of the bark layer's inner edge and is either smaller than 50 mm3 or does not reach deeper than 8 mm under the
   surface becomes Bark inside the layer and Healthy wood under it. Real stubs (reaching deeper, or the user's knot
   keeps) stay Knot.
4. **A drawn knot grows along the log** (DUB_36 #89: "fix in all other frames"). A Knot area (or a pin with "the same
   problem elsewhere in this log") seeds a 3D grow through bright tissue (within KNOT_TOL of the seed's grey) joined to
   it, within 15 mm of the seed's centre line in the cross-section, until the bright tissue ends; Wood and Bark there
   become Knot.

### Calibration (2026-11-14, `scripts/review2/round5_probe.py`, `round5_porosity.py`, `round5_knot_probe.py`)

Measured on the 2026-11-12 labels of DUB_36/39/40 under the 106 new drawings:

- Rule 1: closed Background pieces inside the log (shell < 20 % outside and < 20 % bark) are 43 cm3 on DUB_36 (692
  pieces), 15 cm3 on DUB_40 (808), 0.02 cm3 on DUB_39; none above 20 cm3 on these logs (WALLED_MAX_MM3 = 20,000 kept;
  DUB_4's 1,231 cm3 stays out). The gap under the bark is 49 / 41 cm3 (DUB_36 / DUB_40) and stays Background. As built,
  pockets are judged on the air left after the dim-tissue split (`voids` step 4), and a piece wider than 6 mm at about
  one depth under the surface is a gap, not a pocket.
- Rule 2: the drawn rot over crack on DUB_36 is two things. Small patches beside rot (#81: 76-86 % within 2 mm of
  rot) are covered by the rule. The large ones (#97 #98 #115 #116 #123) are crack networks of 100-280 cm3 in a
  decayed knot and pitted tissue with almost no Rot label near (3-10 % within 2 mm); no CT measure tried separates them
  from real cracks (porosity of the tissue around, crack share in 3 mm, darkness: DUB_36 rot drawings 0.13 / 0.67 /
  0.12 against the user's crack drawings on DUB_13 0.53 / 0.78 / 0.29). They stay with the user's areas (the pins).
  The rule is per voxel (a crack voxel within 2 mm of rot is Rot; a piece >= 60 % there is Rot up to 5 mm).
- Rule 3: the knot pieces under DUB_40 #97 are 0.2-20 mm3, 1-8 mm deep, 0.7-1.4 mm from the layer: specks, covered.
  Over a log, pieces within 4 mm of the layer that are < 50 mm3 or < 8 mm deep are 98-99 % of those pieces but only
  2.3-2.4 cm3 (of 22-583 cm3 of knot near the layer). DUB_39 #27/#29 lie on 1.7-4 cm3 knot pieces 1-16 mm deep that
  the rule does not reach (see the knot probe).
- Rule 4: the seed's grey is its 75th percentile (a drawn area is approximate, part of it wood).

Each rule gets a test on a synthetic volume, stats in `background.json` / `pins.json`, and is checked per log against
the new drawings (share of drawn points that hold, before and after) and against round 4's labels (cm3 per change).
Expected scale: rule 1 about 0-120 cm3 per log; rules 2-3 a few cm3 per log, more on DUB_36/39/40.

## Review page

- Hold Space: the 29 Oct labels replace the new ones while the key is down. V: labels on/off (was Space). B stays.
- Earlier pins are editable: class, comment, scope, parts (add on their own frame or plane, Ctrl+Z, delete). The
  user's own class wins over Claude's reading of a comment-only pin.
- A drawing on the plane along the log shows as its shape where it crosses the cross-section shown (a line across
  the plane's width, filled for areas), not only as a faint dot.
- A help strip under the plane: how to draw on it, how far a drawing reaches, the keys.

## Phase 2 (approved 2026-11-14, after the rules)

- **Where to look**: per log, the places where the two voters (Dataset002, Dataset011) disagree most, ranked by
  volume in 3D blobs, as a list on the page ("Look here" buttons that open the frame and the plane through the blob).
  The user draws where it matters instead of scanning 36 frames.
- **Learned appearance for knots and insect**: as `bark.refine.learn_presence` does for DUB_4's bark, a small
  per-log classifier on CT features trained on the user's drawn Knot/Insect/Wood voxels, used only where held-out
  drawings score >= 0.9, and only to add or remove candidates the rules already found (no new class from scratch).

## Order

Page first (so the user can draw while the rules run), then rules 1-4 with tests, one rebuild of 31 logs + gold on the
cluster (one job per node, see CLAUDE.md gotcha #3), checks, release `final_labels_2026-11-14`, page rebuilt and
republished to DmXb.
