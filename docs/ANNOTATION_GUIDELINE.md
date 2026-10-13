# Annotation guideline (DRAFT — confirm against ČSN EN 1310 / 1311)

Used by reviewers, human or agent, of candidate components in X-ray CT of oak logs. The
agent reviewer receives this file verbatim, so keep it short and concrete.

## What is labelled

| id | class | what it is |
|---:|---|---|
| 0 | Background | Air around the log, the scanner bed and anything that is not the log. |
| 1 | Healthy wood | Sound wood tissue. Whatever is inside the log and not one of the defects below. |
| 2 | Knot | The part of a branch embedded in the stem, live or dead. |
| 3 | Rot | Wood degraded by fungal decay. |
| 4 | Bark | The layer between the log's outer surface and the bark/wood boundary (see below). Ingrown bark is not labelled. |
| 5 | Crack | A separation of the wood fibres along the grain: radial checks and shakes from the pith, ring shakes along a growth ring, drying checks from the surface. Labelled as the air gap plus a one-voxel margin. |
| 6 | Insect damage | Galleries and holes bored by insects. |

## How each class looks in CT (brighter = denser)

- **Healthy wood**: even mid grey with fine concentric growth rings. Oak's earlywood vessel
  bands show as thin darker rings. Heartwood and sapwood may differ slightly in grey level.
  Neither difference is a defect.
- **Knot**: denser, so brighter, than the wood around it. It runs outward from near the pith
  towards the surface and widens as it goes. In the cross-section it is a compact bright blob
  or wedge; along the log it is a bright streak at an angle. A dead knot can have a thin dark
  rim of bark or a gap around it. Decided 2026-10-11:
  - one class, sound and dead knots alike (no bark rim is resolvable at 0.6–0.8 mm);
  - a dead knot's bark rim, where visible, is Knot;
  - a knot ends where its bright core ends; a narrow trace of bent rings beyond it is wood;
  - a branch stub that crosses the bark is Knot inside the bark layer too, when the knot continues
    below the bark/wood boundary;
  - a thin bright band parallel to the bark, directly under it, is wood, not knot. Small compact
    knots there (oak's epicormic knots, a few mm across) are knots.
- **Rot**: an irregular region whose texture breaks the ring pattern. It is usually darker
  (lower density) and mottled, and its edge is diffuse rather than a clean line. It often sits
  in the central heartwood or spreads from a knot or wound. Wet decay can look brighter; the
  cue is the destroyed ring structure, not the grey level alone.
- **Bark**: the layer between the log's outer surface (air to material) and the bark/wood
  boundary, where rough, ringless rind meets wood with growth rings. A sapwood band under the bark
  has rings: it is wood. The boundary is the cambium: smooth, parallel to the growth rings, and
  under the bottoms of the bark's furrows (a bumpy, notched surface means bark is there; the
  boundary does not follow the bumps). Bark may be brighter than the wood under it (bright bark
  over a dark, dried sapwood band, e.g. DUB_14) or darker. Under an air gap between lifting bark and
  wood, the wood starts below the gap. Where the bark has fallen off, the layer has zero thickness: no bark.
  A loose bark fragment within 10 mm of the log is bark. Air in rind fissures is background.
  Ingrown bark (inside the wood) is not labelled; this dataset's annotation never had it.
- **Crack**: very dark (air), thin and sheet-like: sharp, one to a few voxels wide, and
  continuing over many slices along the log. Radial cracks point at the pith. Ring shakes follow
  a growth ring. Drying checks start at the surface. The label is the gap (voxels at least half
  air-dark against the wood around them) plus one voxel on each side; a crack thinner than a
  voxel is its darkest line plus one voxel on each side, three voxels wide. A crack runs at least
  10 mm along the log. A check open at the surface is Crack up to the log's smoothed outline,
  through the bark. Not cracks: the gap under lifting bark (background), the pith, oak's dark
  earlywood bands, cavities and decay pockets (rot work), and thin branched networks confined to
  one cross-section, which are insect galleries.
- **Insect damage**: small dark tunnels, roughly round in cross-section (about 1–5 mm), that
  meander through several slices. They are mostly in the sapwood not far below the bark. They
  may be partly filled with bore dust, which looks mottled.

## Conventions this dataset already follows

These are applied automatically by the postprocessing. A reviewer should not undo them.

- A dark gap hugging the bark, and the air sheet under lifting bark, belong to the background,
  not to Crack.
- Rot touching a crack stays Rot: a crack is the air gap (the old postprocessing rule "rot touching
  a crack becomes crack" is not used for the labels, 2026-10-11).
- Small holes enclosed by a defect belong to that defect.
- The log is one piece. Wood-like islands outside it are background.

## Decisions for a reviewer

You see one candidate component (outlined in yellow) and the class a model proposed for it.

- **keep**: it is a real instance of the proposed class. The outline only has to be roughly
  right; a slightly too large or small outline is still a keep.
- **delete**: it is not a defect of that class and not another defect either. Examples: noise
  specks, the normal ring pattern, reconstruction streaks or rings, anything outside the log,
  or an outline that has drifted onto healthy wood.
- **relabel**: it is a real defect but of another class. Give the class.
- **unsure**: the views do not let you decide. Prefer this to guessing; an unsure item goes
  to a human.

Size matters. A single insect gallery is a few mm across, while a knot or a rot region is
usually much larger. Something smaller than about 1 mm³ is almost always noise.

## Open questions for the dataset owner

- The ČSN EN 1310 / 1311 wording for each class, and whether types of crack should be told
  apart. (Sound and dead knots are not: answered 2026-10-11.)
- Whether discoloration without decay counts as Rot.
