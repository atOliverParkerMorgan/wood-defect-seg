"""Model-assisted, agent-reviewed annotation of unlabelled logs (see docs/AGENTIC_ANNOTATION.md).

How a log's final labels are made (`wood-seg annotate`, the commands in ``cli.py``):

1. **Case** (``annotate case`` / ``cases``): the two nnU-Net voters' labelmaps are combined per voxel
   (``consensus``), split into connected components with features (``components``), scored by a
   real-vs-spurious filter (``classifier``), given a default decision and, if doubtful, a review task
   (``tasks``) with images (``render``). ``scan_range`` finds the partially scanned log ends (label 7).
2. **Apply** (``annotate apply``, ``cli._apply_case``), in this order, on every rebuild:

   a. component decisions, human > agent > default (``apply``);
   b. rot: the chosen outline level per object (``rot/``);
   c. cracks redrawn from the CT, once their review is applied (``crack/``);
   d. knots near the bark: bands under the bark go, stubs through it stay (``knot/``), on logs marked "apply";
   e. the bark layer: the shell between the outer surface and the bark/wood boundary (``bark/``);
   f. background and healthy wood from the CT (``background``), then the air inside the log takes the class of
      the defect it belongs to (``voids``), then touching defects are decided as one object (``reconcile``);
   g. the user's pins as local corrections (``pins``), then Claude's exact edits (``edits``), then the author's own
      edits painted in 3D Slicer (``slicer_edits``, ``scripts/slicer_edit.sh``), exact voxels, last;
   h. label 7 on the scan ends, and the Slicer export (``cli._write_final``).

3. **Gold** (``annotate gold-benchmark``, ``final-gold``): the same procedure on the hand-annotated parts, from
   held-out predictions, scored against the hand labels (``gold``, ``final_gold``).

Each per-class step has a subpackage with the same layout: the step itself, ``commands`` (its CLI), ``render``
(review images), a static review page (``*_page.html``) and a reader for the user's exports. Small shared
helpers are in ``common``; volume IO and log geometry in ``volumes``.
"""
