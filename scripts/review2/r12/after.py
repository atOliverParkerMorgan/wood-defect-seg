"""Round 12: the current state of one log = base labels + every final-stage edit of configs/edits.json (cluster).

python after.py CASE OUT_DIR   base: LABELS env (r12lab for DUB_35/36) or the build's final/CASE.nii.gz.
Edits come from EDITS_ROOT (default ~/rv15/code: src/ and configs/ shipped from the worktree). Writes OUT/CASE.nii.gz
and OUT/CASE_edits.json (voxels and stale voxels per edit) - the volume the audits and the later rules read.
"""
import json, os, sys
from pathlib import Path
import nibabel as nib
import numpy as np

root = Path(os.environ.get("EDITS_ROOT", Path.home() / "rv15/code"))
sys.path.insert(0, str(root / "src"))
os.chdir(root)  # edits.load reads configs/edits.json relative to the repo
from wood_seg.annotation import edits  # noqa: E402

case, out = sys.argv[1], Path(sys.argv[2])
base = os.environ.get("LABELS", str(Path.home() / f"wood-defect-seg/data/annotation/cases/{case}/final/{case}.nii.gz"))
im = nib.load(base)
lab = np.asarray(im.dataobj).astype(np.uint8)
es = edits.load(case, stage="final")
res, recs = edits.apply(lab, None, es, im.header.get_zooms())
out.mkdir(parents=True, exist_ok=True)
nib.save(nib.Nifti1Image(res.astype(np.uint8), im.affine, im.header), str(out / f"{case}.nii.gz"))
rr = [dict(id=r.get("id"), voxels=r.get("voxels"), stale=r.get("stale")) for r in recs]
(out / f"{case}_edits.json").write_text(json.dumps(dict(case=case, base=base, edits=rr)))
print(case, rr)
