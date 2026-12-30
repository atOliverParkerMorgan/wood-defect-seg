"""v2 (2026-12-18): the round-12 release folder from the reviewed state (~/rv15/after = round-11 builds + every
final-stage edit of configs/edits.json in ~/rv15/code). Not tagged or registered (nothing is committed yet).
python make_release.py OUT_DIR"""
import csv, hashlib, json, os, shutil, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, nibabel as nib
REL = os.environ.get("REL", "2026-12-18")
H = Path.home(); out = Path(sys.argv[1]); (out / "logs").mkdir(parents=True, exist_ok=True); (out / "gold").mkdir(exist_ok=True)
NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage", "Ignore (partial scan)"]
GOLD = H / "wood-defect-seg/data/raw/labels_final_v10"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
rows = []
for src, sub in [(sorted((H / "rv15/after").glob("DUB_*.nii.gz")), "logs"), (sorted(GOLD.glob("*.nii.gz")), "gold")]:
    for f in src:
        dst = out / sub / f.name; shutil.copyfile(f, dst)
        im = nib.load(str(dst)); lab = np.asarray(im.dataobj).astype(np.uint8); vv = float(np.prod(im.header.get_zooms()[:3])) / 1000
        cnt = np.bincount(lab.ravel(), minlength=8)
        rows.append([sub, f.name.replace(".nii.gz", "")] + [round(c * vv, 3) for c in cnt[:8]])
        print(sub, f.name, flush=True)
with open(out / "volumes.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["set", "case"] + [n + " (cm3)" for n in NAMES]); w.writerows(rows)
code = H / os.environ.get("CODE_TGZ", "rv15/code.tgz")
ne = len(json.loads((H / "rv15/code/configs/edits.json").read_text())["edits"]) if isinstance(json.loads((H / "rv15/code/configs/edits.json").read_text()), dict) else len(json.loads((H / "rv15/code/configs/edits.json").read_text()))
rel = {"release": REL, "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
       "code_commit": "none: branch dub36-fix worktree (base 740e950), uncommitted; code tarball sha256 " + sha(code),
       "how": "round-11 builds (data/annotation/cases/<log>/final; DUB_35/36 from ~/rv15/r12lab) + every stage-final voxel edit of configs/edits.json (scripts/review2/r12/after.py)",
       "edits": ne, "gold_dir": str(GOLD), "gold_version": 10, "registered": False}
(out / "release.json").write_text(json.dumps(rel, indent=1))
(out / "README.md").write_text(f"""# Oak log CT defect labels, round-12 release {REL} (not yet registered or tagged)

31 whole logs (logs/, labels 0-7) and the 21 gold parts (gold/, gold v10, unchanged). Labels: {", ".join(f"{i} {n}" for i, n in enumerate(NAMES))}.

Made from the round-11 builds plus {ne} final-stage voxel edits of round 12 (configs/edits.json on branch dub36-fix):
DUB_36 core rot and insect damage, DUB_35 rot, galleries on the band logs, bark blocks and islands, knot/rot gaps, the
faint seam on the Insect-seam logs, tunnels, crack within 2 mm of rot, ambrosia-beetle galleries across the log (Insect),
four image-review passes (every finding checked on the CT; pass 4 = the final double check on new slices) and the
frame-to-frame smoothing. Conventions are those of the
2026-12-02 release README plus: a thin dark line that lasts only a few mm along the log is an Insect gallery, a line that
runs along the log for cm is a Crack.

Not committed yet: the code that made it is the dub36-fix worktree (code tarball sha256 in release.json). Commit, tag
`labels/{REL}` and add it to configs/versions.json when the author accepts it.
""")
with open(out / "SHA256SUMS", "w") as fh:
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS": fh.write(f"{sha(p)}  {p.relative_to(out)}\n")
print("done", out)
