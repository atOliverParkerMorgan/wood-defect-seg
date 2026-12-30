"""The round-13 release folder from the rebuilt state ($R/after, default ~/r13). REL=<id> python release13.py OUT_DIR   (cluster, data repo)
logs/ 31 labels, gold/ gold v10 unchanged, volumes.csv, changes.csv (cm3 per class change against the previous release), README, release.json, SHA256SUMS."""
import csv, hashlib, json, os, shutil, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import nibabel as nib, numpy as np

H = Path.home(); R = Path(os.environ.get("R", H / "r13")); REL, PREV = os.environ["REL"], os.environ.get("PREV", "2026-12-18b"); out = Path(sys.argv[1])
STATE, GOLD, OLD = R / "after", H / "wood-defect-seg/data/raw/labels_final_v10", H / f"wood-defect-seg/data/release/final_labels_{PREV}/logs"
NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage", "Ignore (partial scan)"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def one(a):
    f, sub = a; dst = out / sub / f.name; shutil.copyfile(f, dst); im = nib.load(str(dst)); lab = np.asarray(im.dataobj).astype(np.uint8)
    vv = float(np.prod(im.header.get_zooms()[:3])) / 1000; c = f.name.replace(".nii.gz", ""); ch = {}
    assert lab.max() <= 7, f
    if sub == "logs":
        o = np.asarray(nib.load(str(OLD / f.name)).dataobj).astype(np.uint8); assert o.shape == lab.shape, f
        ch = {k: round(n * vv, 3) for k, n in enumerate(np.bincount((o.astype(np.int64) * 8 + lab).ravel(), minlength=64).tolist()) if n and k // 8 != k % 8}
    return [sub, c] + [round(int(n) * vv, 3) for n in np.bincount(lab.ravel(), minlength=8)], (c, ch)


if __name__ == "__main__":
    for s in ("logs", "gold"): (out / s).mkdir(parents=True, exist_ok=True)
    jobs = [(f, "logs") for f in sorted(STATE.glob("DUB_*.nii.gz"))] + [(f, "gold") for f in sorted(GOLD.glob("*.nii.gz"))]
    assert len(jobs) == 52, len(jobs)
    with ProcessPoolExecutor(int(os.environ.get("NP", 6))) as ex: res = list(ex.map(one, jobs))
    with open(out / "volumes.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["set", "case"] + [n + " (cm3)" for n in NAMES]); w.writerows(r[0] for r in res)
    tot = Counter()
    with open(out / "changes.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["case", "from", "to", "cm3"])
        for c, ch in (r[1] for r in res):
            for k, v in sorted(ch.items(), key=lambda t: -t[1]): w.writerow([c, NAMES[k // 8], NAMES[k % 8], v]); tot[k] += v
    ed = json.loads((R / "code/configs/edits.json").read_text())["edits"]
    (out / "release.json").write_text(json.dumps({"release": REL, "previous": PREV, "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": "none: branch dub36-fix worktree (base 740e950), uncommitted; code tarball sha256 " + sha(R / "code.tgz"),
        "how": "round-11 builds + every stage-final voxel edit of configs/edits.json (scripts/review2/r12/after.py)", "edits": len(ed),
        "edits_round" + os.environ.get("TAG", "c13")[1:]: sum(e["id"].startswith(os.environ.get("TAG", "c13")) for e in ed), "gold_version": 10, "registered": False}, indent=1))
    shutil.copyfile(R / "RELEASE_README.md", out / "README.md")
    with open(out / "SHA256SUMS", "w") as fh:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS": fh.write(f"{sha(p)}  {p.relative_to(out)}\n")
    print("changes against", PREV, {f"{NAMES[k // 8]}->{NAMES[k % 8]}": round(v, 1) for k, v in tot.most_common(14)})
