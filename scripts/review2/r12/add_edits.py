"""Round 12: add one tool's per-log voxel edits to configs/edits.json (laptop, in the worktree).

python add_edits.py KIND SRC_DIR WHY_TEMPLATE [ASKED]
  KIND          the edit's name: id c12-<log>-<KIND>, file edits/<log>_r12_<KIND>.npz
  SRC_DIR       holds <log>.npz (x, y, z, to, was) per log; logs with no change are skipped; several dirs can be
                given joined by ',' and are merged per log (a voxel in a later dir wins, `was` from the first)
  WHY_TEMPLATE  text; {n} is replaced with the voxel count, {by} with the per class change counts
Entries are appended as single lines before the closing ']' of the edits list. An entry with the same id is replaced.
"""
import json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np

NAMES = {0: "Background", 1: "Wood", 2: "Knot", 3: "Rot", 4: "Bark", 5: "Crack", 6: "Insect", 7: "Ignore"}
ROOT = Path(__file__).resolve().parents[3]
kind, srcs, why = sys.argv[1], [Path(p) for p in sys.argv[2].split(",")], sys.argv[3]
asked = sys.argv[4] if len(sys.argv) > 4 else ("Author, 2026-12-17: \"continue until all credits are spent ... review and "
                                                 "review and fix until all the logs are absolutely consistent and perfect "
                                                 "with your expertise and common sense for all angles and axis\"")
ej = ROOT / "configs" / "edits.json"
text = ej.read_text()
cases = sorted({p.stem for s in srcs for p in s.glob("DUB_*.npz")}, key=lambda c: int(c.split("_")[1]))
added = []
for case in cases:
    vox = {}
    for s in srcs:
        f = s / f"{case}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        for x, y, z, t, w in zip(d["x"].tolist(), d["y"].tolist(), d["z"].tolist(), d["to"].tolist(), d["was"].tolist()):
            k = (x, y, z)
            vox[k] = (t, vox[k][1] if k in vox else w)
    vox = {k: v for k, v in vox.items() if v[0] != v[1]}
    if not vox:
        continue
    a = np.array([(*k, *v) for k, v in vox.items()], dtype=np.int32)
    out = ROOT / "configs" / "edits" / f"{case}_r12_{kind}.npz"
    np.savez_compressed(out, x=a[:, 0].astype(np.uint16), y=a[:, 1].astype(np.uint16), z=a[:, 2].astype(np.uint16),
                        to=a[:, 3].astype(np.uint8), was=a[:, 4].astype(np.uint8))
    by = Counter((int(w), int(t)) for t, w in vox.values())
    bys = ", ".join(f"{NAMES[w]}->{NAMES[t]} {n}" for (w, t), n in by.most_common())
    eid = f"c12-{case}-{kind}"
    ent = dict(id=eid, case=case, op="voxels", stage="final", file=f"edits/{case}_r12_{kind}.npz", to="per voxel",
               asked=asked, why=why.replace("{n}", str(len(vox))).replace("{by}", bys))
    line = " " + json.dumps(ent, ensure_ascii=False)
    pat = re.compile(r'^ \{"id": "' + re.escape(eid) + r'".*$', re.M)
    if pat.search(text):
        text = pat.sub(lambda m: line + ("," if m.group(0).rstrip().endswith(",") else ""), text)
    else:
        i = text.rstrip().rfind("]")
        head = text[:i].rstrip()
        text = head + ",\n" + line + "\n" + text[i:]
    added.append((case, len(vox)))
json.loads(text)
ej.write_text(text)
print(kind, len(added), "logs", sum(n for _, n in added), "voxels", added)
