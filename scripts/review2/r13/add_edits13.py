"""Round 13: register per-log voxel edits in configs/edits.json. python add_edits13.py KIND WHY DIR[,DIR...]
DIRs are applied in order (DIR/<log>.npz: x, y, z, to, was). Per voxel the first `was` and the last `to` are kept, a
voxel that comes back to where it began is dropped, and a chain that does not fit together (a later `was` that is not
the earlier `to`) stops the script. Entry id c13-<log>-<KIND>, file edits/<log>_r13_<KIND>.npz; same id = replaced.
"""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np

NAMES = {0: "Background", 1: "Wood", 2: "Knot", 3: "Rot", 4: "Bark", 5: "Crack", 6: "Insect", 7: "Ignore"}
ROOT = Path(__file__).resolve().parents[3]
ASKED = ('Author, 2026-12-23: "review the data set and make manual improvements ... so the log CT scans are consistent '
         'frame by frame"')


def chain(files):
    """One (key, to, was) set from edit files applied in order; key = x << 32 | y << 16 | z."""
    key = to = was = None
    for f in files:
        d = np.load(f); k = (d["x"].astype(np.int64) << 32) | (d["y"].astype(np.int64) << 16) | d["z"].astype(np.int64)
        if len(np.unique(k)) != len(k):
            raise SystemExit(f"{f}: a voxel appears twice")
        o = np.argsort(k); k, t, w = k[o], d["to"][o].astype(np.uint8), d["was"][o].astype(np.uint8)
        if key is None:
            key, to, was = k, t, w
            continue
        i = np.searchsorted(key, k); hit = (i < len(key)) & (key[np.minimum(i, len(key) - 1)] == k)
        if (to[i[hit]] != w[hit]).any():
            raise SystemExit(f"{f}: {int((to[i[hit]] != w[hit]).sum())} voxels do not continue the earlier edit")
        to[i[hit]] = t[hit]
        key, to, was = np.concatenate([key, k[~hit]]), np.concatenate([to, t[~hit]]), np.concatenate([was, w[~hit]])
        o = np.argsort(key); key, to, was = key[o], to[o], was[o]
    m = to != was
    return key[m], to[m], was[m]


def main(kind, why, dirs):
    ej = ROOT / "configs/edits.json"; doc = json.loads(ej.read_text()); text = ej.read_text()
    have = {e["id"] for e in doc["edits"]}; new = []; total = 0
    for case in sorted({p.stem for d in dirs for p in d.glob("DUB_*.npz")}, key=lambda c: int(c.split("_")[1])):
        key, to, was = chain([d / f"{case}.npz" for d in dirs if (d / f"{case}.npz").exists()])
        if not len(key):
            continue
        rel = f"edits/{case}_r13_{kind}.npz"
        np.savez_compressed(ROOT / "configs" / rel, x=(key >> 32).astype(np.uint16), y=((key >> 16) & 0xFFFF).astype(np.uint16),
                            z=(key & 0xFFFF).astype(np.uint16), to=to, was=was)
        by = ", ".join(f"{NAMES[w]}->{NAMES[t]} {n}" for (w, t), n in Counter(zip(was.tolist(), to.tolist())).most_common())
        new.append(dict(id=f"c13-{case}-{kind}", case=case, op="voxels", stage="final", file=rel, to="per voxel", asked=ASKED,
                        why=why.replace("{n}", str(len(key))).replace("{by}", by)))
        total += len(key)
    ids = {e["id"] for e in new}; lines = text.splitlines()
    if ids & have:                                                  # replace: drop the old lines first (one entry a line)
        lines = [l for l in lines if not any(l.startswith(f' {{"id": "{i}"') for i in ids)]
        text = "\n".join(lines) + "\n"
    i = text.rstrip().rfind("]"); head = text[:i].rstrip().rstrip(",")
    text = head + "".join(",\n " + json.dumps(e, ensure_ascii=False) for e in new) + "\n" + text[i:]
    n = len(json.loads(text)["edits"]); assert n == len(have | ids), (n, len(have | ids))
    ej.write_text(text); print(kind, len(new), "logs", total, "voxels")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [Path(p) for p in sys.argv[3].split(",")])
