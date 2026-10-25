"""The rot review page (`build`) and the calibration score on the annotated parts (`score`)."""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import nibabel as nib
import numpy as np

from wood_seg.annotation import volumes
from wood_seg.annotation.components import bbox_slices
from wood_seg.annotation.rot import choose, levels as L
from wood_seg.annotation.rot.pipeline import GOLD_V2


def build(dirs: List[Tuple[Path, bool]], human: Path, out: Path, offer_soft: bool = False) -> int:
    """*offer_soft*: show the Soft level where probability maps exist. Off by default: on the annotated
    parts every threshold from 0.05 to 0.3 scored at or below Wide, and the 31 logs have no maps."""
    docs = choose.read_human_docs(human)
    logs: Dict[str, dict] = {}
    for d, gold in dirs:
        rot = d / "rot"
        recs = json.loads((rot / "objects.json").read_text())
        meta = json.loads((rot / "meta.json").read_text())
        case, log, rev = meta["case"], meta["log"], choose.rev_of(rot)
        e = logs.setdefault(log, {"log": log, "gold": gold, "revs": {}, "items": [], "has_soft": False,
                                  "proposed": "wide", "n_objects": 0, "n_settled": 0,
                                  "mm3": {"core": 0.0, "wide": 0.0, "soft": 0.0}})
        e["revs"][case] = rev
        e["has_soft"] = e["has_soft"] or (meta["has_soft"] and offer_soft)
        if meta["proposed"] == "core":
            e["proposed"] = "core"
        user = choose.object_choices(case, docs, rev)
        for r in recs:
            if r.get("earlier") == "not rot":
                e["n_settled"] += 1
                continue
            if "scan_end" in r["kinds"]:            # beyond the valid range: label 7, not reviewed
                continue
            e["n_objects"] += 1
            for k, v in r["vol_mm3"].items():
                e["mm3"][k] += v
            if not r.get("page") or not r.get("image"):
                continue
            dst = Path(out) / "img" / case / Path(r["image"]).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(rot / r["image"], dst)
            e["items"].append({"id": r["id"], "case": case, "image": str(dst.relative_to(out)), "page": r["page"],
                               "kinds": r["kinds"], "vol": r["vol_mm3"], "thickness_mm": r["thickness_mm"],
                               "depth_mm": r["depth_mm"], "proposal": L.propose_object(r, "log"),
                               "earlier": r.get("earlier"), "choice": user.get(r["id"])})
    for e in logs.values():
        e["level"] = choose.log_level(docs, e["log"], e["proposed"])
        e["mm3"] = {k: round(v / 1000, 2) for k, v in e["mm3"].items()}      # cm3 on the page
        order = {"overview": 0, "big": 1, "spot": 2}
        e["items"].sort(key=lambda it: (order.get(it["page"], 3), -it["vol"]["wide"]))
    status = {}
    for d in sorted(docs, key=lambda d: str(d.get("exported_at", ""))):
        status.update(d.get("logs") or {})
    for e in logs.values():
        e["status"] = status.get(e["log"], "open")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tasks.js").write_text("window.ROT = " + json.dumps({"logs": list(logs.values())}) + ";\n")
    shutil.copyfile(Path(__file__).with_name("rot_page.html"), out / "index.html")
    return len(logs)


def rot_mask(levels: np.ndarray, lab: np.ndarray, records: List[dict], choice: Dict[str, str]) -> np.ndarray:
    """The rot voxels a choice per object gives (what step 1b writes, before protections)."""
    m = np.zeros(levels.shape, bool)
    for r in records:
        c = choice.get(r["id"], "not rot")
        if c == "not rot":
            continue
        sl = bbox_slices(r)
        lv = levels[sl]
        m[sl] |= (lab[sl] == r["k"]) & (lv >= 1) & (lv <= L.CODES[c])
    return m


def _dice(t):
    d = 2 * t[0] + t[1] + t[2]
    return 2 * t[0] / d if d else math.nan


def score(gold_root: Path, human: Path, labels: Path) -> str:
    docs = choose.read_human_docs(human)
    tallies: Dict[str, Dict[str, List[int]]] = {}
    for d in sorted(Path(gold_root).iterdir()):
        rot = d / "rot"
        if not (rot / "objects.json").exists():
            continue
        recs = json.loads((rot / "objects.json").read_text())
        meta = json.loads((rot / "meta.json").read_text())
        case, log = meta["case"], meta["log"]
        label = GOLD_V2 / f"{case}.nii.gz"            # gold v2 (with the Q5 fix) when it exists, as today
        if not label.exists():
            label = Path(meta.get("label") or Path(labels) / f"{case}.nii.gz")
        g = volumes.load(label, np.uint8).data == L.ROT
        levels = volumes.load(rot / "levels.nii.gz", np.uint8).data
        lab = np.asarray(nib.load(str(rot / "objects.nii.gz")).dataobj).astype(np.int32)
        variants = {name: {r["id"]: name for r in recs} for name in ("core", "wide")}
        if meta["has_soft"]:
            variants["soft"] = {r["id"]: "soft" for r in recs}
        variants["proposal"] = choose.resolve(recs, meta["proposed"], {}, {})
        mine = choose.object_choices(case, docs, choose.rev_of(rot), lab, rot / "history",
                                     {r["id"]: float(r["vol_mm3"].get("wide", 0.0)) for r in recs})
        if mine or any(log in (dd.get("levels") or {}) for dd in docs):
            from wood_seg.annotation.rot.pipeline import choices_for

            variants["yours"] = choices_for(rot, recs, meta, lab, docs)
        t = tallies.setdefault(log, {})
        for name, ch in variants.items():
            m = rot_mask(levels, lab, recs, ch)
            acc = t.setdefault(name, [0, 0, 0])
            acc[0] += int((m & g).sum())
            acc[1] += int((m & ~g).sum())
            acc[2] += int((~m & g).sum())
    names = ["core", "wide", "soft", "proposal", "yours"]
    names = [n for n in names if any(n in t for t in tallies.values())]
    lines = ["log      " + " ".join(f"{n:>9s}" for n in names)]
    means = {n: [] for n in names}
    for log, t in sorted(tallies.items()):
        row = []
        for n in names:
            v = _dice(t[n]) if n in t else math.nan
            if not math.isnan(v):
                means[n].append(v)
            row.append(f"{v:9.3f}")
        lines.append(f"{log:8s} " + " ".join(row))
    lines.append("mean     " + " ".join(f"{np.mean(means[n]) if means[n] else math.nan:9.3f}" for n in names))
    result = {log: {n: _dice(v) for n, v in t.items()} for log, t in tallies.items()}
    (Path(gold_root) / "score.json").write_text(json.dumps(result, indent=1))
    return "\n".join(lines)
