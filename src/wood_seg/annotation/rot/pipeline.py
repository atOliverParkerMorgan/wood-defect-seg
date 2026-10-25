"""Per log: rot levels, objects, the page's selection and images (``annotate rot``); and step 1b of
``apply`` (`apply_case_levels`)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import nibabel as nib
import numpy as np

from wood_seg import config
from wood_seg.annotation import consensus, volumes
from wood_seg.annotation.rot import choose, levels as L, render
from wood_seg.annotation.rot.apply_levels import (CRACK, GROW_INTO, INSECT, apply_levels, component_overrides,
                                                    deleted_by_default)

GOLD_ROOT = Path("data/annotation/gold_rot")
PROBS = Path("data/annotation/rot_probs")
GOLD_V2 = Path("data/raw/labels_bark_v2")
SPOT_ORDER = ("small_knot_core", "outside_log", "filter_deleted", "near_surface", "seam", "differs", "one_model")


def jobs(cases_root: Path, gold: bool, images: Path, labels: Path, gold_root: Path = GOLD_ROOT,
         probs_root: Path = PROBS, with_human: bool = True) -> List[dict]:
    out = []
    if gold:
        from wood_seg.annotation.cli import PAIR, _held_out_prediction

        for p in sorted(Path(labels).glob("*.nii.gz")):
            case = p.name[: -len(".nii.gz")]
            v2 = GOLD_V2 / p.name
            probs = [Path(probs_root) / s.split(":")[0] / f"{case}_rot.nii.gz" for s in PAIR]
            out.append({"case": case, "ct": str(Path(images) / f"{case}_0000.nii.gz"),
                        "voters": [str(_held_out_prediction(s, case)) for s in PAIR], "convention": "enclosed",
                        "probs": [str(q) for q in probs] if all(q.exists() for q in probs) else [],
                        "label": str(v2 if v2.exists() else p), "out": str(Path(gold_root) / case),
                        "layer": str(Path("data/annotation/gold_bark") / case / "bark" / "layer.nii.gz"),
                        "n_overview": 1, "max_spots": 2})
        return out
    from wood_seg.annotation.cli import _human_files

    for d in sorted(p for p in Path(cases_root).iterdir() if (p / "meta.json").exists()):
        meta = json.loads((d / "meta.json").read_text())
        human: Dict[str, dict] = {}
        for f in (_human_files([], d) if with_human else []):
            human.update(json.loads(f.read_text()).get("decisions", {}))
        raw = meta.get("raw_voters")          # GPU stage 2: raw predictions, so the enclosed convention applies
        probs = meta.get("rot_probs", [])
        out.append({"case": d.name, "ct": meta["ct"], "voters": list(raw or meta["voters"]),
                    "stored_voters": list(meta["voters"]),
                    "convention": "enclosed" if raw else "stored", "probs": list(probs), "label": None,
                    "out": str(d), "n_overview": 4, "max_spots": 6, "human": human,
                    "decisions": json.loads((d / "decisions.json").read_text()) if (d / "decisions.json").exists() else {},
                    "layer": str(d / "bark" / "layer.nii.gz")})
    return out


def _save(path: Path, data: np.ndarray, affine: np.ndarray, dtype) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data.astype(dtype, copy=False), affine), str(path))


def select_page(records: List[dict], n_overview: int, max_spots: int) -> None:
    """Mark each record's place on the page: overview (largest), big, spot (spread over kinds), or none."""
    by_vol = sorted(records, key=lambda r: -r["vol_mm3"]["wide"])
    for r in records:
        r["page"] = None
    for r in by_vol[:n_overview]:
        r["page"] = "overview"
    for r in by_vol:
        if r["page"] is None and "big" in r["kinds"]:
            r["page"] = "big"
    pools = {k: [r for r in by_vol if r["page"] is None and k in r["kinds"] and r["vol_mm3"]["wide"] >= 20.0]
             for k in SPOT_ORDER}
    picked = 0
    while picked < max_spots and any(pools.values()):
        for k in SPOT_ORDER:
            while pools[k] and pools[k][0]["page"] is not None:
                pools[k].pop(0)
            if pools[k] and picked < max_spots:
                pools[k].pop(0)["page"] = "spot"
                picked += 1


def _stored_voters(job: dict, voters: List[np.ndarray]) -> List[np.ndarray]:
    """The voters the component decisions were made on: the stored ones, not stage 2's raw ones."""
    paths = job.get("stored_voters")
    if not paths or list(paths) == list(job["voters"]):
        return voters
    return [volumes.load(p, np.uint8).data for p in paths]


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = int(a.sum()) + int(b.sum())
    return 2 * int((a & b).sum()) / s if s else float("nan")


def run_job(job: dict, render_images: bool = True) -> dict:
    from wood_seg.postprocessing.rules import postprocess

    case = job["case"]
    ctv = volumes.load(job["ct"])
    ct, zooms = ctv.data, ctv.zooms
    voters = [volumes.load(p, np.uint8).data for p in job["voters"]]
    if job["convention"] == "enclosed":
        voters = [postprocess(v, rot_convention="enclosed")[0] for v in voters]
    probs = [volumes.load(p, np.uint8).data for p in job["probs"]] or None
    axis = volumes.infer_log_axis(ct.shape, zooms)
    lv = L.level_map(voters, probs)
    lab, n = L.objects(lv)
    cons, _ = consensus.majority_vote(voters, config.NUM_CLASSES)
    material = None
    if job.get("layer") and Path(job["layer"]).exists():
        from wood_seg.annotation.bark.layer import BARK, WOOD

        lay = volumes.load(job["layer"], np.uint8).data
        material = (lay == WOOD) | (lay == BARK)
        del lay
    recs = L.describe(case, lv, lab, n, cons, ct, zooms, axis, log_material=material)
    human = job.get("human") or {}
    decided = job.get("decisions") or {}
    if human or decided:
        from wood_seg.annotation.components import label_class

        # Component ids (<log>|<cls>|<k>) belong to the stored voters, whatever the levels came from.
        stored = _stored_voters(job, voters)
        comp_rot = label_class(stored, L.ROT)[1]
        if human:                                              # settled by your component decisions: not asked
            classes = sorted({int(k.split("|")[1]) for k in human if k.startswith(case + "|")})
            comp = {c: (comp_rot if c == L.ROT else label_class(stored, c)[1]) for c in classes}
            over, _ = component_overrides(recs, lab, comp, human, case)
            for r in recs:
                if r["id"] in over:
                    r["earlier"] = over[r["id"]]
        gone = deleted_by_default(recs, lab, comp_rot, decided, case)
        for r in recs:                                         # deleted by the filter: proposed not rot
            if r["id"] in gone and r.get("earlier") != "not rot":
                r["kinds"].append("filter_deleted")
        del comp_rot, stored
    select_page([r for r in recs if r.get("earlier") != "not rot" and "scan_end" not in r["kinds"]],
                job["n_overview"], job["max_spots"])
    out = Path(job["out"]) / "rot"
    if (out / "objects.json").exists():                       # keep the old revision, for carrying choices
        (out / "history").mkdir(parents=True, exist_ok=True)
        rev = choose.rev_of(out)
        shutil.copyfile(out / "objects.json", out / "history" / f"{rev}.json")
        for name in ("objects.nii.gz", "meta.json"):
            if (out / name).exists():
                shutil.copyfile(out / name, out / "history" / f"{rev}.{name}")
    if (out / "img").is_dir():
        shutil.rmtree(out / "img")
    for r in recs:
        if r.get("page") and render_images:
            name = r["id"].replace(":", "_") + ".png"
            render.object_image(ct, lv, lab, cons, r, axis, zooms, out / "img" / name)
            r["image"] = f"img/{name}"
    _save(out / "levels.nii.gz", lv, ctv.affine, np.uint8)
    _save(out / "objects.nii.gz", lab, ctv.affine, np.int32)
    (out / "objects.json").write_text(json.dumps(recs))
    meta = {"case": case, "log": choose.log_of(case), "proposed": L.propose_log(choose.log_of(case), recs),
            "convention": job["convention"], "has_soft": probs is not None, "n_objects": n,
            "voters": job["voters"], "probs": job["probs"], "label": job.get("label")}
    if job.get("label"):
        g = volumes.load(job["label"], np.uint8).data == L.ROT
        meta["score"] = {name: round(dice((lv >= 1) & (lv <= code), g), 4) for code, name in L.NAMES.items()
                         if code != L.SOFT or probs is not None}
        meta["score"]["gold_mm3"] = round(float(g.sum() * np.prod(zooms)), 1)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def choices_for(rot_dir: Path, records: List[dict], meta: dict, lab: np.ndarray, docs: List[dict],
                overrides: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    case = meta["case"]
    lvl = choose.log_level(docs, meta["log"], meta["proposed"])
    user = choose.object_choices(case, docs, choose.rev_of(rot_dir), lab, rot_dir / "history",
                                 {r["id"]: float(r["vol_mm3"].get("wide", 0.0)) for r in records})
    return choose.resolve(records, lvl, user, overrides or {})


def apply_case_levels(case_dir: Path, case: str, final: np.ndarray, voters: List[np.ndarray],
                      human: Dict[str, dict], provenance: list, docs: Optional[List[dict]] = None):
    """Step 1b: the chosen level per rot object, on top of the component decisions."""
    from wood_seg.annotation.components import label_class

    rot_dir = Path(case_dir) / "rot"
    records = json.loads((rot_dir / "objects.json").read_text())
    meta = json.loads((rot_dir / "meta.json").read_text())
    if not records:
        return final, provenance
    levels = volumes.load(rot_dir / "levels.nii.gz", np.uint8).data
    lab = np.asarray(nib.load(str(rot_dir / "objects.nii.gz")).dataobj).astype(np.int32)
    # *voters* are the stored voters: your component decisions (<log>|<cls>|<k>) refer to them.
    classes = sorted({int(k.split("|")[1]) for k in human if k.startswith(case + "|")})
    comp = {c: label_class(voters, c)[1] for c in classes}
    over, protected = component_overrides(records, lab, comp, human, case)
    del comp
    protected |= final == INSECT
    grow = GROW_INTO
    if meta["convention"] == "enclosed":
        # Stage 2 (Q3): the levels come from the raw voters with air enclosed in rot as rot. In the
        # stored voters the old rule made such rot crack, so the chosen level also takes crack.
        from wood_seg.postprocessing.rules import postprocess

        voters = [postprocess(volumes.load(p, np.uint8).data, rot_convention="enclosed")[0] for p in meta["voters"]]
        grow = GROW_INTO + (CRACK,)
    docs = choose.read_human_docs() if docs is None else docs
    choice = choices_for(rot_dir, records, meta, lab, docs, over)
    final = apply_levels(final, voters, levels, lab, records, choice, protected, grow_into=grow)
    tally: Dict[str, int] = {}
    for c in choice.values():
        tally[c] = tally.get(c, 0) + 1
    (rot_dir / "status.json").write_text(json.dumps({"rev": choose.rev_of(rot_dir), "choices": tally,
                                                     "from_component_decisions": len(over)}))
    provenance = list(provenance) + [{"cls": L.ROT, "decision": f"level:{c}", "source": "rot levels",
                                      "components": k} for c, k in sorted(tally.items())]
    return final, provenance
