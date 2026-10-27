"""The 31 unannotated logs: redraw each log's cracks from its final labels, find possible misses, and build the
review page. Nothing here writes the final labels; `crack-apply` does, after the review."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

HUMAN = Path("data/annotation/human")
HUMAN_CRACK = Path("data/annotation/human_crack")
REVIEW = Path("data/annotation/crack_review")


def rev_of(crack_dir: Path) -> str:
    return hashlib.sha1((Path(crack_dir) / "codes.nii.gz").read_bytes()).hexdigest()[:12]


def relabelled_to_crack(human_dir: Path, case: str) -> List[str]:
    """Ids of this log's insect components the user relabelled to crack (any export in *human_dir*)."""
    ids = set()
    for p in sorted(Path(human_dir).glob("*.json")) if Path(human_dir).is_dir() else []:
        try:
            dec = json.loads(p.read_text()).get("decisions", {})
        except (OSError, json.JSONDecodeError):
            continue
        for k, v in dec.items():
            if k.startswith(f"{case}|6|") and v.get("decision") == "relabel" and v.get("cls") == 5:
                ids.add(k)
    return sorted(ids, key=lambda k: int(k.rsplit("|", 1)[1]))


def component_masks(case_dir: Path, meta: dict, ids: List[str], shape) -> Dict[str, np.ndarray]:
    """Voxel masks of the given insect components (labelled from the voters, as when they were extracted)."""
    if not ids:
        return {}
    from wood_seg.annotation import volumes
    from wood_seg.annotation.components import label_class

    recs = {r["id"]: r for r in json.loads((case_dir / "components.json").read_text())}
    voters = [volumes.load(p, np.uint8).data for p in meta["voters"]]
    _, lab, _ = label_class(voters, 6)
    del voters
    out = {}
    for cid in ids:
        r = recs.get(cid)
        if r is None:
            continue
        m = np.zeros(shape, bool)
        sl = tuple(slice(a, b) for a, b in r["bbox"])
        m[sl] = lab[sl] == r["k"]
        out[cid] = m
    return out


def log_job(case_dir: Path, human_dir: Path = HUMAN, human_crack: Path = HUMAN_CRACK) -> dict:
    from wood_seg.annotation import scan_range, volumes
    from wood_seg.annotation.crack import candidates, decisions, render, rules
    from wood_seg.annotation.crack.darkness import air_level
    from wood_seg.annotation.crack.redraw import envelope_and_material

    case_dir = Path(case_dir)
    case = case_dir.name
    meta = json.loads((case_dir / "meta.json").read_text())
    ctv = volumes.load(meta["ct"])
    ct, zooms = ctv.data, tuple(float(z) for z in meta["zooms"])
    axis = int(meta["axis"])
    finalv = volumes.load(case_dir / "final" / f"{case}.nii.gz", np.uint8)
    final = finalv.data
    from wood_seg.annotation.bark.refine import layer_path

    lp = layer_path(case_dir / "bark")
    layer = volumes.load(lp, np.uint8).data if lp.exists() else None
    cdir = case_dir / "crack"
    st = cdir / "status.json"
    if st.exists() and json.loads(st.read_text()).get("applied"):
        # final/ holds this log's redraw already: start from the labels the codes are applied to
        from wood_seg.annotation.cli import _decided

        final = _decided(case_dir, [], [], 0.7, crack=False)["labels"]

    # decisions made on the previous revision: kept candidates seed, a rejected reversal spares the relabels
    extra, keep_crack, reject = None, None, False
    rel_ids = relabelled_to_crack(human_dir, case)
    masks = component_masks(case_dir, meta, rel_ids, final.shape)
    if (cdir / "codes.nii.gz").exists():
        dec = decisions.log_decisions(decisions.read_docs(human_crack), case, rev_of(cdir))
        kept = [int(cid.split(":")[1]) for cid, v in dec["candidates"].items() if v == "keep"]
        if kept and (cdir / "candidates.nii.gz").exists():
            extra = np.isin(volumes.load(cdir / "candidates.nii.gz", np.uint8).data, kept)
        reject = dec["reversal"] == "reject"
        if reject and masks:
            keep_crack = np.zeros(final.shape, bool)
            for m in masks.values():
                keep_crack |= m

    geom = envelope_and_material(ct, axis, zooms)
    env, mat, centre, radius = geom
    code, stats = rules.crack_case(ct, final, layer, zooms, axis, extra_seeds=extra, keep_crack=keep_crack, geom=geom)
    if masks and not reject:                      # relabels the redraw drops go back to insect (listed as reversals)
        code = rules.reverse_dropped(code, masks.values())
        stats.update({f"to_{k}_vox": int((code == c).sum()) for k, c in
                      (("insect", rules.CODE_INSECT), ("wood", rules.CODE_WOOD), ("background", rules.CODE_BACKGROUND))})
    new = rules.apply_codes(final, code)
    cand, rows = candidates.misses(ct, new, layer, env, mat, zooms, axis, air_level(ct, ~env), centre)

    cdir.mkdir(parents=True, exist_ok=True)
    for old in cdir.glob("*.png"):
        old.unlink()
    volumes.save_labels(cdir / "codes.nii.gz", code, finalv.affine)
    volumes.save_labels(cdir / "candidates.nii.gz", cand, finalv.affine)
    rev = rev_of(cdir)
    reversals = []
    for cid, m in masks.items():
        n = int(m.sum())
        if n and float((code[m] == rules.CODE_INSECT).sum()) / n >= 0.5:
            reversals.append({"id": cid, "vox": n, "c": [round(float(x), 1) for x in np.argwhere(m).mean(axis=0)]})
    for r in rows:
        r["id"] = f"{case}:{r['id']}"
    stats.update(rev=rev, candidates=len(rows), reversals=len(reversals), seeds_extra=int(extra.sum()) if extra is not None
                 else 0, spared=int(keep_crack.sum()) if keep_crack is not None else 0)
    (cdir / "stats.json").write_text(json.dumps(stats, indent=1))
    (cdir / "candidates.json").write_text(json.dumps(rows, indent=1))
    (cdir / "reversals.json").write_text(json.dumps(reversals, indent=1))

    doc = scan_range.load_doc(case_dir)
    start, end = scan_range.effective_range(doc, case) if doc else (0, ct.shape[axis])
    window = meta.get("window") or np.percentile(ct[::4, ::4, ::4], [1, 99.5]).tolist()
    old_c, new_c = final == 5, new == 5
    render.qa_image(ct, old_c, new_c, axis, zooms, centre, radius, window, start, end, cdir / "qa.png", case)
    for j, pt in enumerate(render.spot_points(old_c, new_c, axis), start=1):
        render.crop(ct, [(old_c, render.OLD), (new_c, render.NEW)], axis, zooms, pt, window, cdir / f"spot_{j}.png",
                    f"{case}: where the redraw changed most ({j}); blue dashed old, red new")
    for j, r in enumerate(rows, start=1):
        render.crop(ct, [(new_c, render.NEW), (cand == j, render.CAND)], axis, zooms, r["c"], window,
                    cdir / f"cand_{j}.png", f"{r['id']}: possible missed crack (yellow), {r['along_mm']} mm along the "
                    f"log, darkness {r['mean_dark']}; red = cracks already labelled")
    for j, rv in enumerate(reversals[:4], start=1):
        render.crop(ct, [(masks[rv["id"]], render.CAND), (new_c, render.NEW)], axis, zooms, rv["c"], window,
                    cdir / f"rev_{j}.png", f"{rv['id']}: your insect→crack relabel (yellow), a network in one "
                    "cross-section; red = cracks after the redraw")
    return stats


def refresh_candidates(case_dir: Path) -> dict:
    """Recompute only the possible misses (and their crops) of a log already redrawn: the codes, their revision and
    the other images stay as they are."""
    from wood_seg.annotation import volumes
    from wood_seg.annotation.crack import candidates, render, rules
    from wood_seg.annotation.crack.darkness import air_level
    from wood_seg.annotation.crack.redraw import envelope_and_material

    case_dir = Path(case_dir)
    case, cdir = case_dir.name, case_dir / "crack"
    meta = json.loads((case_dir / "meta.json").read_text())
    ct = volumes.load(meta["ct"]).data
    zooms, axis = tuple(float(z) for z in meta["zooms"]), int(meta["axis"])
    finalv = volumes.load(case_dir / "final" / f"{case}.nii.gz", np.uint8)
    from wood_seg.annotation.bark.refine import layer_path

    lp = layer_path(case_dir / "bark")
    layer = volumes.load(lp, np.uint8).data if lp.exists() else None
    new = rules.apply_codes(finalv.data, volumes.load(cdir / "codes.nii.gz", np.uint8).data)
    env, mat, centre, _ = envelope_and_material(ct, axis, zooms)
    cand, rows = candidates.misses(ct, new, layer, env, mat, zooms, axis, air_level(ct, ~env), centre)
    for old in cdir.glob("cand_*.png"):
        old.unlink()
    volumes.save_labels(cdir / "candidates.nii.gz", cand, finalv.affine)
    for r in rows:
        r["id"] = f"{case}:{r['id']}"
    (cdir / "candidates.json").write_text(json.dumps(rows, indent=1))
    stats = json.loads((cdir / "stats.json").read_text())
    stats["candidates"] = len(rows)
    (cdir / "stats.json").write_text(json.dumps(stats, indent=1))
    window = meta.get("window") or np.percentile(ct[::4, ::4, ::4], [1, 99.5]).tolist()
    new_c = new == 5
    for j, r in enumerate(rows, start=1):
        render.crop(ct, [(new_c, render.NEW), (cand == j, render.CAND)], axis, zooms, r["c"], window,
                    cdir / f"cand_{j}.png", f"{r['id']}: possible missed crack (yellow), {r['along_mm']} mm along the "
                    f"log, darkness {r['mean_dark']}; red = cracks already labelled")
    return stats


def build_page(cases_root: Path, out: Path, human_crack: Path = HUMAN_CRACK) -> List[dict]:
    from wood_seg.annotation.crack import decisions

    out = Path(out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    docs = decisions.read_docs(human_crack)
    logs = []
    for d in sorted(p for p in Path(cases_root).iterdir() if (p / "crack" / "stats.json").exists()):
        case, cdir = d.name, d / "crack"
        stats = json.loads((cdir / "stats.json").read_text())

        def img(name):
            if not (cdir / name).exists():
                return None
            shutil.copyfile(cdir / name, out / "img" / f"{case}_{name}")
            return f"img/{case}_{name}"

        cands = json.loads((cdir / "candidates.json").read_text())
        revs = json.loads((cdir / "reversals.json").read_text())
        dec = decisions.log_decisions(docs, case, stats["rev"])
        logs.append({
            "case": case, "rev": stats["rev"], "qa": img("qa.png"),
            "before_cm3": round(stats["crack_mm3_before"] / 1e3, 1), "after_cm3": round(stats["crack_mm3_after"] / 1e3, 1),
            "spots": [s for s in (img(f"spot_{j}.png") for j in range(1, 7)) if s],
            "candidates": [dict(c, image=img(f"cand_{j}.png")) for j, c in enumerate(cands, start=1)],
            "reversals": [dict(r, image=img(f"rev_{j}.png") if j <= 4 else None) for j, r in enumerate(revs, start=1)],
            "status": dec["status"], "note": dec["note"]})
    (out / "tasks.js").write_text("window.CRACK = " + json.dumps({"logs": logs}) + ";\n")
    shutil.copyfile(Path(__file__).with_name("crack_page.html"), out / "index.html")
    return logs


def apply_if_ready(case_dir: Path, labels: np.ndarray) -> np.ndarray:
    """The log's crack codes applied to *labels*, but only once `crack-apply` has marked them (crack/status.json):
    a rebuild of the final labels by anyone else leaves the cracks as they were until the review is applied."""
    from wood_seg.annotation import volumes
    from wood_seg.annotation.crack.rules import apply_codes

    cdir = Path(case_dir) / "crack"
    st = cdir / "status.json"
    if not st.exists() or not json.loads(st.read_text()).get("applied") or not (cdir / "codes.nii.gz").exists():
        return labels
    code = volumes.load(cdir / "codes.nii.gz", np.uint8).data
    if code.shape != labels.shape:
        raise ValueError(f"{Path(case_dir).name}: crack codes {code.shape} do not match labels {labels.shape}; "
                         "rerun `annotate crack`")
    return apply_codes(labels, code)


def apply_log(case_dir: Path, human_dir: Path = HUMAN, human_crack: Path = HUMAN_CRACK, rebuild: bool = True) -> str:
    """Apply the redraw of one log: approved, or not reviewed (the proposal, the user's decision of 2026-10-13);
    a flagged log is held (an earlier apply is undone). Rerun it first if the review kept a candidate or rejected the
    reversal, then mark it applied and, with *rebuild*, rebuild the final labels."""
    from wood_seg.annotation.crack import decisions

    case_dir = Path(case_dir)
    case, cdir = case_dir.name, case_dir / "crack"
    if not (cdir / "codes.nii.gz").exists():
        return f"{case}: no crack/ folder; run `annotate crack` first"
    reviewed = rev_of(cdir)
    dec = decisions.log_decisions(decisions.read_docs(human_crack), case, reviewed)
    if dec["status"] == "flagged":
        st = cdir / "status.json"
        undone = st.exists() and bool(json.loads(st.read_text()).get("applied"))
        if undone:                                # applied before the review: the rebuild restores the earlier cracks
            st.unlink()
            if rebuild:
                from wood_seg.annotation.cli import _apply_case

                _apply_case(case_dir, [], [], 0.7)
        return (f"{case}: flagged{': ' + dec['note'] if dec['note'] else ''}; held, "
                f"{'the earlier apply undone' if undone else 'left as it is'}")
    kept = sorted(cid for cid, v in dec["candidates"].items() if v == "keep")
    if kept or dec["reversal"] == "reject":
        log_job(case_dir, human_dir, human_crack)
    status = {"applied": True, "rev": rev_of(cdir), "reviewed_rev": reviewed, "review": dec["status"], "kept": kept,
              "reversal": dec["reversal"], "note": dec["note"]}
    (cdir / "status.json").write_text(json.dumps(status, indent=1))
    if rebuild:
        from wood_seg.annotation.cli import _apply_case

        _apply_case(case_dir, [], [], 0.7)
    return (f"{case}: applied ({dec['status']}, kept {len(kept)} candidates, reversal {dec['reversal']})"
            f"{'' if rebuild else ', final labels not rebuilt'}")
