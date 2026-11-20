"""Step 5 QA of one log's final labels (or one gold part with `gold <index>`).

python qa_log.py log <index> | gold <index>   -> ~/final_run/qa/<name>.qa.json and ~/final_run/overview/<name>.png
Checks: label values 0-7; shape and affine equal to the CT; seg.nrrd equals the NIfTI; every human component decision
(data/annotation/human/*.json, keys <log>|<cls>|<k> on the stored voters) and what it became; the knot gate; bark
approved; per-class volumes against the backup taken before the final run.
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

from wood_seg import config  # noqa: E402
from wood_seg.annotation import volumes  # noqa: E402
from wood_seg.annotation.bark.pipeline import slice_of  # noqa: E402
from wood_seg.inference.slicer import from_slicer  # noqa: E402

HOME = Path(os.environ.get("FINAL_RUN_HOME", str(Path.home() / "final_run")))   # ~/review_fix for the 2026-10-19 run
COL = np.array([(0, 0, 0), (0.2, 0.8, 0.2), (0.95, 0.6, 0.1), (0.6, 0.2, 0.85), (0.6, 0.4, 0.2), (1, 0, 0),
                (0, 0.5, 1), (0.5, 0.5, 0.5)])


def overview(ct, lab, axis, name, out, valid=None):
    n = lab.shape[axis]
    inpl = [i for i in range(3) if i != axis]
    zc = (valid[0] + valid[1]) // 2 if valid else n // 2
    m = np.asarray(slice_of(lab, axis, zc))
    rc = np.argwhere((m > 0) & (m != 7))
    r0, c0 = (int(x) for x in rc.mean(axis=0)) if rc.size else (m.shape[0] // 2, m.shape[1] // 2)
    planes = [("cross-section z=%d" % zc, np.asarray(slice_of(ct, axis, zc)), m)]
    for ax_fix, pos in ((inpl[0], r0), (inpl[1], c0)):
        idx = [slice(None)] * 3
        idx[ax_fix] = pos
        c2, l2 = np.asarray(ct[tuple(idx)]), np.asarray(lab[tuple(idx)])
        if c2.shape[0] != n and c2.shape[1] == n:
            pass
        elif c2.shape[0] == n:
            c2, l2 = c2.T, l2.T
        planes.append((f"along the log, axis {ax_fix} = {pos}", c2, l2))
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 2.2])
    axs = [fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])]
    for a, (title, c, l) in zip(axs, planes):
        g = np.clip((c.astype(np.float32) + 1024) / 1424, 0, 1)
        rgb = np.stack([g, g, g], -1)
        msk = l > 0
        rgb[msk] = 0.55 * rgb[msk] + 0.45 * COL[np.minimum(l[msk], 7)]
        a.imshow(rgb, aspect="auto" if a is not axs[0] else "equal", interpolation="nearest")
        a.set_title(title, fontsize=9)
        a.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[i]) for i in range(1, 8)]
    fig.legend(handles, list(config.CLASS_NAMES[1:]) + ["Ignore"], loc="lower center", ncol=7, fontsize=9)
    fig.suptitle(f"{name}: final labels", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=60)
    plt.close(fig)


def human_check(case_dir: Path, case: str, final: np.ndarray) -> dict:
    from wood_seg.annotation.apply import _written
    from wood_seg.annotation.cli import _human_files
    from wood_seg.annotation.components import bbox_slices, label_class

    meta = json.loads((case_dir / "meta.json").read_text())
    human = {}
    for p in _human_files([], case_dir):
        human.update(json.loads(p.read_text()).get("decisions", {}))
    mine = {k: v for k, v in human.items() if k.startswith(case + "|")}
    if not mine:
        return {"n": 0}
    recs = {r["id"]: r for r in json.loads((case_dir / "components.json").read_text())}
    voters = [volumes.load(p, np.uint8).data for p in meta["voters"]]
    by_cls = {}
    rows, tally = [], Counter()
    for cid, dec in sorted(mine.items()):
        r = recs.get(cid)
        if r is None or dec.get("decision") not in ("keep", "delete", "relabel"):
            tally["no_component_or_unknown"] += 1
            continue
        c = int(r["cls"])
        if c not in by_cls:
            by_cls[c] = label_class(voters, c)[:2]
        votes, lab = by_cls[c]
        sl = bbox_slices(r)
        comp = lab[sl] == r["k"]
        got = final[sl][comp]
        if dec["decision"] == "delete":
            frac = float((got == c).mean()) if got.size else 0.0
            ok = frac <= 0.5
            target = f"not {c}"
        else:
            want = c if dec["decision"] == "keep" else int(dec.get("cls"))
            w = _written(comp, votes[sl], len(voters))
            gw = final[sl][w]
            frac = float((gw == want).mean()) if gw.size else 0.0
            ok = frac >= 0.5
            target = str(want)
        became = Counter(int(x) for x in got.tolist())
        tally[(dec["decision"], ok)] += 1
        if not ok:
            rows.append({"id": cid, "decision": dec["decision"], "target": target, "frac": round(frac, 3),
                         "voxels": int(comp.sum()), "became": dict(became.most_common(4))})
    return {"n": len(mine), "tally": {f"{k[0]}:{'ok' if k[1] else 'not'}" if isinstance(k, tuple) else k: v
                                      for k, v in tally.items()}, "not_reflected": rows}


def main():
    kind, i = sys.argv[1], int(sys.argv[2])
    if kind == "log":
        root = Path("data/annotation/cases")
        case = sorted(d.name for d in root.iterdir() if (d / "meta.json").exists())[i]
        d = root / case
        meta = json.loads((d / "meta.json").read_text())
        ct_path, lab_path, seg_path = Path(meta["ct"]), d / "final" / f"{case}.nii.gz", d / "final" / f"{case}.seg.nrrd"
        name = case
    else:
        from wood_seg.annotation.final_gold import FINAL, IMAGES, parts

        FINAL = Path(os.environ.get("GOLD_FINAL", str(FINAL)))
        case = parts()[i]
        name = case
        ct_path, lab_path, seg_path = IMAGES / f"{case}_0000.nii.gz", FINAL / f"{case}.nii.gz", None
    ct_img, lab_img = nib.load(str(ct_path)), nib.load(str(lab_path))
    lab = np.asarray(lab_img.dataobj).astype(np.uint8)
    doc = {"name": name, "values": sorted(int(x) for x in np.unique(lab)),
           "shape_ok": tuple(lab_img.shape) == tuple(ct_img.shape[:3]),
           "affine_ok": bool(np.allclose(lab_img.affine, ct_img.affine, atol=1e-4)),
           "dtype": str(lab_img.get_data_dtype())}
    doc["values_ok"] = set(doc["values"]) <= set(range(8))
    if seg_path is not None:
        back, aff = from_slicer(seg_path)
        doc["seg_nrrd_equal"] = bool(back.shape == lab.shape and np.array_equal(back, lab))
        doc["seg_nrrd_affine_ok"] = bool(np.allclose(aff, lab_img.affine, atol=1e-3))
    zooms = tuple(float(z) for z in lab_img.header.get_zooms()[:3])
    vox = float(np.prod(zooms))
    cnt = np.bincount(lab.ravel(), minlength=8)
    doc["volume_cm3"] = {str(c): round(float(cnt[c]) * vox / 1e3, 3) for c in range(8)}
    axis = volumes.infer_log_axis(lab.shape, zooms)
    valid = None
    if kind == "log":
        bk = HOME / "final_before" / f"{case}.nii.gz"
        if bk.exists():
            b = np.asarray(nib.load(str(bk)).dataobj).astype(np.uint8)
            cb = np.bincount(b.ravel(), minlength=8)
            doc["volume_before_cm3"] = {str(c): round(float(cb[c]) * vox / 1e3, 3) for c in range(8)}
            doc["changed_voxels"] = int((b != lab).sum())
            del b
        doc["human"] = human_check(d, case, lab)
        ka = d / "knot" / "applied.json"
        doc["knot_applied"] = ka.exists()
        bs = d / "bark" / "status.json"
        doc["bark_approved"] = bool(json.loads(bs.read_text()).get("approved")) if bs.exists() else None
        cs = d / "crack" / "status.json"
        doc["crack_applied"] = bool(json.loads(cs.read_text()).get("applied")) if cs.exists() else False
        rs = d / "rot" / "status.json"
        doc["rot_status"] = json.loads(rs.read_text()) if rs.exists() else None
        bgj = d / "background.json"
        doc["background"] = json.loads(bgj.read_text()) if bgj.exists() else None
        doc["meta_wood"], doc["meta_wood_consensus"] = meta.get("wood"), meta.get("wood_consensus")
        from wood_seg.annotation import scan_range

        rng = scan_range.load_doc(d)
        valid = scan_range.effective_range(rng, case) if rng else None
    if kind == "gold":
        from wood_seg.annotation.crack.rules import CODE_INSECT
        from wood_seg.annotation.final_gold import GOLD_CRACK, GOLD_V2

        GOLD_CRACK = Path(os.environ.get("GOLD_CRACK", str(GOLD_CRACK)))

        v2 = np.asarray(nib.load(str(GOLD_V2 / f"{case}.nii.gz")).dataobj).astype(np.uint8)
        code = np.asarray(nib.load(str(GOLD_CRACK / case / "crack" / "codes.nii.gz")).dataobj).astype(np.uint8)
        ib, ia = v2 == 6, lab == 6
        doc["insect"] = {"v2": int(ib.sum()), "final": int(ia.sum()), "lost": int((ib & ~ia).sum()),
                         "added": int((ia & ~ib).sum()),
                         "added_not_crack_insect_code": int((ia & ~ib & (code != CODE_INSECT)).sum())}
        prev_dir = os.environ.get("GOLD_PREV")       # the previous final gold: insect added over its Background is the void step
        if prev_dir:
            prev = np.asarray(nib.load(str(Path(prev_dir) / f"{case}.nii.gz")).dataobj).astype(np.uint8)
            doc["insect"]["added_not_explained"] = int((ia & ~ib & (code != CODE_INSECT) & (prev != 0)).sum())
            doc["changed_vs_prev"] = int((prev != lab).sum())
            del prev
        cv = np.bincount(v2.ravel(), minlength=8)
        doc["volume_before_cm3"] = {str(c): round(float(cv[c]) * vox / 1e3, 3) for c in range(8)}
        doc["changed_voxels"] = int((v2 != lab).sum())
        del v2, code
    ct = np.asarray(ct_img.dataobj)
    overview(ct, lab, axis, name, HOME / "overview" / f"{name}.png", valid)
    (HOME / "qa").mkdir(parents=True, exist_ok=True)
    (HOME / "qa" / f"{name}.qa.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc[k] for k in doc if k not in ("human",)})[:600])
    if "human" in doc:
        print("human:", json.dumps(doc["human"])[:600])


if __name__ == "__main__":
    main()
