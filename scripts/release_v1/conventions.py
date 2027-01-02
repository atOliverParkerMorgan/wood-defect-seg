"""Dataset v1.0, item 2: the per-log conventions as a table and as a mask (docs/NEXT_PHASE.md, 0.1).

Some labels follow a ruling made for one log, not a rule for all of them (configs/rulings/*.json): the inner bark is
included on the logs the author drew it on (bark.json deeper_mm), the thin air seam between attached bark and the wood
is Insect damage or Crack on the logs the author drew it on (seam.json) and air elsewhere. A model cannot learn which
log follows which convention from the CT, so v1.0 ships both conventions explicitly:

  conventions.csv                 one row per log: the rulings that apply to it and how many drawings it has
  convention_masks/<log>.nii.gz   uint8, bit 1: the inner-bark band (bark voxels within the log's deeper_mm of the
                                  log's non-bark material, in the cross-section), bit 2: the seam (voxels of the seam
                                  class lying in the seam geometry of annotation/seam.py with that class read as air).
                                  `wood-seg bench-eval --ignore-dir convention_masks` scores without them.

    python conventions.py mask CASE LABELS OUT_DIR        # one log (cluster job: needs the release's labels)
    python conventions.py table OUT.csv [STATS_DIR]       # the table; STATS_DIR holds the mask step's <log>.json
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RULINGS = REPO / "configs" / "rulings"
PINS = Path(os.environ.get("PINS_DIR", "data/annotation/human_review2"))   # cwd: the data repo
FAMILY = {**{c: "bright bark over dried sapwood" for c in ("DUB_14", "DUB_16", "DUB_18", "DUB_22", "DUB_40")},
          **{c: "dried sapwood band" for c in ("DUB_17", "DUB_23", "DUB_36")},
          **{c: "bright stripe under the bark" for c in ("DUB_2", "DUB_29", "DUB_35", "DUB_39")}}
INNER, SEAM = 1, 2
MATERIAL = (1, 2, 3, 5, 6)              # the log's non-bark material: wood, knot, rot, crack, insect


def rulings() -> dict:
    return {n: json.loads((RULINGS / f"{n}.json").read_text()) for n in ("bark", "seam", "knot", "rot_zone", "voids")}


def mask(case: str, labels_path: Path, out_dir: Path) -> dict:
    from scipy import ndimage as ndi

    from wood_seg.annotation import seam, volumes
    from wood_seg.annotation.bark.pipeline import slice_of

    r = rulings()
    vol = volumes.load(labels_path, np.uint8)
    L, zooms = vol.data, tuple(float(z) for z in vol.zooms)
    axis = volumes.infer_log_axis(L.shape, zooms)
    sp = np.array([z for k, z in enumerate(zooms) if k != axis])
    out = np.zeros(L.shape, np.uint8)
    deeper = float(r["bark"]["logs"].get(case, {}).get("deeper_mm", 0.0))
    if deeper > 0:
        for z in range(L.shape[axis]):
            s = np.asarray(slice_of(L, axis, z))
            bark = s == 4
            mat = np.isin(s, MATERIAL)
            if not (bark.any() and mat.any()):
                continue
            band = bark & (ndi.distance_transform_edt(~mat, sampling=sp) <= deeper)
            if band.any():
                idx = [slice(None)] * 3
                idx[axis] = z
                o = out[tuple(idx)]
                o[band] |= INNER
    seam_cls = seam.read_ruling(case)
    if seam_cls is not None:
        air = L.copy()
        air[air == seam_cls] = 0
        m = seam.mask(air, zooms, axis) & (L == seam_cls)
        del air
        out[m] |= SEAM
    out_dir.mkdir(parents=True, exist_ok=True)
    volumes.save_labels(out_dir / f"{case}.nii.gz", out, vol.affine)
    cm3 = float(np.prod(zooms)) / 1e3
    stats = {"case": case, "deeper_mm": deeper, "seam_class": seam_cls,
             "inner_bark_band_cm3": round(float(((out & INNER) > 0).sum()) * cm3, 3),
             "seam_cm3": round(float(((out & SEAM) > 0).sum()) * cm3, 3),
             "bark_cm3": round(float((L == 4).sum()) * cm3, 3)}
    (out_dir / f"{case}.json").write_text(json.dumps(stats))
    return stats


def _pins(name: str) -> dict:
    p = PINS / name
    if not p.exists():
        return {}
    doc = json.loads(p.read_text())
    out: dict = {}
    gone = {q.stem for q in (PINS / "deleted").glob("*.json")}
    for pin in doc.get("pins", doc if isinstance(doc, list) else []):
        if pin["id"] in gone or pin.get("target", "") is None:       # taken back, or a note that names no class
            continue
        out[pin["case"]] = out.get(pin["case"], 0) + 1
    return out


def table(out_csv: Path, stats_dir: Path = None, cases=None) -> list:
    r = rulings()
    author = _pins("pins_2026-12-02.json")
    claude = _pins("pins_claude_2026-11-20.json")
    cases = cases or sorted(set(author) | set(claude) | set(r["bark"]["logs"]) | set(FAMILY) |
                            {c for c in r["seam"]["logs"]},
                            key=lambda c: int(c.split("_")[1]))
    rows = []
    for c in cases:
        b = r["bark"]["logs"].get(c, {})
        k = r["knot"]["logs"].get(c, {})
        bark_rule = "learned from the author's drawings" if b.get("learn") else (
            "stripe: bark ends halfway up the bright stripe" if b.get("stripe") else "default (first grey step)")
        row = {"log": c, "family": FAMILY.get(c, "ordinary"), "bark_rule": bark_rule,
               "inner_bark_offset_mm": b.get("deeper_mm", 0.0),
               "seam_class": r["seam"]["logs"].get(c, {}).get("class", "Background (air)"),
               "knot_stripe_zone": "12/14/14 mm" if k.get("params") else "",
               "rot_zone_ruling": "yes" if c in r["rot_zone"]["logs"] else "",
               "void_rulings": len(r["voids"]["rulings"].get(c, [])),
               "author_pins": author.get(c, 0), "claude_pins": claude.get(c, 0)}
        if stats_dir is not None and (Path(stats_dir) / f"{c}.json").exists():
            s = json.loads((Path(stats_dir) / f"{c}.json").read_text())
            row.update(mask_inner_bark_cm3=s["inner_bark_band_cm3"], mask_seam_cm3=s["seam_cm3"], bark_cm3=s["bark_cm3"])
        rows.append(row)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return rows


def notes(rows: list) -> dict:
    """One line per log for the audit page: the conventions that differ from the default."""
    out = {}
    for r in rows:
        bits = []
        if float(r.get("inner_bark_offset_mm") or 0) > 0:
            bits.append(f"inner bark included ({float(r['inner_bark_offset_mm']):g} mm deeper line)")
        if r.get("seam_class") and not str(r["seam_class"]).startswith("Background"):
            bits.append(f"bark/wood seam = {r['seam_class'].replace('Insect damage', 'Insect gallery')}")
        if r.get("bark_rule", "").startswith("stripe"):
            bits.append("bright stripe under the bark is wood")
        if r.get("bark_rule", "").startswith("learned"):
            bits.append("bark only on the loose plates (partly debarked)")
        if r.get("rot_zone_ruling"):
            bits.append("fissure networks in decayed heartwood are rot")
        if r.get("family") and r["family"] != "ordinary" and not r["family"].startswith("bright stripe"):
            bits.append(f"{r['family']} (the band is wood)")
        out[r["log"]] = "; ".join(bits)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "mask":
        print(json.dumps(mask(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))), flush=True)
    elif sys.argv[1] == "table":
        # python conventions.py table OUT.csv [STATS_DIR] [LOGS_DIR]: LOGS_DIR's <log>.nii.gz name the logs
        logs_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else None
        cases = sorted((p.name[:-7] for p in logs_dir.glob("*.nii.gz")), key=lambda c: int(c.split("_")[1])) if logs_dir else None
        rows = table(Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "-" else None, cases)
        Path(sys.argv[2]).with_suffix(".notes.json").write_text(json.dumps(notes(rows), indent=1))
        print(f"{len(rows)} logs -> {sys.argv[2]}")
    else:
        raise SystemExit(__doc__)
