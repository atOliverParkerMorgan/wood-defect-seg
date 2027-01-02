"""Dataset v1.0, item 4: acquisition metadata and log geometry per log (docs/NEXT_PHASE.md, 0.3).

    python metadata.py dicom OUT.csv ZIP...          # one DICOM header per series in each scan's zip (no pixel data)
    python metadata.py geometry OUT.csv LABELS...    # length, diameter and spacing from each log's label volume
    python metadata.py geometry OUT.csv --axis 2 LABELS...    # test parts: the log runs along the third axis, which is
                                                              # not always their longest side

Only technical fields are written (scanner, protocol, tube settings, kernel, spacing, dates). Fields that could name a
person (patient, operator, physician, institution address) are never read into the output: the scans are logs, but a
medical scanner fills those tags anyway.
"""
from __future__ import annotations

import csv
import io
import sys
import zipfile
from pathlib import Path

FIELDS = ["Manufacturer", "ManufacturerModelName", "SoftwareVersions", "ProtocolName", "SeriesDescription",
          "ConvolutionKernel", "KVP", "XRayTubeCurrent", "Exposure", "ExposureTime", "CTDIvol", "SliceThickness",
          "SpacingBetweenSlices", "PixelSpacing", "ReconstructionDiameter", "Rows", "Columns", "RescaleSlope",
          "RescaleIntercept", "FilterType", "FocalSpots", "SingleCollimationWidth", "TotalCollimationWidth",
          "SpiralPitchFactor", "AcquisitionDate", "StudyDate"]


def _value(ds, name):
    v = getattr(ds, name, None)
    if v is None:
        return ""
    if isinstance(v, (list, tuple)) or v.__class__.__name__ == "MultiValue":
        return "x".join(str(x) for x in v)
    return str(v)


def dicom(out_csv: Path, zips) -> list:
    import pydicom

    rows = []
    for z in zips:
        z = Path(z)
        if not zipfile.is_zipfile(z):
            rows.append({"log": z.stem, "series": "", "files": 0, "error": "not a readable zip (truncated?)"})
            print(f"{z.stem}: unreadable zip", flush=True)
            continue
        with zipfile.ZipFile(z) as zf:
            series: dict = {}
            for info in zf.infolist():
                if info.is_dir():
                    continue
                series.setdefault(str(Path(info.filename).parent), []).append(info)
            for name, files in sorted(series.items()):
                ds = pydicom.dcmread(io.BytesIO(zf.read(files[0])), stop_before_pixels=True, force=True)
                rows.append({"log": z.stem, "series": Path(name).name, "files": len(files),
                             **{f: _value(ds, f) for f in FIELDS}})
        print(f"{z.stem}: {len(series)} series", flush=True)
    _write(out_csv, rows)
    return rows


def geometry(out_csv: Path, labels, axis: int | None = None) -> list:
    import nibabel as nib
    import numpy as np

    rows = []
    for p in labels:
        p = Path(p)
        img = nib.load(str(p))
        zooms = [float(z) for z in img.header.get_zooms()[:3]]
        L = np.asarray(img.dataobj, np.uint8)
        ax = int(np.argmax([L.shape[i] * zooms[i] for i in range(3)])) if axis is None else axis
        mat = (L >= 1) & (L <= 6)
        other = tuple(k for k in range(3) if k != ax)
        area = mat.sum(axis=other) * zooms[other[0]] * zooms[other[1]]          # mm2 per slice
        valid = ~(L == 7).any(axis=other)
        a = area[valid & (area > 0)]
        diam = 2 * np.sqrt(a / np.pi) if a.size else np.array([np.nan])
        rows.append({"log": p.name.split(".")[0], "shape": "x".join(map(str, L.shape)),
                     "spacing_mm": "x".join(f"{z:.3f}" for z in zooms), "log_axis": ax,
                     "length_m": round(L.shape[ax] * zooms[ax] / 1000, 3),
                     "scored_length_m": round(int(valid.sum()) * zooms[ax] / 1000, 3),
                     "diameter_median_mm": round(float(np.median(diam)), 1),
                     "diameter_min_mm": round(float(np.min(diam)), 1), "diameter_max_mm": round(float(np.max(diam)), 1),
                     "material_litres": round(float(mat.sum()) * float(np.prod(zooms)) / 1e6, 2)})
        print(rows[-1], flush=True)
    _write(out_csv, rows)
    return rows


def _write(out_csv: Path, rows: list) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    mode, out, *paths = sys.argv[1:]
    if mode == "dicom":
        dicom(Path(out), paths)
    else:
        ax = int(paths[1]) if paths[0] == "--axis" else None
        geometry(Path(out), paths[2:] if paths[0] == "--axis" else paths, ax)
