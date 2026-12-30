"""Small copies, surface meshes and a defect index of a release's logs, for ``scripts/slicer_all.sh``.

For each log of REL_DIR (``logs/<case>.seg.nrrd``) this writes into OUT_DIR:

- ``<case>.nrrd``: the labels block-reduced to voxels of about STEP_MM. A block takes the class of the defect it
  holds, in the order insect, crack, rot, knot, bark, ignore, wood, so thin cracks and small holes stay visible at
  2 mm (and look thicker than they are).
- ``meshes_v<MESH_VERSION>/<case>_<class id>.vtp``: one smoothed, decimated surface per class (knot, rot, bark, crack,
  insect, and the partial scan at the ends, class 7, cut to the log's outline: the label fills whole slices, air
  included) made from that copy, in RAS millimetres (Slicer's world frame), so the browser loads them in seconds
  instead of building surfaces for every log at start (that took ~5 GB of RAM and minutes for 31 logs).
- ``index/<case>.json``: the log's RAS bounds, the S ranges of the partial scan at its ends (``ends_s``) and its
  largest defect pieces per class (centre, extent, an approximate
  size from the 2 mm blocks) for the browser's "jump to" list.

Run with 3D Slicer's own Python, which has numpy, SimpleITK and VTK:

    ~/.local/share/Slicer/bin/PythonSlicer slicer/overview_cache.py REL_DIR OUT_DIR [--workers N]

Outputs newer than their source are kept, so a second run only fills what is missing (also a class added to
MESH_CLASSES, or a field added to the index, without remaking the rest).
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import SimpleITK as sitk

STEP_MM = 2.0
# rank of each class id in a block (higher wins): 0 bg, 1 wood, 7 ignore, 4 bark, 2 knot, 3 rot, 5 crack, 6 insect
RANK = np.array([0, 1, 4, 5, 3, 6, 7, 2], np.uint8)
CLASS_OF_RANK = np.argsort(RANK).astype(np.uint8)

NAMES = {1: "Healthy wood", 2: "Knot", 3: "Rot", 4: "Bark", 5: "Crack", 6: "Insect damage", 7: "Ignore (partial scan)"}
MESH_CLASSES = (2, 3, 4, 5, 6, 7)
V1_CLASSES = (2, 3, 4, 5, 6)     # what a .done file without a class list holds
MESH_VERSION = 1
# share of triangles removed after smoothing: the bark is a large thin shell shown see-through, so it can be coarse
DECIMATE = {2: 0.6, 3: 0.6, 4: 0.85, 5: 0.6, 6: 0.5, 7: 0.85}
SMOOTH_ITER = 15
DEFECT_CLASSES = (2, 3, 5, 6)
TOP_PER_CLASS = 10
MIN_BLOCKS = 4          # pieces smaller than this many 2 mm blocks are not listed


def reduce(src: Path, dst: Path) -> str:
    img = sitk.ReadImage(str(src))
    a = sitk.GetArrayViewFromImage(img)                      # z, y, x
    sp = img.GetSpacing()                                     # x, y, z
    f = [max(1, int(round(STEP_MM / s))) for s in sp]
    fx, fy, fz = f
    nz, ny, nx = a.shape[0] // fz, a.shape[1] // fy, a.shape[2] // fx
    r = RANK[a[:nz * fz, :ny * fy, :nx * fx]]
    r = r.reshape(nz, fz, ny, fy, nx, fx).max(axis=(1, 3, 5))
    out = sitk.GetImageFromArray(CLASS_OF_RANK[r])
    out.SetSpacing([s * k for s, k in zip(sp, f)])
    out.SetDirection(img.GetDirection())
    out.SetOrigin(img.TransformContinuousIndexToPhysicalPoint([(k - 1) / 2.0 for k in f]))
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part.nrrd")
    sitk.WriteImage(out, str(tmp), True)
    tmp.replace(dst)
    return f"{src.name[:-9]}: {a.shape[::-1]} -> {out.GetSize()} (blocks {f})"


def index_to_ras(img) -> np.ndarray:
    """4x4 matrix from voxel index (i, j, k) to RAS mm. ITK's physical frame is LPS; Slicer's world is RAS."""
    d = np.array(img.GetDirection(), float).reshape(3, 3)
    m = np.eye(4)
    m[:3, :3] = d * np.array(img.GetSpacing(), float)[None, :]
    m[:3, 3] = img.GetOrigin()
    return np.diag([-1.0, -1.0, 1.0, 1.0]) @ m


def ras_bounds(img) -> list:
    """[r0, r1, a0, a1, s0, s1] of the image's voxel centres in RAS."""
    m = index_to_ras(img)
    n = np.array(img.GetSize()) - 1
    corners = np.array([[i, j, k, 1.0] for i in (0, n[0]) for j in (0, n[1]) for k in (0, n[2])])
    p = (m @ corners.T).T[:, :3]
    lo, hi = p.min(0), p.max(0)
    return [float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), float(lo[2]), float(hi[2])]


def scan_ends(img) -> list:
    """[[s_from, s_to], ...] in RAS mm: the runs of slices (along the image's k axis, the log's axis) that hold the
    partial scan (class 7), block edges included, lowest S first."""
    arr = sitk.GetArrayViewFromImage(img)
    m = index_to_ras(img)
    has = np.asarray(arr == 7).any(axis=(1, 2))
    out, k = [], 0
    while k < len(has):
        if not has[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(has) and has[j + 1]:
            j += 1
        s = sorted(float((m @ np.array([0.0, 0.0, kk, 1.0]))[2]) for kk in (k - 0.5, j + 0.5))
        out.append(s)
        k = j + 1
    return sorted(out)


def mesh_mask(arr: np.ndarray, cls: int) -> np.ndarray:
    """Voxels of a class to mesh. The partial scan (7) fills whole slices, air included: keep it inside the log's
    outline (any labelled material along the log), so it shows as caps continuing the log."""
    mask = arr == cls
    if cls == 7:
        mask &= ((arr > 0) & (arr != 7)).any(axis=0)[None]
    return mask


def defect_index(img) -> list:
    """The largest pieces of each defect class in a small copy: class, centre (RAS), extent (mm), approximate cm3.

    Sizes come from the 2 mm blocks, which a thin crack or a pinhole fills whole, so they overstate small and thin
    pieces; the extent along the log is the reliable number for cracks."""
    m = index_to_ras(img)
    sp = np.array(img.GetSpacing(), float)
    arr = sitk.GetArrayViewFromImage(img)
    block_cm3 = float(np.prod(sp)) / 1000.0
    out = []
    for cls in DEFECT_CLASSES:
        cc = sitk.ConnectedComponent(img == cls, True)
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(cc)
        lab_arr = None
        pieces = []
        for lab in stats.GetLabels():
            n = stats.GetNumberOfPixels(lab)
            if n < MIN_BLOCKS:
                continue
            x0, y0, z0, dx, dy, dz = stats.GetBoundingBox(lab)
            # the centroid of a curved piece can lie outside it: jump to the piece's voxel nearest to it instead
            c = np.array(img.TransformPhysicalPointToContinuousIndex(stats.GetCentroid(lab)))
            if lab_arr is None:
                lab_arr = sitk.GetArrayViewFromImage(cc)
            sub = lab_arr[z0:z0 + dz, y0:y0 + dy, x0:x0 + dx] == lab
            zz, yy, xx = np.nonzero(sub)
            pts = np.stack([xx + x0, yy + y0, zz + z0], 1)
            idx = pts[np.argmin(((pts - c[None, :]) ** 2).sum(1))].astype(float)
            pieces.append({
                "class": cls, "name": NAMES[cls], "blocks": int(n),
                "approx_cm3": round(n * block_cm3, 2),
                "centre_ras": [round(float(v), 1) for v in (m @ np.append(idx, 1.0))[:3]],
                "extent_mm": [round(float(e * s), 1) for e, s in zip((dx, dy, dz), sp)],
                "box_idx": [int(x0), int(y0), int(z0), int(dx), int(dy), int(dz)],
            })
        pieces.sort(key=lambda p: -p["blocks"])
        out.extend(pieces[:TOP_PER_CLASS])
    assert arr.shape == tuple(img.GetSize())[::-1]
    return out


def _mesh(arr: np.ndarray, cls: int, matrix: np.ndarray):
    """Smoothed, decimated surface of one class of a small copy, in RAS (a vtkPolyData, or None if absent)."""
    import vtk
    from vtk.util import numpy_support as ns

    mask = mesh_mask(arr, cls)
    if not mask.any():
        return None
    nz, ny, nx = arr.shape
    # a one-voxel empty border closes surfaces at the volume's edge (the scan ends, the image border)
    padded = np.zeros((nz + 2, ny + 2, nx + 2), np.uint8)
    padded[1:-1, 1:-1, 1:-1] = mask
    image = vtk.vtkImageData()
    image.SetDimensions(nx + 2, ny + 2, nz + 2)
    image.SetOrigin(-1.0, -1.0, -1.0)
    image.GetPointData().SetScalars(ns.numpy_to_vtk(padded.ravel(), deep=True))
    fe = vtk.vtkDiscreteFlyingEdges3D()
    fe.SetInputData(image)
    fe.SetValue(0, 1)
    fe.ComputeNormalsOff()
    sm = vtk.vtkWindowedSincPolyDataFilter()
    sm.SetInputConnection(fe.GetOutputPort())
    sm.SetNumberOfIterations(SMOOTH_ITER)
    sm.SetPassBand(0.1)
    sm.NormalizeCoordinatesOn()
    sm.BoundarySmoothingOff()
    sm.NonManifoldSmoothingOn()
    last = sm
    if DECIMATE.get(cls, 0) > 0:
        dec = vtk.vtkQuadricDecimation()
        dec.SetInputConnection(sm.GetOutputPort())
        dec.SetTargetReduction(DECIMATE[cls])
        last = dec
    t = vtk.vtkTransform()
    t.SetMatrix(matrix.ravel().tolist())
    tf = vtk.vtkTransformPolyDataFilter()
    tf.SetInputConnection(last.GetOutputPort())
    tf.SetTransform(t)
    nm = vtk.vtkPolyDataNormals()                   # after the transform: the LPS->RAS flip reverses orientation
    nm.SetInputConnection(tf.GetOutputPort())
    nm.SplittingOff()
    nm.ConsistencyOn()
    nm.Update()
    return nm.GetOutput()


def mesh_and_index(small: Path, out_dir: Path) -> str:
    """Meshes and defect index of one small copy (skipped when newer than it)."""
    import vtk

    case = small.name[: -len(".nrrd")]
    mdir = out_dir / f"meshes_v{MESH_VERSION}"
    idir = out_dir / "index"
    done = mdir / f"{case}.done"
    ipath = idir / f"{case}.json"
    fresh = done.exists() and ipath.exists() and min(done.stat().st_mtime, ipath.stat().st_mtime) >= small.stat().st_mtime
    made = json.loads(done.read_text()) if fresh else {}
    todo = [c for c in MESH_CLASSES if c not in made.get("classes", V1_CLASSES)] if fresh else list(MESH_CLASSES)
    index_ok = fresh and "ends_s" in json.loads(ipath.read_text())
    if not todo and index_ok:
        return ""
    img = sitk.ReadImage(str(small))
    arr = sitk.GetArrayFromImage(img)
    m = index_to_ras(img)
    mdir.mkdir(parents=True, exist_ok=True)
    idir.mkdir(parents=True, exist_ok=True)
    tris = {int(c): n for c, n in made.get("triangles", {}).items() if int(c) not in todo}
    for cls in todo:
        dst = mdir / f"{case}_{cls}.vtp"
        poly = _mesh(arr, cls, m)
        if poly is None or poly.GetNumberOfCells() == 0:
            dst.unlink(missing_ok=True)
            continue
        part = dst.with_name(dst.name + ".part")
        w = vtk.vtkXMLPolyDataWriter()
        w.SetFileName(str(part))
        w.SetInputData(poly)
        w.SetDataModeToBinary()
        w.SetCompressorTypeToZLib()
        w.Write()
        part.replace(dst)
        tris[cls] = poly.GetNumberOfCells()
    counts = {int(c): int((arr == c).sum()) for c in range(8)}
    info = {"case": case, "bounds_ras": ras_bounds(img), "spacing_mm": list(img.GetSpacing()),
            "blocks": counts, "ends_s": scan_ends(img), "defects": defect_index(img)}
    tmp = ipath.with_name(ipath.name + ".part")
    tmp.write_text(json.dumps(info, indent=1))
    tmp.replace(ipath)
    done.write_text(json.dumps({"classes": list(MESH_CLASSES), "triangles": tris}))
    return (f"{case}: meshes of classes {todo} ({sum(tris.values()):,} triangles in all), "
            f"{len(info['defects'])} pieces listed, partial scan at S {info['ends_s']}")


def main(argv) -> None:
    workers = 4
    if "--workers" in argv:
        i = argv.index("--workers")
        workers = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    rel_dir, out_dir = Path(argv[0]), Path(argv[1])
    logs = sorted(Path(rel_dir, "logs").glob("*.seg.nrrd"))
    if not logs:
        sys.exit(f"no logs/*.seg.nrrd under {rel_dir}")
    smalls = []
    for i, src in enumerate(logs, 1):
        dst = out_dir / (src.name[:-len(".seg.nrrd")] + ".nrrd")
        if not (dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime):
            print(f"[{i}/{len(logs)}] {reduce(src, dst)}", flush=True)   # one at a time: a full log is ~0.5 GB
        smalls.append(dst)
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for msg in pool.map(mesh_and_index, smalls, [out_dir] * len(smalls)):
            if msg:
                print(msg, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
