"""Open a release case with a proposed label change in 3D Slicer, started by ``scripts/slicer_proposal.sh``.

Loads the CT with the release's display window, the release's named ``.seg.nrrd``, and the proposal's change map
(a labelmap: 1 = becomes Wood, 5 = becomes Crack) as a second segmentation, "proposed changes", in colours the release does not use (yellow, pink).
The views are centred on the largest change. Toggle either segmentation in the Data module to compare.
"""
import os

try:
    import slicer  # available only inside 3D Slicer
except ImportError:  # pragma: no cover - lets the file import outside Slicer
    slicer = None

NAMES = {1: ("proposed: becomes Wood", (1.0, 0.92, 0.0)), 5: ("proposed: becomes Crack", (1.0, 0.12, 0.63))}


def compare_proposal(ct_path, seg_path, changes_path, window=None):
    if slicer is None:
        raise RuntimeError("This script must be run inside 3D Slicer.")
    import numpy as np
    import vtk

    ct = slicer.util.loadVolume(ct_path)
    if window:
        disp = ct.GetDisplayNode()
        disp.SetAutoWindowLevel(False)
        disp.SetWindowLevelMinMax(*window)
    seg = slicer.util.loadSegmentation(seg_path)
    seg.SetName("release " + os.path.basename(os.path.dirname(os.path.dirname(seg_path))))
    seg.SetReferenceImageGeometryParameterFromVolumeNode(ct)
    sid = seg.GetSegmentation().GetSegmentIdBySegmentName("Healthy wood")
    if sid:
        seg.GetDisplayNode().SetSegmentVisibility(sid, False)

    lm = slicer.util.loadLabelVolume(changes_path)
    a = slicer.util.arrayFromVolume(lm)                       # k, j, i
    focus = None
    if a.any():
        k = np.nonzero(a.any(axis=(1, 2)))[0]
        zc = int(np.median(k))
        jj, ii = np.nonzero(a[zc])
        ijk = [float(np.median(ii)), float(np.median(jj)), float(zc), 1.0]
        m = vtk.vtkMatrix4x4()
        lm.GetIJKToRASMatrix(m)
        focus = m.MultiplyPoint(ijk)[:3]
    prop = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "proposed changes")
    prop.CreateDefaultDisplayNodes()
    slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(lm, prop)
    prop.SetReferenceImageGeometryParameterFromVolumeNode(ct)
    S = prop.GetSegmentation()
    present = sorted(int(v) for v in np.unique(a) if v)          # segments come in label order
    for i in range(S.GetNumberOfSegments()):
        s = S.GetNthSegment(i)
        try:
            value = int(s.GetLabelValue())
        except AttributeError:                                    # older Slicer: no label value on segments
            value = present[i] if i < len(present) else -1
        name, colour = NAMES.get(value, (s.GetName(), (1.0, 1.0, 1.0)))
        s.SetName(name)
        s.SetColor(*colour)
    k_changed = sorted(int(k) for k in np.nonzero(a.any(axis=(1, 2)))[0])
    slicer.mrmlScene.RemoveNode(lm)

    slicer.util.setSliceViewerLayers(background=ct, fit=True)
    lmgr = slicer.app.layoutManager()
    if focus is not None and lmgr is not None:
        for v in ("Red", "Yellow", "Green"):
            lmgr.sliceWidget(v).sliceLogic().GetSliceNode().JumpSliceByCentering(*focus)
    print(f"Loaded {os.path.basename(ct_path)} + {os.path.basename(seg_path)} + {os.path.basename(changes_path)}; "
          f"centred on {None if focus is None else [round(x, 1) for x in focus]}")
    print("slices (k) with changes:", _runs(k_changed))
    return prop


def _runs(ks):
    """[501, 502, 503, 1278] -> '501-503, 1278'"""
    out, start = [], None
    for i, k in enumerate(ks):
        if start is None:
            start = k
        if i + 1 == len(ks) or ks[i + 1] != k + 1:
            out.append(str(start) if start == k else f"{start}-{k}")
            start = None
    return ", ".join(out)
