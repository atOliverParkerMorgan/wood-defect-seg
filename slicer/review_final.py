"""Open one case of the final-label release in 3D Slicer — started by ``scripts/slicer_review.sh``.

    scripts/slicer_review.sh DUB_13        # a log (CT fetched from the cluster once, then cached)
    scripts/slicer_review.sh dub_11_part0  # a gold part (CT already in data/raw/images)

Loads the CT with the release's display window and the named, coloured ``.seg.nrrd`` on top.
"""
import os

try:
    import slicer  # available only inside 3D Slicer
except ImportError:  # pragma: no cover - lets the file import outside Slicer
    slicer = None


def review_final(ct_path, seg_path, window=None):
    if slicer is None:
        raise RuntimeError("This script must be run inside 3D Slicer.")
    ct = slicer.util.loadVolume(ct_path)
    if window:
        disp = ct.GetDisplayNode()
        disp.SetAutoWindowLevel(False)
        disp.SetWindowLevelMinMax(*window)
    seg = slicer.util.loadSegmentation(seg_path)
    seg.SetReferenceImageGeometryParameterFromVolumeNode(ct)
    # healthy wood fills the whole log and hides the CT; toggle it back in the Data module
    sid = seg.GetSegmentation().GetSegmentIdBySegmentName("Healthy wood")
    if sid:
        seg.GetDisplayNode().SetSegmentVisibility(sid, False)
    slicer.util.setSliceViewerLayers(background=ct, fit=True)
    print(f"Loaded {os.path.basename(ct_path)} + {os.path.basename(seg_path)}")
