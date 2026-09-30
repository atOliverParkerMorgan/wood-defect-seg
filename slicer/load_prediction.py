"""Load a predicted case into 3D Slicer for correction — run in Slicer's Python console.

    # In Slicer:  View > Python Console, then:
    exec(open(r"C:\\Users\\olive\\vscode\\wood-defect-seg\\slicer\\load_prediction.py").read())
    load_case(r"C:\\path\\to\\predictions", "DUB_7")

``load_case`` opens the CT volume plus the named/coloured ``.seg.nrrd`` segmentation in the
Segment Editor. After correcting, export a training-ready labelmap with::

    export_correction(r"C:\\path\\to\\data\\raw\\labels\\DUB_7.nii.gz")

then run ``wood-seg prepare`` and retrain.
"""
import os

try:
    import slicer  # available only inside 3D Slicer
except ImportError:  # pragma: no cover - lets the file import outside Slicer
    slicer = None


def load_pair(ct_path, seg_path):
    if slicer is None:
        raise RuntimeError("This script must be run inside 3D Slicer's Python console.")
    slicer.util.loadVolume(ct_path)
    slicer.util.loadSegmentation(seg_path)
    print(f"Loaded CT: {ct_path}\nLoaded segmentation: {seg_path}")


def load_case(predictions_dir, case_id):
    ct = os.path.join(predictions_dir, "_input", f"{case_id}_0000.nii.gz")
    seg = os.path.join(predictions_dir, f"{case_id}.seg.nrrd")
    if not os.path.exists(seg):  # fallback path written by to_slicer()
        seg = os.path.join(predictions_dir, f"{case_id}.nii.gz")
    if not os.path.exists(ct):
        raise FileNotFoundError(f"CT not found: {ct}")
    if not os.path.exists(seg):
        raise FileNotFoundError(f"Segmentation not found next to {case_id} in {predictions_dir}")
    load_pair(ct, seg)


def load_annotated(folder, case_id=None):
    """Open a log fetched with ``scripts/annotation_sync.sh pull-slicer <case>``.

    Loads the CT, the pipeline's final segmentation, and the voter-agreement map as a red
    overlay shown only where the models disagreed, which is where corrections are most likely.
    """
    if slicer is None:
        raise RuntimeError("This script must be run inside 3D Slicer's Python console.")
    case_id = case_id or os.path.basename(os.path.normpath(folder))
    ct = slicer.util.loadVolume(os.path.join(folder, f"{case_id}_0000.nii.gz"))
    slicer.util.loadSegmentation(os.path.join(folder, f"{case_id}.seg.nrrd"))
    agreement = os.path.join(folder, "agreement.nii.gz")
    if os.path.exists(agreement):
        agr = slicer.util.loadVolume(agreement)
        disp = agr.GetDisplayNode()
        disp.SetAndObserveColorNodeID("vtkMRMLColorTableNodeRed")
        disp.SetAutoWindowLevel(False)
        disp.SetWindowLevelMinMax(0, 100)
        disp.SetApplyThreshold(True)
        disp.SetLowerThreshold(0)
        disp.SetUpperThreshold(99)  # full agreement (100) stays transparent
        slicer.util.setSliceViewerLayers(background=ct, foreground=agr, foregroundOpacity=0.4)
    print(f"Loaded {case_id}: CT, final segmentation, red overlay where voters disagree.")


def export_correction(out_path, segmentation_node=None, reference_volume_node=None):
    """Export the (corrected) segmentation to a labelmap NIfTI, preserving label values."""
    if slicer is None:
        raise RuntimeError("This script must be run inside 3D Slicer's Python console.")
    seg = segmentation_node or slicer.util.getNodesByClass("vtkMRMLSegmentationNode")[0]
    ref = reference_volume_node or slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode")[0]
    labelmap = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode")
    slicer.modules.segmentations.logic().ExportVisibleSegmentsToLabelmapNode(seg, labelmap, ref)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    slicer.util.saveNode(labelmap, out_path)
    print(f"Exported corrected labelmap -> {out_path}")
