"""A Segment Editor tool for the label editor (slicer/edit_labels.py): click a piece, it takes the chosen class whole.

A piece is the connected voxels of one class around the click (26-connected in 3D; with "this slice only", the
8-connected piece in the clicked slice view's plane). Background and painted air count as one class. A piece larger
than the limit is left alone (a click on healthy wood or on the air round the log would relabel the whole volume).
The change goes through the Segment Editor like a brush stroke, so Undo, "Change only" and the grey range apply to it.

Slicer imports this file as a module named after its folder (``wood_effects``), which is why it is not in
``slicer/`` itself: a module named ``slicer`` would hide Slicer's own.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import qt
import slicer
import vtk
import vtk.util.numpy_support as ns
from SegmentEditorEffects import AbstractScriptedSegmentEditorEffect

NAME = "Relabel piece"
MAX_CM3 = 50.0


def store_module():
    """wood_seg.annotation.slicer_edits, loaded from the repo by its path (Slicer's Python has no wood_seg)."""
    mod = sys.modules.get("wood_slicer_edits")
    if mod is None:
        path = Path(__file__).resolve().parents[2] / "src" / "wood_seg" / "annotation" / "slicer_edits.py"
        spec = importlib.util.spec_from_file_location("wood_slicer_edits", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["wood_slicer_edits"] = mod
        spec.loader.exec_module(mod)
    return mod


def say(text):
    browser = getattr(slicer.modules, "woodBrowser", None)
    if browser is not None:
        browser._say(text)
    else:
        print(text)
    slicer.util.showStatusMessage(text, 8000)


class RelabelPieceEffect(AbstractScriptedSegmentEditorEffect):
    def __init__(self, scriptedEffect):
        scriptedEffect.name = NAME
        scriptedEffect.perSegment = True
        AbstractScriptedSegmentEditorEffect.__init__(self, scriptedEffect)

    def clone(self):
        import qSlicerSegmentationsEditorEffectsPythonQt as effects
        e = effects.qSlicerSegmentEditorScriptedEffect(None)
        e.setPythonSource(__file__.replace("\\", "/"))
        return e

    def icon(self):
        icon = Path(slicer.app.slicerHome) / "lib" / f"Slicer-{slicer.app.majorVersion}.{slicer.app.minorVersion}" / \
            "qt-scripted-modules" / "SegmentEditorEffects" / "Resources" / "Icons" / "Islands.png"
        return qt.QIcon(str(icon)) if icon.exists() else qt.QIcon()

    def helpText(self):
        return ("<html>Click a piece: all of it takes the chosen class (key C).<p><ul style=\"margin: 0\">"
                "<li>A crack that is insect damage: choose Insect damage (6), click the crack."
                "<li>A knot speck that is wood: choose Healthy wood (1), click the speck."
                "<li><b>This slice only</b>: only the part in the clicked view's plane."
                "<li>Pieces larger than the limit are left alone: use Paint for those."
                "<li>Ctrl+Z undoes it.</ul>")

    def setupOptionsFrame(self):
        self.whole = qt.QRadioButton("whole piece (3D)")
        self.whole.toolTip = "The connected piece of the clicked class, along the log too"
        self.slice = qt.QRadioButton("this slice only")
        self.slice.toolTip = "Only the part of the piece in the plane of the view you click in"
        row = qt.QHBoxLayout()
        row.addWidget(self.whole)
        row.addWidget(self.slice)
        self.scriptedEffect.addOptionsWidget(row)
        self.limit = qt.QDoubleSpinBox()
        self.limit.minimum, self.limit.maximum = 0.1, 2000.0
        self.limit.decimals = 1
        self.limit.suffix = " cm³"
        self.limit.toolTip = "Larger pieces are left alone (healthy wood and the air round the log are one huge piece)"
        self.scriptedEffect.addLabeledOptionsWidget("Up to:", self.limit)
        for w in (self.whole, self.slice):
            w.connect("toggled(bool)", self.updateMRMLFromGUI)
        self.limit.connect("valueChanged(double)", self.updateMRMLFromGUI)

    def setMRMLDefaults(self):
        self.scriptedEffect.setParameterDefault("Scope", "3d")
        self.scriptedEffect.setParameterDefault("MaxCm3", MAX_CM3)

    def updateGUIFromMRML(self):
        for w in (self.whole, self.slice, self.limit):
            w.blockSignals(True)
        self.whole.checked = self.scriptedEffect.parameter("Scope") != "slice"
        self.slice.checked = not self.whole.checked
        self.limit.value = self.scriptedEffect.doubleParameter("MaxCm3")
        for w in (self.whole, self.slice, self.limit):
            w.blockSignals(False)

    def updateMRMLFromGUI(self, *_):
        self.scriptedEffect.setParameter("Scope", "slice" if self.slice.checked else "3d")
        self.scriptedEffect.setParameter("MaxCm3", self.limit.value)

    def processInteractionEvents(self, callerInteractor, eventId, viewWidget):
        if viewWidget.className() != "qMRMLSliceWidget" or eventId != vtk.vtkCommand.LeftButtonPressEvent:
            return False
        if callerInteractor.GetShiftKey() or callerInteractor.GetControlKey() or callerInteractor.GetAltKey():
            return False
        qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
        try:
            self.relabel_at(callerInteractor.GetEventPosition(), viewWidget)
        except Exception as e:                       # never leave the view stuck on an error
            say(f"Relabel piece: {e}")
        finally:
            qt.QApplication.restoreOverrideCursor()
        return True

    def relabel_at(self, xy, viewWidget):
        seg = self.scriptedEffect.parameterSetNode().GetSegmentationNode()
        sid = self.scriptedEffect.parameterSetNode().GetSelectedSegmentID()
        if seg is None or not sid:
            say("Relabel piece: choose a class first (keys 0-6).")
            return
        image = seg.GetBinaryLabelmapInternalRepresentation(sid)
        ijk = self.xyToIjk(xy, viewWidget, image, seg.GetParentTransformNode())
        ext = image.GetExtent()
        kji = (ijk[2] - ext[4], ijk[1] - ext[2], ijk[0] - ext[0])
        arr = slicer.util.arrayFromSegmentInternalBinaryLabelmap(seg, sid)
        if any(v < 0 or v >= n for v, n in zip(kji, arr.shape)):
            say("Relabel piece: click inside the volume.")
            return
        segmentation = seg.GetSegmentation()
        segment = segmentation.GetSegment(sid)
        target, here = segment.GetLabelValue(), int(arr[kji])
        layer = segmentation.GetLayerIndex(sid)          # the editor keeps all classes in one layer
        names = {segmentation.GetNthSegment(i).GetLabelValue(): segmentation.GetNthSegment(i).GetName()
                 for i in range(segmentation.GetNumberOfSegments())
                 if segmentation.GetLayerIndex(segmentation.GetNthSegmentID(i)) == layer}
        se = store_module()
        here_name = names.get(here, "Background") if here != 0 else "Background"
        if here == target or (here in (0, se.AIR) and target == se.AIR):
            say(f"Relabel piece: that is {here_name} already.")
            return
        if here == se.IGNORE:
            say("Relabel piece: the partial scan at the log's ends is not labelled; it stays as it is.")
            return
        sp = image.GetSpacing()
        vox_mm3 = sp[0] * sp[1] * sp[2]
        max_cm3 = self.scriptedEffect.doubleParameter("MaxCm3") or MAX_CM3
        plane = None
        if self.scriptedEffect.parameter("Scope") == "slice":
            plane = self._plane_axis(viewWidget, image)
        try:
            box, mask = se.piece(arr, kji, int(max_cm3 * 1000.0 / vox_mm3), spacing_kji=(sp[2], sp[1], sp[0]),
                                 plane_axis=plane)
        except se.TooLarge as e:
            say(f"Relabel piece: this {here_name} piece is larger than {max_cm3:g} cm³ (at least "
                f"{e.voxels * vox_mm3 / 1000.0:.1f} cm³), nothing changed. Use Paint, 'this slice only', or a higher "
                "limit.")
            return
        mod = slicer.vtkOrientedImageData()
        m = vtk.vtkMatrix4x4()
        image.GetImageToWorldMatrix(m)
        mod.SetImageToWorldMatrix(m)
        (k0, j0, i0) = (b.start for b in box)
        nk, nj, ni = mask.shape
        mod.SetExtent(i0 + ext[0], i0 + ext[0] + ni - 1, j0 + ext[2], j0 + ext[2] + nj - 1,
                      k0 + ext[4], k0 + ext[4] + nk - 1)
        scalars = ns.numpy_to_vtk(np.ascontiguousarray(mask, np.uint8).ravel(), deep=True,
                                  array_type=vtk.VTK_UNSIGNED_CHAR)
        mod.GetPointData().SetScalars(scalars)
        self.scriptedEffect.saveStateForUndo()
        self.scriptedEffect.modifySelectedSegmentByLabelmap(
            mod, slicer.qSlicerSegmentEditorAbstractEffect.ModificationModeAdd)
        n = int(mask.sum())
        say(f"Relabelled a {here_name} piece of {n * vox_mm3 / 1000.0:.2f} cm³ ({n} voxels"
            f"{', this slice only' if plane is not None else ''}) as {segment.GetName()} (Ctrl+Z undoes it).")

    def _plane_axis(self, viewWidget, image):
        """The array axis (k, j, i = 0, 1, 2) across the clicked view's plane."""
        s2r = viewWidget.sliceLogic().GetSliceNode().GetSliceToRAS()
        normal = [s2r.GetElement(r, 2) for r in range(3)]
        w2i = vtk.vtkMatrix4x4()
        image.GetWorldToImageMatrix(w2i)
        d = [sum(w2i.GetElement(r, c) * normal[c] for c in range(3)) for r in range(3)]      # i, j, k
        return 2 - int(np.argmax(np.abs(d)))
