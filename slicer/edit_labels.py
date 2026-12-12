"""Edit a log's labels in 3D Slicer: the edit mode of the release browser (slicer/browse_release.py), opened by
``scripts/slicer_edit.sh DUB_36`` or the panel's "Edit labels". How to use it: docs/SLICER.md, "Editing labels".

The log opens on its CT with the release's labels and the author's earlier edits, in three large slice views. A class
is chosen with its coloured button or keys 0-6 (the class ids; 0 is air), a tool with P (paint), D (draw an outline,
filled), L (level tracing: a click fills the outline of one grey), C (click a piece: all of it takes the class) or
Esc (no tool: move around). "Change only" keeps a tool to one class (or the log, or the air); "Grey" to a CT range,
so "darker than the wood" paints only the dark voxels of a crack under the brush. Space held hides the labels.

Saving (Ctrl+S, by itself every few minutes, when another log opens, when Slicer closes) writes the voxels whose
class differs from the release into ``data/annotation/slicer_edits/<case>.npz`` (``wood_seg.annotation.slicer_edits``),
which the label build applies last. The release's files are never written. "Your edits" lists them by place:
double-click one to go there; Revert puts the release's labels back there (Ctrl+Z brings the edit back).
"""
import importlib.util
import sys
import time
import traceback
from pathlib import Path

import numpy as np

try:
    import ctk
    import qt
    import slicer
    import vtk
except ImportError:  # pragma: no cover - lets the file import outside Slicer (tests of the pure parts)
    ctk = qt = slicer = vtk = None

NAMES = {0: "Background (air)", 1: "Healthy wood", 2: "Knot", 3: "Rot", 4: "Bark", 5: "Crack", 6: "Insect damage"}
SEGMENT = {v: f"Segment_{v}" for v in range(1, 7)}       # the release's segment ids (inference/slicer.py)
SEGMENT[0] = "air"                                       # the editor's own: painted air, stored as Background
AIR_COLOR = (0.94, 0.94, 0.94)
AIR_FILL = 0.3
EFFECT_PIECE = "Relabel piece"
TOOLS = (("Paint", "P", "Paint with a round brush (Shift + wheel or +/- for its size; 'Sphere brush' paints in 3D)"),
         ("Draw", "D", "Click the corners of an outline, double-click or right-click to fill it"),
         ("Level tracing", "L", "Move over the CT to see the outline of one grey, click to fill it"),
         (EFFECT_PIECE, "C", "Click a piece: all of it takes the class"))
PANEL_MIN_W = 480               # the panel's width while editing (the Paint options need ~440)
UNDO_STATES = 4                 # each holds a copy of the labels (~0.4 GB on the longest log)
AUTOSAVE_MS = 3 * 60 * 1000
# Qt key codes and event types, as numbers (the same in every Qt 5 and 6)
KEY_0, KEY_SPACE, KEY_ESCAPE = 0x30, 0x20, 0x01000000
KEY_C, KEY_D, KEY_L, KEY_P, KEY_S, KEY_W, KEY_Y, KEY_Z = 0x43, 0x44, 0x4C, 0x50, 0x53, 0x57, 0x59, 0x5A
KEY_PRESS, KEY_RELEASE, CLOSE, SHORTCUT_OVERRIDE = 6, 7, 19, 51
TEXT_INPUTS = ("QLineEdit", "QTextEdit", "QPlainTextEdit", "QAbstractSpinBox")
# "Change only": the Segment Editor's editable area (vtkMRMLSegmentationNode mask modes)
EVERYWHERE, INSIDE_ALL, OUTSIDE_ALL, INSIDE_ONE = 0, 1, 3, 5
ONLY = [("Any voxel", EVERYWHERE, None), ("The log (not the air)", INSIDE_ALL, None),
        ("Background (air) only", OUTSIDE_ALL, None)] + \
       [(f"{NAMES[v]} only", INSIDE_ONE, v) for v in range(1, 7)]
GREY = (("Any grey", None), ("Darker than the wood: air, cracks, holes", "dark"), ("Like the wood", "wood"),
        ("Brighter than the wood: knots", "bright"), ("Custom range", "custom"))
HELP = ("<b>Keys</b> (not while typing in a field): <b>0-6</b> class · <b>P</b> paint · <b>D</b> draw · "
        "<b>L</b> level tracing · <b>C</b> click a piece · <b>Esc</b> no tool · hold <b>Space</b>: labels hidden · "
        "<b>Shift + wheel</b> brush size · <b>Ctrl+Z</b> / <b>Ctrl+Y</b> undo / redo · <b>Ctrl+S</b> save. "
        "Wheel or arrows step through slices, right drag zooms, middle drag pans.")


def key_action(key, ctrl=False, shift=False, alt=False):
    """What a key does in the editor: ("class", id), ("tool", effect name or None), ("space",), ("undo",),
    ("redo",), ("save",), ("block",) or None (the key is Slicer's)."""
    if alt:
        return None
    if ctrl:
        if key == KEY_Z:
            return ("redo",) if shift else ("undo",)
        return {KEY_Y: ("redo",), KEY_S: ("save",), KEY_W: ("block",)}.get(key)
    if shift:
        return None
    if KEY_0 <= key <= KEY_0 + 6:
        return ("class", key - KEY_0)
    tools = {KEY_P: "Paint", KEY_D: "Draw", KEY_L: "Level tracing", KEY_C: EFFECT_PIECE, KEY_ESCAPE: None}
    if key in tools:
        return ("tool", tools[key])
    if key == KEY_SPACE:
        return ("space",)
    return None


def grey_range(kind, wood, ct_range):
    """The CT range of a "Grey" choice from the log's healthy wood (median, interquartile range: the release's
    meta.json "wood") and the CT's own range; None for any grey (or without the wood's numbers)."""
    lo, hi = float(ct_range[0]), float(ct_range[1])
    if kind is None or not wood or len(wood) < 2:
        return None
    med, iqr = float(wood[0]), max(float(wood[1]), 1.0)
    return {"dark": (lo, med - iqr), "wood": (med - iqr, med + iqr), "bright": (med + 0.5 * iqr, hi)}.get(kind)


def store_module(root):
    """wood_seg.annotation.slicer_edits from the repo at *root* (Slicer's Python has no wood_seg)."""
    mod = sys.modules.get("wood_slicer_edits")
    if mod is None:
        path = Path(root) / "src" / "wood_seg" / "annotation" / "slicer_edits.py"
        spec = importlib.util.spec_from_file_location("wood_slicer_edits", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["wood_slicer_edits"] = mod
        spec.loader.exec_module(mod)
    return mod


if qt is not None:
    class _Events(qt.QObject):
        """Keys of the editor and the main window's close, seen before Slicer's own shortcuts."""

        def eventFilter(self, obj, ev):
            t = ev.type()
            if t not in (KEY_PRESS, KEY_RELEASE, SHORTCUT_OVERRIDE, CLOSE):
                return False
            try:
                return bool(self.editor._event(obj, ev, t))
            except Exception:
                traceback.print_exc()
                return False


class LabelEditor:
    def __init__(self, browser, root):
        self.b = browser
        self.root = Path(root)
        self.store_dir = self.root / "data" / "annotation" / "slicer_edits"
        self.se = store_module(self.root)
        self.case = self.seg = self.ct = self.node = self.store = None
        self.dirty = False
        self.saved_at = None
        self.regions = []
        self.cls = 1
        self._obs = None
        self._hidden = False
        self._register_effect()
        self._ui()
        self.timer = qt.QTimer()
        self.timer.setInterval(AUTOSAVE_MS)
        self.timer.connect("timeout()", self._autosave)
        self.events = _Events()
        self.events.editor = self
        slicer.app.installEventFilter(self.events)
        slicer.app.connect("aboutToQuit()", self._shutdown)    # a Python filter left in place crashes Slicer's exit

    def _shutdown(self):
        self.timer.stop()
        slicer.app.removeEventFilter(self.events)

    @property
    def active(self):
        return self.case is not None

    # ---- set-up -------------------------------------------------------------------------------------------------
    def _register_effect(self):
        factory = slicer.qSlicerSegmentEditorEffectFactory.instance()
        if EFFECT_PIECE in [e.name for e in factory.registeredEffects()]:
            return
        import qSlicerSegmentationsEditorEffectsPythonQt as effects
        e = effects.qSlicerSegmentEditorScriptedEffect(None)
        e.setPythonSource(str(self.root / "slicer" / "wood_effects" / "RelabelPieceEffect.py"))
        e.self().register()

    def _ui(self):
        box = qt.QGroupBox("Edit labels")
        v = qt.QVBoxLayout(box)
        self.head = qt.QLabel("")
        self.head.wordWrap = True
        v.addWidget(self.head)
        row = qt.QHBoxLayout()
        for text, fn, tip in (("Save  (Ctrl+S)", lambda: self.save(), "Write your edits of this log now (they are "
                               "also saved every few minutes, when another log opens and when Slicer closes)"),
                              ("Done editing", self.b.leave_edit, "Save, and show the log as in the browser")):
            b = qt.QPushButton(text)
            b.toolTip = tip
            b.connect("clicked()", fn)
            row.addWidget(b)
        v.addLayout(row)

        v.addWidget(qt.QLabel("Class to give (keys 0-6):"))
        grid = qt.QGridLayout()
        self.class_buttons = {}
        group = qt.QButtonGroup(box)
        group.exclusive = True
        for n, c in enumerate(range(7)):
            rgb = AIR_COLOR if c == 0 else self.b.colors.get(c)
            r, g, b_ = (int(round(255 * x)) for x in rgb)
            dark = 0.3 * r + 0.59 * g + 0.11 * b_ < 140
            btn = qt.QPushButton(f"{c}  {NAMES[c]}")
            btn.checkable = True
            btn.styleSheet = (f"QPushButton {{ background-color: rgb({r},{g},{b_}); color: {'white' if dark else 'black'};"
                              " border: 1px solid #555; padding: 3px; text-align: left; }"
                              " QPushButton:checked { border: 3px solid black; font-weight: bold; }")
            btn.toolTip = {0: "Air: no class (Background), e.g. a gap labelled bark",
                           1: "Healthy wood: no defect, e.g. a false crack"}.get(c, f"Give {NAMES[c]}")
            btn.connect("clicked()", lambda c=c: self.select_class(c))
            group.addButton(btn)
            grid.addWidget(btn, n // 2, n % 2)
            self.class_buttons[c] = btn
        self._group = group
        v.addLayout(grid)

        ed = slicer.qMRMLSegmentEditorWidget()
        ed.setMRMLScene(slicer.mrmlScene)
        for prop in ("segmentationNodeSelectorVisible", "sourceVolumeNodeSelectorVisible", "maskingSectionVisible",
                     "specifyGeometryButtonVisible", "show3DButtonVisible", "addRemoveSegmentButtonsVisible",
                     "switchToSegmentationsButtonVisible", "jumpToSelectedSegmentEnabled",
                     "unorderedEffectsVisible"):
            setattr(ed, prop, False)
        ed.setEffectNameOrder([name for name, _, _ in TOOLS])
        ed.effectColumnCount = 1                     # the tools in a column beside their options: fits the panel
        ed.maximumNumberOfUndoStates = UNDO_STATES
        for name in ("SegmentsTableResizableFrame", "SegmentsTableView"):
            w = ed.findChild(qt.QWidget, name)
            if w is not None:
                w.hide()
        for name in ("UndoButton", "RedoButton"):    # an undo changes the labels without the events watched
            w = ed.findChild(qt.QToolButton, name)
            if w is not None:
                w.connect("clicked()", self._modified)
        self.editor = ed
        v.addWidget(qt.QLabel("Tool (Esc none, P paint, D draw, L level tracing, C click a piece):"))
        v.addWidget(ed)

        form = qt.QFormLayout()
        self.only = qt.QComboBox()
        for text, _, _ in ONLY:
            self.only.addItem(text)
        self.only.toolTip = ("Which voxels a tool may change: any, the log's (not the air round it), the air only, "
                             "or one class only (e.g. 'Crack only' with Insect damage turns only crack voxels into "
                             "insect damage)")
        self.only.connect("currentIndexChanged(int)", lambda _: self._apply_masks())
        form.addRow("Change only:", self.only)
        self.grey = qt.QComboBox()
        for text, _ in GREY:
            self.grey.addItem(text)
        self.grey.toolTip = ("Which CT greys a tool may change. 'Darker than the wood' paints only the dark voxels "
                             "under the brush (a crack's gap, an insect hole); 'Brighter' only the dense ones (knots). "
                             "From the log's healthy wood (median and spread); the numbers below can be moved")
        self.grey.connect("currentIndexChanged(int)", lambda _: self._grey_chosen())
        form.addRow("Grey:", self.grey)
        self.range = ctk.ctkRangeWidget()
        self.range.decimals = 0
        self.range.singleStep = 1
        self.range.enabled = False
        self.range.connect("valuesChanged(double,double)", lambda *_: self._range_moved())
        form.addRow("", self.range)
        self.note = qt.QLineEdit()
        self.note.placeholderText = "What you fixed (kept with the edits, optional)"
        form.addRow("Note:", self.note)
        v.addLayout(form)

        v.addWidget(qt.QLabel("Your edits on this log (double-click to go there):"))
        self.list = qt.QListWidget()
        self.list.selectionMode = qt.QAbstractItemView.ExtendedSelection
        self.list.connect("itemDoubleClicked(QListWidgetItem*)", self._jump)
        self.list.setMinimumHeight(90)
        v.addWidget(self.list)
        rev = qt.QPushButton("Revert selected")
        rev.toolTip = "Put the release's labels back where the selected edits are (Ctrl+Z brings them back)"
        rev.connect("clicked()", self.revert)
        v.addWidget(rev)
        hl = qt.QLabel(HELP)
        hl.wordWrap = True
        v.addWidget(hl)
        box.hide()
        self.box = box
        self.b.panel.insertWidget(self.b.edit_slot, box)

    # ---- a log --------------------------------------------------------------------------------------------------
    def edits_exist(self, case):
        return (self.store_dir / f"{case}.npz").exists()

    def apply_saved(self, case, seg):
        """Show the author's saved edits on a log opened in the browser; voxels changed."""
        store = self.se.load(case, self.store_dir)
        if store is None or not len(store):
            return 0
        a = self._view(seg)
        if a is None:
            return 0
        try:
            n = self.se.apply_kji(a, store)
        except ValueError as e:                      # edits of another volume (a store from a different scan)
            self.b._say(f"{case}: your saved edits do not fit this log's volume ({e}); not shown.")
            return 0
        self._touch(seg)
        return n

    def attach(self, case, seg, ct):
        """Make the open log editable: every class as a segment with its id as label value, the saved edits
        applied, the Segment Editor on it, keys on."""
        self.case, self.seg, self.ct = case, seg, ct
        s = seg.GetSegmentation()
        for c in range(1, 7):                     # a log without some class has no segment for it in its file
            if s.GetSegment(SEGMENT[c]) is None:
                s.AddEmptySegment(SEGMENT[c], NAMES[c], list(self.b.colors.get(c)))
                s.GetSegment(SEGMENT[c]).SetLabelValue(c)
        if s.GetSegment(SEGMENT[0]) is None:
            s.AddEmptySegment(SEGMENT[0], NAMES[0], list(AIR_COLOR))
            s.GetSegment(SEGMENT[0]).SetLabelValue(self.se.AIR)
        d = seg.GetDisplayNode()
        d.SetSegmentVisibility(SEGMENT[0], True)
        d.SetSegmentOpacity2DFill(SEGMENT[0], AIR_FILL)
        shape = self._ct_kji_shape()
        self.store = self.se.load(case, self.store_dir)
        if self.store is None:
            self.store = self.se.empty(shape[::-1], release=self._release_id())
        n = self.apply_saved(case, seg) if len(self.store) else 0
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentEditorNode", "wood label editor")
        node.SetOverwriteMode(slicer.vtkMRMLSegmentEditorNode.OverwriteAllSegments)
        self.node = node
        self.editor.setMRMLSegmentEditorNode(node)
        self.editor.setSegmentationNode(seg)
        self.editor.setSourceVolumeNode(ct)
        self.editor.setActiveEffectByName("")
        self.dirty = False
        self.saved_at = None
        self._obs = [s.AddObserver(e, self._modified) for e in (slicer.vtkSegmentation.SourceRepresentationModified,
                                                                 slicer.vtkSegmentation.SegmentModified)]
        self.box.show()
        self.b.list.hide()                           # the room goes to the editor; Previous/Next still move on
        self._fit_dock()
        self.b._visibility()
        self._grey_presets()
        self.select_class(self.cls)
        slicer.app.processEvents()
        self._apply_masks()
        self._refresh_list()
        self.timer.start()
        return n

    def detach(self, save=True):
        """Save (unless told not to) and stop editing; False when the edits could not be saved and the author chose
        to stay."""
        if not self.active:
            return True
        if save and not self.save():
            answer = qt.QMessageBox.question(
                slicer.util.mainWindow(), "Edits not saved",
                f"The edits of {self.case} could not be saved (see the panel). Leave without them?",
                qt.QMessageBox.Yes | qt.QMessageBox.No, qt.QMessageBox.No)
            if answer != qt.QMessageBox.Yes:
                return False
        self.timer.stop()
        self._show_labels(True)
        if self._obs and self.seg is not None and slicer.mrmlScene.IsNodePresent(self.seg):
            for tag in self._obs:
                self.seg.GetSegmentation().RemoveObserver(tag)
        self._obs = None
        self.editor.setActiveEffectByName("")
        self.editor.setSegmentationNode(None)
        self.editor.setSourceVolumeNode(None)
        self.editor.setMRMLSegmentEditorNode(None)
        if self.node is not None and slicer.mrmlScene.IsNodePresent(self.node):
            slicer.mrmlScene.RemoveNode(self.node)
        self.case = self.seg = self.ct = self.node = self.store = None
        self.regions = []
        self.list.clear()
        self.note.text = ""
        self.box.hide()
        self.b.list.show()
        self.b.dock.setMinimumWidth(0)
        return True

    def _fit_dock(self):
        """Keep the panel at least as wide as the editor with the open tool's options (Paint's are the widest), so
        nothing scrolls sideways; the browser's own width comes back after editing."""
        slicer.app.processEvents()
        need = max(self.box.minimumSizeHint.width() + 40, PANEL_MIN_W)
        if self.b.dock.minimumWidth < need:
            self.b.dock.setMinimumWidth(need)

    # ---- choosing -----------------------------------------------------------------------------------------------
    def select_class(self, c):
        self.cls = c
        self.class_buttons[c].checked = True
        if not self.active:
            return
        self.editor.setCurrentSegmentID(SEGMENT[c])
        if c in self.b.checks and c != 1 and not self.b.checks[c].checked:
            self.b.checks[c].checked = True          # see what you paint (healthy wood stays hidden on the CT)
        self._apply_masks()                          # the editor may reset the editable area on a new segment
        self._head()

    def select_tool(self, name):
        if not self.active:
            return
        self.editor.setActiveEffectByName(name or "")
        self._fit_dock()
        if name:
            self.editor.setCurrentSegmentID(SEGMENT[self.cls])
            self._apply_masks()

    def _grey_presets(self):
        lo, hi = self.ct.GetImageData().GetScalarRange() if self.ct is not None else (-1024.0, 3000.0)
        self.range.blockSignals(True)
        self.range.minimum, self.range.maximum = lo, hi
        self.range.blockSignals(False)
        self._grey_chosen()

    def _grey_chosen(self):
        kind = GREY[self.grey.currentIndex][1]
        rng = None
        if self.ct is not None and kind not in (None, "custom"):
            rng = grey_range(kind, self.b._meta(self.case).get("wood"), self.ct.GetImageData().GetScalarRange())
            if rng is None:
                self.b._say("This log's release has no healthy-wood numbers: set the range by hand (Custom range).")
        if rng is not None:
            self.range.blockSignals(True)
            self.range.setValues(*rng)
            self.range.blockSignals(False)
        self.range.enabled = kind is not None
        self._apply_masks()

    def _range_moved(self):
        if GREY[self.grey.currentIndex][1] != "custom":
            self.grey.blockSignals(True)
            self.grey.setCurrentIndex(len(GREY) - 1)
            self.grey.blockSignals(False)
        self._apply_masks()

    def _apply_masks(self):
        node = self.node
        if node is None or not slicer.mrmlScene.IsNodePresent(node):
            return
        _, mode, c = ONLY[self.only.currentIndex]
        node.SetOverwriteMode(slicer.vtkMRMLSegmentEditorNode.OverwriteAllSegments)
        if c is not None:
            node.SetMaskSegmentID(SEGMENT[c])
        node.SetMaskMode(mode)
        if GREY[self.grey.currentIndex][1] is None:
            node.SetSourceVolumeIntensityMask(False)
        else:
            node.SetSourceVolumeIntensityMask(True)
            node.SetSourceVolumeIntensityMaskRange(self.range.minimumValue, self.range.maximumValue)

    # ---- saving -------------------------------------------------------------------------------------------------
    def _modified(self, *_):
        if not self.dirty:
            self.dirty = True
            self._head()

    def _autosave(self):
        if self.active and self.dirty and int(qt.QApplication.mouseButtons()) == 0:
            self.save(auto=True)

    def save(self, auto=False):
        """Write the edits of the open log; True when saved (or nothing to save)."""
        if not self.active:
            return True
        if not self.dirty:
            return True
        qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
        try:
            import SimpleITK as sitk
            t0 = time.time()
            cur = self._labels()
            ref = sitk.ReadImage(str(self.b.rel / "logs" / f"{self.case}.seg.nrrd"))
            rel = sitk.GetArrayViewFromImage(ref)
            self.store.release = self._release_id()
            note = self.note.text.strip()
            store, st = self.se.record(self.store, rel, cur, {"note": note} if note else None)
            (k, j, i), vals = st["restore"]
            if len(vals):                            # paint on the partial scan: put it back
                self._write((k, j, i), vals)
            self.se.save(self.case, store, self.store_dir, spacing=self.ct.GetSpacing())
            del ref, rel, cur
            self.store = store
            self.dirty = False
            self.saved_at = time.strftime("%H:%M")
            self._refresh_list()
            self.b._set_list_text(self.case)
            where = self.store_dir / f"{self.case}.npz"
            if where.is_relative_to(self.root):
                where = where.relative_to(self.root)
            msg = (f"{self.case}: {'autosaved' if auto else 'saved'} ({st['changed']} voxels changed since the last "
                   f"save; {len(store)} edited in all) to {where} in {time.time() - t0:.1f} s")
            if st["partial"]:
                msg += f"; {st['partial']} voxels on the partial scan at the ends were put back (it is not labelled)"
            self.b._say(msg + ".")
            return True
        except Exception as e:
            traceback.print_exc()
            self.b._say(f"{self.case}: the edits could NOT be saved: {e}")
            return False
        finally:
            qt.QApplication.restoreOverrideCursor()

    def revert(self):
        items = self.list.selectedItems()
        if not self.active or not items:
            self.b._say("Select one or more of your edits in the list first.")
            return
        if not self.save():
            return
        import SimpleITK as sitk
        entries = np.concatenate([self.regions[int(it.data(qt.Qt.UserRole))]["entries"] for it in items])
        x, y, z = self.store.xyz[entries].T
        ref = sitk.ReadImage(str(self.b.rel / "logs" / f"{self.case}.seg.nrrd"))
        vals = sitk.GetArrayViewFromImage(ref)[z, y, x].copy()
        del ref
        self.editor.saveStateForUndo()
        self._write((z, y, x), vals)
        self.store = self.se.drop(self.store, entries)
        self.se.save(self.case, self.store, self.store_dir, spacing=self.ct.GetSpacing())
        self.dirty = False
        self.saved_at = time.strftime("%H:%M")
        self._refresh_list()
        self.b._set_list_text(self.case)
        self.b._say(f"{self.case}: {len(entries)} voxels back to the release's labels (Ctrl+Z brings the edit back; "
                    "it is saved again then).")

    # ---- the labels as an array ---------------------------------------------------------------------------------
    def _ct_kji_shape(self):
        return tuple(reversed(self.ct.GetImageData().GetDimensions()))

    def _release_id(self):
        return self.b.rel.name.replace("final_labels_", "")

    def _view(self, seg):
        """The labels Slicer holds (k, j, i), as a view to write into, when all classes share one layer whose label
        values are the class ids over the whole volume; else None."""
        s = seg.GetSegmentation()
        if s.GetNumberOfSegments() == 0 or s.GetNumberOfLayers() != 1:
            return None
        sid = s.GetNthSegmentID(0)
        image = seg.GetBinaryLabelmapInternalRepresentation(sid)
        ext = image.GetExtent()
        if ext[0] or ext[2] or ext[4]:
            return None
        for n in range(s.GetNumberOfSegments()):
            g = s.GetNthSegment(n)
            want = self.se.AIR if s.GetNthSegmentID(n) == SEGMENT[0] else \
                {name: v for v, name in NAMES.items()}.get(g.GetName(), 7 if "partial" in g.GetName() else -1)
            if g.GetLabelValue() != want:
                return None
        return slicer.util.arrayFromSegmentInternalBinaryLabelmap(seg, sid)

    def _labels(self):
        """The editor's labels (k, j, i) over the CT's grid: class ids, painted air as AIR."""
        a = self._view(self.seg)
        if a is not None and a.shape == self._ct_kji_shape():
            return a
        out = np.zeros(self._ct_kji_shape(), np.uint8)      # the slow way: one segment at a time
        s = self.seg.GetSegmentation()
        ids = {name: v for v, name in NAMES.items()}
        for n in range(s.GetNumberOfSegments()):
            sid = s.GetNthSegmentID(n)
            name = s.GetNthSegment(n).GetName()
            v = self.se.AIR if sid == SEGMENT[0] else ids.get(name, 7 if "partial" in name else None)
            if v is None:
                continue
            m = slicer.util.arrayFromSegmentBinaryLabelmap(self.seg, sid, self.ct)
            out[m > 0] = v
        return out

    def _write(self, kji, values):
        a = self._view(self.seg)
        if a is None:
            raise RuntimeError("the labels are split into layers; cannot write into them")
        a[kji] = values
        self._touch(self.seg)

    def _touch(self, seg):
        s = seg.GetSegmentation()
        seg.GetBinaryLabelmapInternalRepresentation(s.GetNthSegmentID(0)).Modified()
        for n in range(s.GetNumberOfSegments()):
            s.GetNthSegment(n).Modified()

    # ---- the list of edits --------------------------------------------------------------------------------------
    def _refresh_list(self):
        self.list.clear()
        self.regions = self.se.regions(self.store, self.ct.GetSpacing()) if self.store is not None else []
        m = vtk.vtkMatrix4x4()
        self.ct.GetIJKToRASMatrix(m)
        for n, r in enumerate(self.regions):
            ras = m.MultiplyPoint(list(r["centre_xyz"]) + [1.0])
            item = qt.QListWidgetItem(f"{self.se.region_text(r)} (at S {ras[2]:.0f})")
            item.setData(qt.Qt.UserRole, n)
            to = r["changes"][0][1]
            rgb = AIR_COLOR if to == 0 else self.b.colors.get(to, (0.3, 0.3, 0.3))
            item.setForeground(qt.QBrush(qt.QColor(*(int(160 * c) for c in rgb))))
            item.setToolTip("; ".join(f"{self.se.NAMES[w]} → {self.se.NAMES[t]}: {c} voxels"
                                      for w, t, c in r["changes"]))
            self.list.addItem(item)
        self._head()

    def _jump(self, item):
        r = self.regions[int(item.data(qt.Qt.UserRole))]
        m = vtk.vtkMatrix4x4()
        self.ct.GetIJKToRASMatrix(m)
        ras = m.MultiplyPoint(list(r["centre_xyz"]) + [1.0])[:3]
        slicer.vtkMRMLSliceNode.JumpAllSlices(slicer.mrmlScene, *ras, slicer.vtkMRMLSliceNode.CenteredJumpSlice)
        cross = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLCrosshairNode")
        if cross is not None:
            cross.SetCrosshairRAS(*ras)
            cross.SetCrosshairMode(slicer.vtkMRMLCrosshairNode.ShowSmallBasic)
        self.b._say(f"Centred on {item.text()}")

    def _head(self):
        if not self.active:
            self.head.text = ""
            return
        n = len(self.store) if self.store is not None else 0
        sp = self.ct.GetSpacing()
        state = ("<b>unsaved changes</b>" if self.dirty else
                 f"saved {self.saved_at}" if self.saved_at else "no changes yet")
        self.head.text = (f"<b>Editing {self.case}</b> · giving <b>{NAMES[self.cls]}</b><br>"
                          f"{n * sp[0] * sp[1] * sp[2] / 1000.0:.2f} cm³ edited ({n} voxels) · {state}")

    # ---- keys and closing ---------------------------------------------------------------------------------------
    def _typing(self):
        if qt.QApplication.activeModalWidget() is not None:
            return True
        w = qt.QApplication.focusWidget()
        return w is not None and any(w.inherits(c) for c in TEXT_INPUTS)

    def _event(self, obj, ev, t):
        mw = slicer.util.mainWindow()
        if t == CLOSE:
            if obj is mw or obj == mw:
                # the edits saved, Slicer quits without its questions: "save modified data?" would offer to write
                # into the release's files, and after "are you sure?" -> No the log would be gone anyway
                ev.ignore()
                if self.detach():
                    qt.QTimer.singleShot(0, slicer.util.quit)
                return True
            return False
        if not self.active or self._typing():
            return False
        mods = ev.modifiers()
        action = key_action(ev.key(), bool(mods & qt.Qt.ControlModifier), bool(mods & qt.Qt.ShiftModifier),
                            bool(mods & qt.Qt.AltModifier))
        if action is None:
            return False
        if t == SHORTCUT_OVERRIDE:                   # ours, not Slicer's (Ctrl+S would open Save Data)
            ev.accept()
            return True
        if t == KEY_RELEASE:
            if action[0] == "space" and not ev.isAutoRepeat():
                self._show_labels(True)
            return action[0] == "space"
        if ev.isAutoRepeat() and action[0] != "undo" and action[0] != "redo":
            return True
        kind = action[0]
        if kind == "class":
            self.select_class(action[1])
        elif kind == "tool":
            self.select_tool(action[1])
        elif kind == "space":
            self._show_labels(False)
        elif kind == "undo":
            self.editor.undo()
            self._modified()
        elif kind == "redo":
            self.editor.redo()
            self._modified()
        elif kind == "save":
            self.save()
        elif kind == "block":
            self.b._say("Ctrl+W would close the log without saving; use Done editing.")
        return True

    def _show_labels(self, on):
        if self.seg is not None and slicer.mrmlScene.IsNodePresent(self.seg):
            self.seg.GetDisplayNode().SetVisibility(bool(on))
        self._hidden = not on
