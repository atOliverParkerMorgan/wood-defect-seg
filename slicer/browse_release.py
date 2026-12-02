"""All logs of a label release in 3D Slicer — started by ``scripts/slicer_all.sh``.

A panel on the left lists the logs of the release:

- **Overview (all logs, 3D)**: every log's defects in one 3D view, side by side in a grid with its name above it,
  from small copies of the labels (``slicer/overview_cache.py``, about 2 mm voxels). Healthy wood and the bark are
  hidden (the check boxes bring them back; the bark is see-through).
- **Show log** (or double-click): one log, its labels at full resolution in the slice views with the CT underneath
  when it is cached locally, and in 3D from its 2 mm copy (surfaces of a whole log at full resolution take more memory
  than a laptop has: Slicer crashed on DUB_36).
- **Fetch CT**: copies the selected log's CT (~500 MB) from the cluster into the local cache first.

The check boxes show or hide Healthy wood and the bark in what is loaded. Class names and colours are the release's.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

try:
    import qt
    import slicer
    import vtk
except ImportError:  # pragma: no cover - lets the file import outside Slicer
    qt = slicer = vtk = None

NAMES = {1: "Healthy wood", 2: "Knot", 3: "Rot", 4: "Bark", 5: "Crack", 6: "Insect damage", 7: "Ignore (partial scan)"}
COLORS = {1: (0.6392, 0.2196, 0.8314), 2: (0.6824, 0.2353, 0.1137), 3: (0.6000, 0.9490, 0.4196),
          4: (0.1490, 0.4471, 0.5059), 5: (0.8706, 0.5373, 0.3294), 6: (0.2471, 0.0745, 0.8039),
          7: (0.5020, 0.5020, 0.5020)}
BARK_OPACITY = 0.25
COLUMNS = 11
GAP_MM = 80.0
MIN_FREE_GB = 2.0


def _header_colors(seg_path):
    """Segment colours from a release seg.nrrd header ({label value: (r, g, b)}); the table above when unreadable."""
    try:
        with open(seg_path, "rb") as f:
            head = f.read(65536).split(b"\n\n")[0].decode("latin-1")
        kv = dict(line.split(":=", 1) for line in head.splitlines() if ":=" in line)
        out = {}
        for k, v in kv.items():
            if k.endswith("_LabelValue"):
                p = k[: -len("_LabelValue")]
                out[int(v)] = tuple(float(x) for x in kv[p + "_Color"].split())
        return out or dict(COLORS)
    except (OSError, KeyError, ValueError):
        return dict(COLORS)


class Browser:
    def __init__(self, rel_dir, overview_dir, ct_cache, host, remote):
        self.rel = Path(rel_dir)
        self.ov = Path(overview_dir)
        self.ct_cache = Path(ct_cache)
        self.host, self.remote = host, remote
        self.cases = sorted(p.name[: -len(".seg.nrrd")] for p in (self.rel / "logs").glob("*.seg.nrrd"))
        self.cases.sort(key=lambda c: (int("".join(ch for ch in c.split("_")[-1] if ch.isdigit()) or 0), c))
        segs = sorted((self.rel / "logs").glob("*.seg.nrrd"))
        self.colors = _header_colors(segs[0]) if segs else dict(COLORS)
        self.segs = []
        self._ui()

    # ---- panel ------------------------------------------------------------------------------------------------
    def _ui(self):
        w = qt.QWidget()
        lay = qt.QVBoxLayout(w)
        lay.addWidget(qt.QLabel(f"<b>{self.rel.name}</b><br>{len(self.cases)} logs"))
        self.list = qt.QListWidget()
        for c in self.cases:
            item = qt.QListWidgetItem(c + ("   (CT cached)" if self._ct_path(c).exists() else ""))
            item.setData(qt.Qt.UserRole, c)
            self.list.addItem(item)
        self.list.connect("itemDoubleClicked(QListWidgetItem*)", lambda item: self.show_log())
        lay.addWidget(self.list)
        for text, fn in (("Overview: all logs in 3D", self.overview), ("Show selected log", self.show_log),
                         ("Fetch CT of selected log (~500 MB)", self.fetch_ct)):
            b = qt.QPushButton(text)
            b.connect("clicked()", fn)
            lay.addWidget(b)
        self.wood = qt.QCheckBox("Show Healthy wood")
        self.bark = qt.QCheckBox("Show bark")
        self.bark.checked = True
        for cb in (self.wood, self.bark):
            cb.connect("toggled(bool)", lambda _: self._visibility())
            lay.addWidget(cb)
        self.status = qt.QLabel("")
        self.status.wordWrap = True
        lay.addWidget(self.status)
        dock = qt.QDockWidget("Wood defect labels")
        dock.setWidget(w)
        slicer.util.mainWindow().addDockWidget(qt.Qt.LeftDockWidgetArea, dock)
        self.dock = dock

    def _say(self, text):
        self.status.text = text
        print(text)
        slicer.app.processEvents()

    def _selected(self):
        item = self.list.currentItem()
        if item is None:
            self._say("Select a log in the list first.")
            return None
        return item.data(qt.Qt.UserRole)

    # ---- data -------------------------------------------------------------------------------------------------
    def _meta(self, case):
        p = self.rel / "provenance" / case / "meta.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def _ct_path(self, case):
        return self.ct_cache / f"{case}_0000.nii.gz"

    def fetch_ct(self):
        case = self._selected()
        if case is None:
            return
        dst = self._ct_path(case)
        if dst.exists():
            self._say(f"{case}: CT already cached ({dst}).")
            return
        free = shutil.disk_usage(self.ct_cache.parent if self.ct_cache.parent.exists() else Path.home()).free / 1e9
        if free < MIN_FREE_GB:
            self._say(f"Only {free:.1f} GB free: not fetching (needs ~0.5 GB, keeps {MIN_FREE_GB} GB free). "
                      f"Delete CTs from {self.ct_cache} to make room.")
            return
        ct = self._meta(case).get("ct")
        if not ct:
            self._say(f"{case}: the release's provenance does not name the CT.")
            return
        self.ct_cache.mkdir(parents=True, exist_ok=True)
        self._say(f"{case}: copying the CT from the cluster (VPN needed) ...")
        subprocess.run(["nmcli", "connection", "up", "fit-vpn"], capture_output=True)
        part = dst.with_name(dst.name + ".part")
        r = subprocess.run(["scp", "-q", f"{self.host}:{self.remote}/{ct}", str(part)], capture_output=True, text=True)
        if r.returncode:
            part.unlink(missing_ok=True)
            self._say(f"{case}: copy failed: {r.stderr.strip()[:300]}")
            return
        part.replace(dst)
        self.list.currentItem().setText(case + "   (CT cached)")
        self._say(f"{case}: CT cached. Press Show selected log.")

    # ---- views ------------------------------------------------------------------------------------------------
    def _style(self, seg_node, smooth):
        """Hide wood and the ignore label, see-through bark, 3D surfaces."""
        seg = seg_node.GetSegmentation()
        disp = seg_node.GetDisplayNode()
        for v, name in NAMES.items():
            sid = seg.GetSegmentIdBySegmentName(name)
            if not sid:
                continue
            s = seg.GetSegment(sid)
            s.SetColor(*self.colors.get(v, COLORS[v]))
            if v == 4:
                disp.SetSegmentOpacity3D(sid, BARK_OPACITY)
        seg.SetConversionParameter("Smoothing factor", str(smooth))
        self.segs.append(seg_node)
        self._visibility()
        seg_node.CreateClosedSurfaceRepresentation()

    def _visibility(self):
        for seg_node in self.segs:
            if not slicer.mrmlScene.IsNodePresent(seg_node):
                continue
            seg = seg_node.GetSegmentation()
            disp = seg_node.GetDisplayNode()
            for name, on in ((NAMES[1], self.wood.checked), (NAMES[4], self.bark.checked), (NAMES[7], False)):
                sid = seg.GetSegmentIdBySegmentName(name)
                if sid:
                    disp.SetSegmentVisibility(sid, on)

    def _clear(self):
        slicer.mrmlScene.Clear(0)
        self.segs = []

    def _color_table(self):
        colors = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLColorTableNode", "wood classes")
        colors.SetTypeToUser()
        colors.SetNumberOfColors(8)
        colors.SetColor(0, "Background", 0, 0, 0, 0)
        for v, name in NAMES.items():
            colors.SetColor(v, name, *self.colors.get(v, COLORS[v]), 1.0)
        return colors

    def _small(self, case, colors):
        """The log's 2 mm copy as a labelmap node (not shown) and its RAS bounds."""
        lab = slicer.util.loadLabelVolume(str(self.ov / f"{case}.nrrd"), properties={"show": False})
        lab.GetDisplayNode().SetAndObserveColorNodeID(colors.GetID())
        b = [0.0] * 6
        lab.GetRASBounds(b)
        return lab, b

    def _surfaces(self, lab, name):
        """A segmentation of a 2 mm copy, in 3D only, with surfaces (the labelmap node is removed)."""
        seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", name)
        seg.CreateDefaultDisplayNodes()
        slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(lab, seg)
        slicer.mrmlScene.RemoveNode(lab)
        seg.GetDisplayNode().SetVisibility2D(False)
        self._style(seg, 0.5)
        return seg

    def show_log(self):
        case = self._selected()
        if case is None:
            return
        self._clear()
        self._say(f"{case}: loading the labels ...")
        seg = slicer.util.loadSegmentation(str(self.rel / "logs" / f"{case}.seg.nrrd"))
        seg.SetName(f"{case} (full resolution)")
        # full resolution in the slice views; 3D from the 2 mm copy (surfaces of every class of a whole log at full
        # resolution take more memory than a laptop has)
        seg.GetDisplayNode().SetVisibility3D(False)
        self.segs.append(seg)
        ct_path = self._ct_path(case)
        if ct_path.exists():
            ct = slicer.util.loadVolume(str(ct_path))
            window = self._meta(case).get("window")
            if window:
                d = ct.GetDisplayNode()
                d.SetAutoWindowLevel(False)
                d.SetWindowLevelMinMax(*window)
            seg.SetReferenceImageGeometryParameterFromVolumeNode(ct)
            slicer.util.setSliceViewerLayers(background=ct, fit=True)
        self.bark.checked = True
        self._visibility()
        if (self.ov / f"{case}.nrrd").exists():
            self._say(f"{case}: 3D view ...")
            lab, _ = self._small(case, self._color_table())
            self._surfaces(lab, f"{case} (3D, 2 mm)")
        slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
        slicer.util.resetSliceViews()
        self._reset_3d()
        self._say(f"{case}: labels{' on the CT' if ct_path.exists() else ' (no CT cached: Fetch CT to see it)'} "
                  "in the slice views at full resolution; the 3D view shows a 2 mm copy. Classes are listed in the "
                  "Segmentations module.")

    def overview(self):
        missing = [c for c in self.cases if not (self.ov / f"{c}.nrrd").exists()]
        if missing:
            self._say(f"No overview copies for {', '.join(missing[:5])} ...: run scripts/slicer_all.sh again.")
            return
        self._clear()
        self.bark.checked = False                     # the defects, not the bark, in the overview
        colors = self._color_table()
        boxes = []
        for i, case in enumerate(self.cases):
            self._say(f"Overview: loading {case} ({i + 1}/{len(self.cases)}) ...")
            boxes.append((case,) + self._small(case, colors))
        width = max(b[1] - b[0] for _, _, b in boxes) + GAP_MM
        height = max(b[5] - b[4] for _, _, b in boxes) + GAP_MM * 2
        front = max(b[3] - b[2] for _, _, b in boxes) / 2.0 + 30.0
        names = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "log names")
        nd = names.GetDisplayNode()
        nd.SetTextScale(3.0)
        nd.SetGlyphScale(0.01)
        nd.SetOccludedVisibility(True)
        names.SetLocked(True)
        for i, (case, lab, b) in enumerate(boxes):
            row, col = divmod(i, COLUMNS)
            # seen from the front (anterior), screen right is L: columns run toward L, rows down along S
            shift = (-col * width - b[1], -(b[2] + b[3]) / 2.0, -row * height - b[4])
            o = lab.GetOrigin()
            lab.SetOrigin(o[0] + shift[0], o[1] + shift[1], o[2] + shift[2])
            self._say(f"Overview: 3D surfaces of {case} ({i + 1}/{len(boxes)}) ...")
            self._surfaces(lab, case)
            top = (-col * width - (b[1] - b[0]) / 2.0, front, -row * height + (b[5] - b[4]) + 35.0)
            names.AddControlPoint(vtk.vtkVector3d(*top), case)
        slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUp3DView)
        self._reset_3d(front=True, zoom=1.6)
        self._say(f"Overview of {len(self.cases)} logs (2 mm copies): knots, rot, cracks and insect damage; wood and "
                  "bark hidden (check boxes). Rotate with the left mouse button, zoom with the wheel; Show selected "
                  "log for one log at full resolution.")

    def _reset_3d(self, front=False, zoom=1.0):
        widget = slicer.app.layoutManager().threeDWidget(0)
        vn = widget.mrmlViewNode()
        vn.SetBoxVisible(False)
        vn.SetAxisLabelsVisible(False)
        view = widget.threeDView()
        if front:
            view.lookFromViewAxis(5)            # ctkAxesWidget.Anterior: the grid faces the viewer
        view.resetFocalPoint()
        view.resetCamera()
        if zoom != 1.0:
            cam = view.renderWindow().GetRenderers().GetFirstRenderer().GetActiveCamera()
            cam.Zoom(zoom)
            view.forceRender()


def browse_release(rel_dir, overview_dir, ct_cache, host="cluster.in.fit.cvut.cz", remote="wood-defect-seg",
                   start="overview"):
    if slicer is None:
        raise RuntimeError("This script must be run inside 3D Slicer.")
    b = Browser(rel_dir, overview_dir, ct_cache, host, remote)
    slicer.modules.woodBrowser = b                      # keep it alive (and reachable from the Python console)
    if start == "overview":
        b.overview()
    elif start in b.cases:
        for i in range(b.list.count):
            if b.list.item(i).data(qt.Qt.UserRole) == start:
                b.list.setCurrentRow(i)
        b.show_log()
    return b
