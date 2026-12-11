"""All logs of a label release in 3D Slicer, started by ``scripts/slicer_all.sh``. How to use it: docs/SLICER.md.

A panel ("Wood defects", a tab beside Slicer's module panel) lists the logs of the release:

- **Overview**: every log's defects side by side in 3D, its name above it, from surfaces made once from 2 mm copies
  of the labels (``slicer/overview_cache.py``). Healthy wood is not drawn in 3D and the bark is see-through (its
  slider sets how much).
- **Show log** (or double-click a log): its labels at full resolution in the slice views, the CT underneath when it
  is cached locally, and its surfaces in 3D. The panel then lists the log's largest defect pieces; double-click one
  to centre the slice views and the 3D view on it.
- **Fetch CT**: copies the selected log's CT (~500 MB) from the cluster into the local cache, in the background.
  Show log on a log without a cached CT starts this by itself, and the CT appears in the open log when it arrives.
  Without a CT the slice views show the labels with the healthy wood faint, so the log's shape stays visible.
- **Classes**: a check box per class (shows or hides it in 2D and 3D), its colour, and its volume in the log (or in
  all logs), from the release's ``volumes.csv``.
- **Outline only**: draws the labels in the slice views as outlines, so the CT stays visible under them.
- **Partial scan (not labelled)**: the slices at the log's ends where the log enters or leaves the scanner's field of
  view (label 7) were cut from the labels. They show as a grey wash in the slice views, grey caps on the log in 3D
  (with a note), and a line per end at the top of the defect list.
- **Slices in 3D**: shows the three slice planes (with the CT on them) in the 3D view, beside the defect surfaces.
- Every view carries an R/A/S axes marker, and the slice views a millimetre ruler. Red cuts across the log, green
  and yellow along it.
- **Presentation mode**: hides Slicer's menus, toolbars and module panel and goes full screen (press again to undo).
- **Screenshot**: saves the view layout as a PNG under ``data/slicer_screenshots/``.

Class names and colours are the release's. The 3D surfaces come from 2 mm copies in which a block takes the class of
the defect it holds, so thin cracks and pinholes look thicker in 3D than they are; the slice views are exact.
"""
import csv
import json
import os
import shutil
import subprocess
import time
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
SHOWN = (1, 2, 3, 4, 5, 6)              # classes of the log material, with a check box and a share of the log
PARTIAL = 7                             # the partial scan at the log's ends, cut from the labels: shown in grey
PARTIAL_TEXT = "Partial scan (not labelled)"
PARTIAL_FILL = 0.5                      # its wash in the slice views (it covers whole slices, air included)
PARTIAL_OPACITY = 0.45                  # its caps in 3D
MATERIAL = (1, 2, 3, 4, 5, 6)           # what counts as the log for the percentages
MESH_CLASSES = (2, 3, 4, 5, 6, 7)       # surfaces made by overview_cache.py (no wood: it would hide the rest)
MESH_DIR = "meshes_v1"                  # overview_cache.MESH_VERSION
BARK_OPACITY = 0.25                     # bark in one log's 3D view
BARK_OVERVIEW = 0.10                    # bark in the overview, where 31 logs' bark would hide the defects
LIST_ORDER = (3, 5, 6, 2)               # defect list: rot, crack, insect, then knots
COLUMNS = 11
GAP_MM = 80.0
MIN_FREE_GB = 2.0
WOOD_FILL = 0.35                        # healthy wood's fill in the slice views, so labels and CT show through it
FETCH_POLL_MS = 1000


def host_env(environ, startup=None):
    """The environment for programs of the host system (ssh, scp, nmcli) started from inside Slicer.

    Slicer's launcher puts its own libraries first on LD_LIBRARY_PATH; its libgssapi_krb5.so.2 is older than the
    one the system's ssh is linked against, so ssh started with Slicer's environment fails ("undefined symbol:
    gss_release_buffer"). ``startup`` is the environment from before the launcher (slicer.util.startupEnvironment);
    without it the launcher's path variables are dropped."""
    if startup:
        env = dict(startup)
    else:
        env = {k: v for k, v in environ.items()
               if k not in ("LD_LIBRARY_PATH", "PYTHONHOME", "PYTHONPATH", "PYTHONNOUSERSITE", "QT_PLUGIN_PATH")}
    env.setdefault("HOME", environ.get("HOME", ""))
    env["PATH"] = env.get("PATH") or "/usr/local/bin:/usr/bin:/bin"
    return env


def plane_fov(size, columns, aspect, margin=1.05):
    """Field of view (width, height) in mm that shows a box of ``size`` (R, A, S extent) in a slice view.

    ``columns`` holds the slice's in-plane x and y axes in RAS (the first two columns of SliceToRAS); ``aspect`` is
    the view's width / height in pixels. The box fits whole, the view's shape kept."""
    w = sum(abs(columns[0][k]) * size[k] for k in range(3))
    h = sum(abs(columns[1][k]) * size[k] for k in range(3))
    w, h = max(w, h * aspect), max(h, w / aspect)
    return w * margin, h * margin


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


def read_volumes(path):
    """{case: {class id: cm3}} from a release's volumes.csv (logs only); {} when it is missing."""
    out = {}
    try:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("kind", "log") != "log":
                    continue
                out[row["name"]] = {v: float(row[n]) for v, n in NAMES.items() if row.get(n) not in (None, "")}
    except (OSError, KeyError, ValueError):
        return {}
    return out


def class_rows(volumes):
    """(class id, cm3, % of the log material) for the legend, from {class id: cm3}."""
    total = sum(volumes.get(v, 0.0) for v in MATERIAL)
    return [(v, volumes.get(v, 0.0), 100.0 * volumes.get(v, 0.0) / total if total else 0.0) for v in SHOWN]


def defect_text(p):
    """One line of the defect list for a piece of overview_cache.defect_index."""
    along = p["extent_mm"][2]
    return f"{p['name']}: {along:.0f} mm along the log, about {p['approx_cm3']:.1f} cm³ (at S {p['centre_ras'][2]:.0f})"


def ends_text(ends):
    """Lines of the defect list for the partial scan at the log's ends ([[s_from, s_to], ...] in mm)."""
    return [f"{PARTIAL_TEXT}: {hi - lo:.0f} mm of the log at S {lo:.0f} to {hi:.0f}" for lo, hi in ends]


def grid_shifts(bounds, columns=COLUMNS, gap=GAP_MM):
    """Translations that set logs with RAS bounds side by side, rows down along S, as seen from the front.

    Seen from the front (anterior), screen right is L (smaller R), so columns run toward smaller R. Returns the
    shift per log and the point above each log for its name."""
    width = max(b[1] - b[0] for b in bounds) + gap
    height = max(b[5] - b[4] for b in bounds) + gap * 2
    front = max(b[3] - b[2] for b in bounds) / 2.0 + 30.0
    shifts, tops = [], []
    for i, b in enumerate(bounds):
        row, col = divmod(i, columns)
        shifts.append((-col * width - b[1], -(b[2] + b[3]) / 2.0, -row * height - b[4]))
        tops.append((-col * width - (b[1] - b[0]) / 2.0, front, -row * height + (b[5] - b[4]) + 35.0))
    return shifts, tops


class Browser:
    def __init__(self, rel_dir, overview_dir, ct_cache, host, remote, fetch=True):
        self.rel = Path(rel_dir)
        self.ov = Path(overview_dir)
        self.ct_cache = Path(ct_cache)
        self.host, self.remote = host, remote
        self.cases = sorted(p.name[: -len(".seg.nrrd")] for p in (self.rel / "logs").glob("*.seg.nrrd"))
        self.cases.sort(key=lambda c: (int("".join(ch for ch in c.split("_")[-1] if ch.isdigit()) or 0), c))
        segs = sorted((self.rel / "logs").glob("*.seg.nrrd"))
        self.colors = _header_colors(segs[0]) if segs else dict(COLORS)
        self.volumes = read_volumes(self.rel / "volumes.csv")
        self.shots = self.rel.parent.parent / "slicer_screenshots"
        self.segs, self.models = [], []          # models: (class id, model node)
        self.notes = []                          # 3D notes on the partial scan
        self.current = None                      # the log shown, or None for the overview
        self.presenting = False
        self.auto_fetch = fetch                  # Show log fetches a missing CT (off with OFFLINE=1)
        self.fetches = {}                        # case: (process, part file, started)
        self._ui()

    # ---- panel ------------------------------------------------------------------------------------------------
    def _ui(self):
        w = qt.QWidget()
        lay = qt.QVBoxLayout(w)
        lay.addWidget(qt.QLabel(f"<b>{self.rel.name}</b> · {len(self.cases)} logs"))
        self.list = qt.QListWidget()
        for c in self.cases:
            item = qt.QListWidgetItem(self._list_text(c))
            item.setData(qt.Qt.UserRole, c)
            self.list.addItem(item)
        self.list.connect("itemDoubleClicked(QListWidgetItem*)", lambda item: self.show_log())
        lay.addWidget(self.list, 2)
        row = qt.QHBoxLayout()
        for text, fn, tip in (("Overview", self.overview, "All logs side by side in 3D"),
                              ("Show log", self.show_log, "The selected log: labels on the CT, and in 3D"),
                              ("Fetch CT", self.fetch_ct, "Copy the selected log's CT (~500 MB) from the cluster")):
            b = qt.QPushButton(text)
            b.toolTip = tip
            b.connect("clicked()", fn)
            row.addWidget(b)
        lay.addLayout(row)

        box = qt.QGroupBox("Classes")
        grid = qt.QGridLayout(box)
        self.checks, self.vol_labels = {}, {}
        for r, v in enumerate(SHOWN):
            sw = qt.QLabel()
            sw.setFixedSize(14, 14)
            rgb = ",".join(str(int(round(255 * c))) for c in self.colors.get(v, COLORS[v]))
            sw.styleSheet = f"background-color: rgb({rgb}); border: 1px solid #444;"
            cb = qt.QCheckBox(NAMES[v])
            cb.checked = v != 1
            cb.connect("toggled(bool)", lambda _: self._visibility())
            vl = qt.QLabel("")
            vl.alignment = qt.Qt.AlignRight | qt.Qt.AlignVCenter
            grid.addWidget(sw, r, 0)
            grid.addWidget(cb, r, 1)
            grid.addWidget(vl, r, 2)
            self.checks[v], self.vol_labels[v] = cb, vl
        self.checks[1].toolTip = "Healthy wood fills the log: shown in the slice views only"
        r = len(SHOWN)
        sw = qt.QLabel()
        sw.setFixedSize(14, 14)
        rgb = ",".join(str(int(round(255 * c))) for c in self.colors.get(PARTIAL, COLORS[PARTIAL]))
        sw.styleSheet = f"background-color: rgb({rgb}); border: 1px dashed #222;"
        cb = qt.QCheckBox(PARTIAL_TEXT)
        cb.checked = True
        cb.toolTip = ("The slices at the log's ends where the log enters or leaves the scanner's field of view: cut "
                      "from the labels (label 7). Grey wash in the slice views, grey caps in 3D")
        cb.connect("toggled(bool)", lambda _: self._visibility())
        vl = qt.QLabel("")
        vl.alignment = qt.Qt.AlignRight | qt.Qt.AlignVCenter
        grid.addWidget(sw, r, 0)
        grid.addWidget(cb, r, 1)
        grid.addWidget(vl, r, 2)
        self.checks[PARTIAL], self.vol_labels[PARTIAL] = cb, vl
        self.vol_title = qt.QLabel("")
        grid.addWidget(self.vol_title, len(SHOWN) + 1, 0, 1, 3)
        lay.addWidget(box)

        opt = qt.QHBoxLayout()
        self.outline = qt.QCheckBox("Outline only")
        self.outline.toolTip = "Labels as outlines in the slice views, the CT visible under them"
        self.outline.connect("toggled(bool)", lambda _: self._visibility())
        opt.addWidget(self.outline)
        self.planes = qt.QCheckBox("Slices in 3D")
        self.planes.toolTip = "Show the three slice planes, with the CT on them, in the 3D view"
        self.planes.connect("toggled(bool)", lambda _: self._planes())
        opt.addWidget(self.planes)
        opt.addWidget(qt.QLabel("Bark"))
        self.bark_opacity = qt.QSlider(qt.Qt.Horizontal)
        self.bark_opacity.minimum, self.bark_opacity.maximum = 0, 100
        self.bark_opacity.value = int(BARK_OPACITY * 100)
        self.bark_opacity.toolTip = "How opaque the bark is in 3D"
        self.bark_opacity.connect("valueChanged(int)", lambda _: self._visibility())
        opt.addWidget(self.bark_opacity)
        lay.addLayout(opt)

        lay.addWidget(qt.QLabel("Largest defect pieces (double-click to go there):"))
        self.defects = qt.QListWidget()
        self.defects.connect("itemDoubleClicked(QListWidgetItem*)", self._jump)
        lay.addWidget(self.defects, 1)

        row = qt.QHBoxLayout()
        self.present_btn = qt.QPushButton("Presentation mode")
        self.present_btn.toolTip = "Hide Slicer's menus, toolbars and module panel; full screen"
        self.present_btn.connect("clicked()", self.toggle_presentation)
        shot = qt.QPushButton("Screenshot")
        shot.toolTip = "Save the views as a PNG under data/slicer_screenshots/"
        shot.connect("clicked()", self.screenshot)
        row.addWidget(self.present_btn)
        row.addWidget(shot)
        lay.addLayout(row)

        self.status = qt.QLabel("")
        self.status.wordWrap = True
        lay.addWidget(self.status)

        mw = slicer.util.mainWindow()
        dock = qt.QDockWidget("Wood defects")
        dock.objectName = "WoodDefectsDock"
        dock.setWidget(w)
        mw.addDockWidget(qt.Qt.LeftDockWidgetArea, dock)
        panel = mw.findChild(qt.QDockWidget, "PanelDockWidget")
        if panel is not None:
            mw.tabifyDockWidget(panel, dock)       # a tab of its own, full height, beside Slicer's modules
        dock.show()
        qt.QTimer.singleShot(0, dock.raise_)
        self.dock = dock
        self._legend()

    def _list_text(self, case):
        return case + ("   (CT cached)" if self._ct_path(case).exists() else "")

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

    def _legend(self):
        """Volumes per class: of the log shown, or summed over all logs in the overview."""
        if self.current is not None:
            vols, title = self.volumes.get(self.current, {}), f"{self.current}: cm³ and % of the log"
        else:
            vols = {}
            for case_vols in self.volumes.values():
                for v, cm3 in case_vols.items():
                    vols[v] = vols.get(v, 0.0) + cm3
            title = f"All {len(self.volumes)} logs: cm³ and % of the material"
        if not vols:
            self.vol_title.text = "(volumes.csv not found: run scripts/slicer_all.sh again)"
            for v in self.vol_labels:
                self.vol_labels[v].text = ""
            return
        self.vol_title.text = title
        for v, cm3, pct in class_rows(vols):
            self.vol_labels[v].text = f"{cm3:,.1f}  ({pct:.2f} %)" if pct < 1 else f"{cm3:,.0f}  ({pct:.1f} %)"
        cut = vols.get(PARTIAL, 0.0)
        self.vol_labels[PARTIAL].text = f"{cut:,.0f} (scanned, cut)" if cut else "none"

    # ---- data -------------------------------------------------------------------------------------------------
    def _meta(self, case):
        p = self.rel / "provenance" / case / "meta.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def _index(self, case):
        p = self.ov / "index" / f"{case}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def _ct_path(self, case):
        return self.ct_cache / f"{case}_0000.nii.gz"

    def fetch_ct(self, case=None):
        """Copy a log's CT from the cluster in the background; it is added to the open log when it arrives."""
        case = case or self._selected()
        if case is None:
            return
        dst = self._ct_path(case)
        if dst.exists():
            self._say(f"{case}: CT already cached ({dst}).")
            return
        if case in self.fetches:
            self._say(f"{case}: the CT is already being copied.")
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
        part = dst.with_name(dst.name + ".part")
        part.unlink(missing_ok=True)
        startup = None
        try:
            startup = slicer.util.startupEnvironment()
        except Exception:                        # older Slicer: host_env drops the launcher's paths instead
            pass
        script = ('command -v nmcli >/dev/null && nmcli connection up fit-vpn >/dev/null 2>&1; '
                  'exec scp -q -o BatchMode=yes -o ConnectTimeout=15 "$1" "$2"')
        proc = subprocess.Popen(["bash", "-c", script, "fetch", f"{self.host}:{self.remote}/{ct}", str(part)],
                                env=host_env(os.environ, startup), stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.fetches[case] = (proc, part, time.time())
        self._set_list_text(case)
        self._say(f"{case}: copying the CT from the cluster (~500 MB, VPN) in the background ...")
        if not hasattr(self, "_fetch_timer"):
            self._fetch_timer = qt.QTimer()
            self._fetch_timer.setInterval(FETCH_POLL_MS)
            self._fetch_timer.connect("timeout()", self._poll_fetches)
        self._fetch_timer.start()

    def _poll_fetches(self):
        for case, (proc, part, t0) in list(self.fetches.items()):
            if proc.poll() is None:
                mb = part.stat().st_size / 1e6 if part.exists() else 0.0
                self._set_list_text(case, f"(fetching CT: {mb:.0f} MB)")
                if case == self.current:
                    self.status.text = f"{case}: copying the CT, {mb:.0f} MB of ~500 MB ({time.time() - t0:.0f} s)"
                continue
            del self.fetches[case]
            err = (proc.stderr.read() if proc.stderr else "").strip()
            if proc.returncode or not part.exists():
                part.unlink(missing_ok=True)
                self._set_list_text(case)
                self._say(f"{case}: copying the CT failed ({err[:300] or f'exit {proc.returncode}'}). "
                          "Is the VPN up? Press Fetch CT to try again.")
                continue
            part.replace(self._ct_path(case))
            self._set_list_text(case)
            if case == self.current:
                self._add_ct(case)
                self._say(f"{case}: CT added; the slice views show the labels on it (Outline only shows the CT "
                          "under them).")
            else:
                self._say(f"{case}: CT cached. Press Show log.")
        if not self.fetches:
            self._fetch_timer.stop()

    def _set_list_text(self, case, extra=None):
        for i in range(self.list.count):
            item = self.list.item(i)
            if item.data(qt.Qt.UserRole) == case:
                item.setText(f"{case}   {extra}" if extra else self._list_text(case))

    # ---- views ------------------------------------------------------------------------------------------------
    def _visibility(self):
        on = {v: self.checks[v].checked for v in self.checks}
        for seg_node in self.segs:
            if not slicer.mrmlScene.IsNodePresent(seg_node):
                continue
            seg = seg_node.GetSegmentation()
            disp = seg_node.GetDisplayNode()
            disp.SetVisibility2DFill(not self.outline.checked)
            disp.SetVisibility2DOutline(True)
            for v, name in NAMES.items():
                sid = seg.GetSegmentIdBySegmentName(name)
                if sid:
                    disp.SetSegmentVisibility(sid, on.get(v, False))
                    if v == 1:
                        disp.SetSegmentOpacity2DFill(sid, WOOD_FILL)
                    elif v == PARTIAL:
                        disp.SetSegmentOpacity2DFill(sid, PARTIAL_FILL)
        bark = self.bark_opacity.value / 100.0
        for v, model in self.models:
            if not slicer.mrmlScene.IsNodePresent(model):
                continue
            d = model.GetDisplayNode()
            d.SetVisibility(on.get(v, False) and (v != 4 or bark > 0))
            if v == 4:
                d.SetOpacity(bark)
            elif v == PARTIAL:
                d.SetOpacity(PARTIAL_OPACITY)
        for node in self.notes:
            if slicer.mrmlScene.IsNodePresent(node):
                node.GetDisplayNode().SetVisibility(on.get(PARTIAL, False))

    def _clear(self):
        slicer.mrmlScene.Clear(0)
        self.segs, self.models, self.notes = [], [], []
        self.defects.clear()

    def _load_models(self, case, transform=None):
        """The log's class surfaces as model nodes (3D only), optionally under a transform. False if none exist."""
        found = False
        for v in MESH_CLASSES:
            path = self.ov / MESH_DIR / f"{case}_{v}.vtp"
            if not path.exists():
                continue
            reader = vtk.vtkXMLPolyDataReader()
            reader.SetFileName(str(path))
            reader.Update()
            model = slicer.modules.models.logic().AddModel(reader.GetOutput())   # RAS points: no conversion
            model.SetName(f"{case} {NAMES[v]}")
            d = model.GetDisplayNode()
            d.SetColor(*self.colors.get(v, COLORS[v]))
            d.SetVisibility2D(False)
            d.SetScalarVisibility(False)
            if transform is not None:
                model.SetAndObserveTransformNodeID(transform.GetID())
            self.models.append((v, model))
            found = True
        return found

    def _meshes_missing(self):
        return [c for c in self.cases if not (self.ov / MESH_DIR / f"{c}.done").exists()]

    def show_log(self):
        case = self._selected()
        if case is None:
            return
        self._clear()
        self.current = case
        self._say(f"{case}: loading the labels ...")
        seg = slicer.util.loadSegmentation(str(self.rel / "logs" / f"{case}.seg.nrrd"))
        seg.SetName(f"{case} labels")
        # full resolution in the slice views; 3D from the precomputed surfaces (surfaces of a whole log at full
        # resolution take more memory than a laptop has)
        seg.GetDisplayNode().SetVisibility3D(False)
        self.segs.append(seg)
        ct_path = self._ct_path(case)
        has_ct = ct_path.exists()
        self.checks[1].checked = not has_ct          # without a CT the faint healthy wood shows the log's shape
        has3d = self._load_models(case)
        self.bark_opacity.value = int(BARK_OPACITY * 100)
        self._visibility()
        self._legend()
        index = self._index(case)
        pieces = (index or {}).get("defects", [])
        ends = (index or {}).get("ends_s", [])
        b = (index or {}).get("bounds_ras")
        if ends and b:
            grey = self.colors.get(PARTIAL, COLORS[PARTIAL])
            note = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "partial scan")
            nd = note.GetDisplayNode()
            nd.SetTextScale(2.5)
            nd.SetGlyphScale(0.01)
            nd.SetOccludedVisibility(True)
            nd.SetVisibility2D(False)
            nd.SetSelectedColor(*grey)
            nd.SetColor(*grey)
            note.SetLocked(True)
            nd.SetVisibility(self.checks[PARTIAL].checked)
            self.notes.append(note)
            for (lo, hi), text in zip(ends, ends_text(ends)):
                centre = ((b[0] + b[1]) / 2.0, (b[2] + b[3]) / 2.0, (lo + hi) / 2.0)
                note.AddControlPoint(vtk.vtkVector3d(b[0] - 15.0, centre[1], centre[2]),
                                     f"partial scan, not labelled ({hi - lo:.0f} mm)")
                item = qt.QListWidgetItem(text)
                item.setData(qt.Qt.UserRole, json.dumps([PARTIAL, *centre]))
                item.setForeground(qt.QBrush(qt.QColor(*(int(255 * c) for c in grey))))
                item.setToolTip("Where the log enters or leaves the scanner's field of view: cut from the labels")
                self.defects.addItem(item)
        rank = {v: i for i, v in enumerate(LIST_ORDER)}
        for p in sorted(pieces, key=lambda p: (rank.get(p["class"], 99), -p["blocks"])):
            item = qt.QListWidgetItem(defect_text(p))
            item.setData(qt.Qt.UserRole, json.dumps([p["class"]] + p["centre_ras"]))
            rgb = self.colors.get(p["class"], COLORS[p["class"]])
            item.setForeground(qt.QBrush(qt.QColor(*(int(255 * c) for c in rgb))))
            self.defects.addItem(item)
        slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
        slicer.app.processEvents()                   # the slice views get their size before they are fitted
        self._decorate_views()
        if has_ct:
            self._add_ct(case)
        else:
            self._fit_slices_to_labels()
        self._planes()
        self._reset_3d()
        notes = []
        if not has_ct:
            if case in self.fetches:
                notes.append("its CT is being copied and appears when it arrives")
            elif self.auto_fetch:
                notes.append("fetching its CT, it appears when it arrives")
            else:
                notes.append("no CT cached (Fetch CT to see it)")
        if not has3d:
            notes.append("no 3D surfaces (run scripts/slicer_all.sh --prepare)")
        self._say(f"{case}: labels at full resolution in the slice views (red across the log, green and yellow "
                  "along it), surfaces from the 2 mm copy in 3D" + (f"; {', '.join(notes)}" if notes else "") + ".")
        if not has_ct and self.auto_fetch and case not in self.fetches:
            msg = self.status.text
            self.fetch_ct(case)
            if case in self.fetches:
                self.status.text = msg

    def _add_ct(self, case):
        """Load the log's cached CT under its labels in the slice views, windowed as in the release."""
        ct = slicer.util.loadVolume(str(self._ct_path(case)))
        ct.SetName(f"{case} CT")
        window = self._meta(case).get("window")
        if window:
            d = ct.GetDisplayNode()
            d.SetAutoWindowLevel(False)
            d.SetWindowLevelMinMax(*window)
        if self.segs:
            self.segs[0].SetReferenceImageGeometryParameterFromVolumeNode(ct)
        self.checks[1].checked = False               # the CT shows the wood now
        slicer.util.setSliceViewerLayers(background=ct, fit=True)
        self._planes()

    def _fit_slices_to_labels(self):
        """Centre the slice views on the log and fit it whole (resetSliceViews fits only to a volume)."""
        if not self.segs:
            return
        b = [0.0] * 6
        self.segs[0].GetRASBounds(b)
        if b[1] <= b[0]:
            return
        centre = [(b[2 * k] + b[2 * k + 1]) / 2.0 for k in range(3)]
        size = [b[2 * k + 1] - b[2 * k] for k in range(3)]
        slicer.vtkMRMLSliceNode.JumpAllSlices(slicer.mrmlScene, *centre, slicer.vtkMRMLSliceNode.CenteredJumpSlice)
        lm = slicer.app.layoutManager()
        for name in lm.sliceViewNames():
            node = lm.sliceWidget(name).mrmlSliceNode()
            m = node.GetSliceToRAS()
            cols = [[m.GetElement(r, c) for r in range(3)] for c in (0, 1)]
            dims = node.GetDimensions()
            fov = node.GetFieldOfView()
            w, h = plane_fov(size, cols, dims[0] / max(dims[1], 1))
            node.SetFieldOfView(w, h, fov[2])

    def _decorate_views(self):
        """An R/A/S axes marker in every view and a millimetre ruler in the slice views."""
        for vn in slicer.util.getNodesByClass("vtkMRMLAbstractViewNode"):
            vn.SetOrientationMarkerType(slicer.vtkMRMLAbstractViewNode.OrientationMarkerTypeAxes)
            vn.SetOrientationMarkerSize(slicer.vtkMRMLAbstractViewNode.OrientationMarkerSizeSmall)
            if vn.IsA("vtkMRMLSliceNode"):
                vn.SetRulerType(slicer.vtkMRMLAbstractViewNode.RulerTypeThin)

    def _planes(self):
        on = self.current is not None and self.planes.checked
        for node in slicer.util.getNodesByClass("vtkMRMLSliceNode"):
            node.SetSliceVisible(on)

    def overview(self):
        missing = self._meshes_missing()
        if missing:
            self._say(f"No 3D surfaces for {', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}: "
                      "run scripts/slicer_all.sh --prepare.")
            return
        self._clear()
        self.current = None
        cases = [c for c in self.cases if self._index(c)]
        bounds = [self._index(c)["bounds_ras"] for c in cases]
        shifts, tops = grid_shifts(bounds)
        names = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "log names")
        nd = names.GetDisplayNode()
        nd.SetTextScale(3.0)
        nd.SetGlyphScale(0.01)
        nd.SetOccludedVisibility(True)
        nd.SetVisibility2D(False)
        names.SetLocked(True)
        self._say(f"Overview: loading {len(cases)} logs ...")
        with slicer.util.RenderBlocker():           # one render at the end, not one per model
            for case, shift, top in zip(cases, shifts, tops):
                t = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode", f"{case} place")
                m = vtk.vtkMatrix4x4()
                for k in range(3):
                    m.SetElement(k, 3, shift[k])
                t.SetMatrixTransformToParent(m)
                self._load_models(case, t)
                names.AddControlPoint(vtk.vtkVector3d(*top), case)
            self.bark_opacity.value = int(BARK_OVERVIEW * 100)
            self._visibility()
        self._legend()
        slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUp3DView)
        self._decorate_views()
        self._planes()
        self._reset_3d(front=True, zoom=1.6)
        self._say(f"Overview of {len(cases)} logs: knots, rot, cracks and insect damage, the bark see-through. "
                  "Rotate with the left mouse button, zoom with the wheel or right button, pan with the middle "
                  "button; double-click a log in the list for it alone.")

    def _snap(self, cls, ras, reach_mm=4.0):
        """The full-resolution voxel of class cls nearest to ras (RAS), within reach_mm; ras itself if none.

        The index comes from 2 mm copies, where a block takes a defect's class when it holds a single voxel of it, so
        a listed centre can sit on wood beside the defect."""
        import numpy as np
        try:
            seg = self.segs[0]
            sid = seg.GetSegmentation().GetSegmentIdBySegmentName(NAMES[cls])
            label = seg.GetSegmentation().GetSegment(sid).GetLabelValue()
            image = seg.GetBinaryLabelmapInternalRepresentation(sid)
            arr = slicer.util.arrayFromSegmentInternalBinaryLabelmap(seg, sid)        # k, j, i over the extent
            w2i, i2w = vtk.vtkMatrix4x4(), vtk.vtkMatrix4x4()
            image.GetWorldToImageMatrix(w2i)
            image.GetImageToWorldMatrix(i2w)
            ext = image.GetExtent()
            p = w2i.MultiplyPoint((*ras, 1.0))
            c = np.array([p[2] - ext[4], p[1] - ext[2], p[0] - ext[0]])            # k, j, i in the array
            sp = np.array(image.GetSpacing())[::-1]
            r = np.ceil(reach_mm / sp).astype(int)
            lo = np.maximum(np.round(c).astype(int) - r, 0)
            hi = np.minimum(np.round(c).astype(int) + r + 1, arr.shape)
            hits = np.argwhere(arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] == label) + lo
            if not len(hits):
                return ras
            k, j, i = hits[np.argmin((((hits - c) * sp) ** 2).sum(1))]
            q = i2w.MultiplyPoint((i + ext[0], j + ext[2], k + ext[4], 1.0))
            return q[:3]
        except Exception as e:                       # never let a failed snap stop the jump
            print(f"snap skipped: {e}")
            return ras

    def _jump(self, item):
        cls, r, a, s = json.loads(item.data(qt.Qt.UserRole))
        if self.segs:
            r, a, s = self._snap(cls, (r, a, s))
        slicer.vtkMRMLSliceNode.JumpAllSlices(slicer.mrmlScene, r, a, s, slicer.vtkMRMLSliceNode.CenteredJumpSlice)
        cross = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLCrosshairNode")
        if cross is not None:
            cross.SetCrosshairRAS(r, a, s)
            cross.SetCrosshairMode(slicer.vtkMRMLCrosshairNode.ShowSmallBasic)
        view = slicer.app.layoutManager().threeDWidget(0)
        cam = slicer.modules.cameras.logic().GetViewActiveCameraNode(view.mrmlViewNode())
        if cam is not None:
            cam.SetFocalPoint(r, a, s)
        self._say(f"Centred on {item.text()}")

    def _reset_3d(self, front=False, zoom=1.0):
        widget = slicer.app.layoutManager().threeDWidget(0)
        vn = widget.mrmlViewNode()
        vn.SetBoxVisible(False)
        vn.SetAxisLabelsVisible(False)
        vn.SetUseDepthPeeling(True)             # see-through bark drawn correctly over the defects
        view = widget.threeDView()
        if front:
            view.lookFromAxis(5)                # ctkAxesWidget.Anterior: the grid faces the viewer
        view.resetFocalPoint()
        view.resetCamera()
        if zoom != 1.0:
            cam = view.renderWindow().GetRenderers().GetFirstRenderer().GetActiveCamera()
            cam.Zoom(zoom)
            view.forceRender()

    # ---- presenting -------------------------------------------------------------------------------------------
    def toggle_presentation(self):
        self.presenting = not self.presenting
        show = not self.presenting
        mw = slicer.util.mainWindow()
        slicer.util.setToolbarsVisible(show)
        slicer.util.setMenuBarsVisible(show)
        slicer.util.setStatusBarVisible(show)
        slicer.util.setPythonConsoleVisible(False)
        panel = mw.findChild(qt.QDockWidget, "PanelDockWidget")
        if panel is not None:
            panel.setVisible(show)
        self.dock.show()
        if self.presenting:
            mw.showFullScreen()
            self.present_btn.text = "Leave presentation mode"
        else:
            mw.showMaximized()
            self.present_btn.text = "Presentation mode"
            if panel is not None:
                mw.tabifyDockWidget(panel, self.dock)
                qt.QTimer.singleShot(0, self.dock.raise_)

    def screenshot(self):
        self.shots.mkdir(parents=True, exist_ok=True)
        what = self.current or "overview"
        path = self.shots / f"{self.rel.name.replace('final_labels_', '')}_{what}_{time.strftime('%Y%m%d-%H%M%S')}.png"
        slicer.util.forceRenderAllViews()
        slicer.app.layoutManager().viewport().grab().save(str(path))
        self._say(f"Saved {path}")


def browse_release(rel_dir, overview_dir, ct_cache, host="cluster.in.fit.cvut.cz", remote="wood-defect-seg",
                   start="overview", fetch=True):
    if slicer is None:
        raise RuntimeError("This script must be run inside 3D Slicer.")
    b = Browser(rel_dir, overview_dir, ct_cache, host, remote, fetch)
    slicer.modules.woodBrowser = b                      # keep it alive (and reachable from the Python console)
    if start == "overview":
        b.overview()
    elif start in b.cases:
        for i in range(b.list.count):
            if b.list.item(i).data(qt.Qt.UserRole) == start:
                b.list.setCurrentRow(i)
        b.show_log()
    return b
