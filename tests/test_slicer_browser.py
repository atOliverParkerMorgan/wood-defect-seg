"""The pure parts of the 3D Slicer release browser (slicer/browse_release.py, slicer/overview_cache.py)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SITK = pytest.importorskip("SimpleITK")
ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "slicer" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


br = _load("browse_release")
oc = _load("overview_cache")


def test_read_volumes_keeps_logs_and_class_ids(tmp_path):
    p = tmp_path / "volumes.csv"
    p.write_text("name,kind,Background,Healthy wood,Knot,Rot,Bark,Crack,Insect damage,Ignore (partial scan)\n"
                 "DUB_1,log,10,80,4,2,10,3,1,5\n"
                 "dub_1_part0,gold,1,2,3,4,5,6,7,\n")
    vols = br.read_volumes(p)
    assert list(vols) == ["DUB_1"]
    assert vols["DUB_1"][3] == 2.0 and vols["DUB_1"][6] == 1.0 and vols["DUB_1"][7] == 5.0
    assert br.read_volumes(tmp_path / "missing.csv") == {}


def test_class_rows_percent_of_log_material():
    rows = dict((v, (cm3, pct)) for v, cm3, pct in br.class_rows({1: 80, 2: 4, 3: 2, 4: 10, 5: 3, 6: 1, 7: 500, 0: 9}))
    assert rows[1] == (80, 80.0)          # background and the ignored scan ends are not log material
    assert rows[3][1] == pytest.approx(2.0)
    assert br.class_rows({}) == [(v, 0.0, 0.0) for v in br.SHOWN]


def test_grid_shifts_do_not_overlap():
    bounds = [[-100 + i, 100 + i, -90, 90, -300 - 10 * i, 300] for i in range(25)]
    shifts, tops = br.grid_shifts(bounds, columns=11)
    boxes = [[b[0] + s[0], b[1] + s[0], b[2] + s[1], b[3] + s[1], b[4] + s[2], b[5] + s[2]] for b, s in zip(bounds, shifts)]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            assert not all(a[2 * k] < b[2 * k + 1] and b[2 * k] < a[2 * k + 1] for k in range(3))
    assert len(tops) == len(bounds)


def test_defect_text():
    p = {"name": "Rot", "extent_mm": [10, 12, 85.4], "approx_cm3": 3.21, "centre_ras": [1, 2, -314.2]}
    assert br.defect_text(p) == "Rot: 85 mm along the log, about 3.2 cm³ (at S -314)"


def _image(arr, spacing=(0.8, 0.8, 0.4), origin=(10.0, 20.0, -30.0)):
    img = SITK.GetImageFromArray(arr.astype(np.uint8))
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    return img


def test_reduce_keeps_the_rarest_class_in_a_block(tmp_path):
    arr = np.ones((10, 6, 6), np.uint8)          # wood
    arr[0, 0, 0] = 6                              # one insect voxel in the first block
    arr[9, 5, 5] = 4                              # one bark voxel in the last block
    src = tmp_path / "logs" / "X.seg.nrrd"
    src.parent.mkdir()
    SITK.WriteImage(_image(arr, spacing=(0.75, 0.75, 0.4)), str(src))
    oc.reduce(src, tmp_path / "X.nrrd")
    small = SITK.ReadImage(str(tmp_path / "X.nrrd"))
    a = SITK.GetArrayFromImage(small)
    assert small.GetSpacing() == pytest.approx((2.25, 2.25, 2.0))   # blocks of 3, 3, 5 voxels
    assert a[0, 0, 0] == 6 and a[-1, -1, -1] == 4 and (a == 1).sum() == a.size - 2


def test_index_to_ras_flips_lps():
    img = _image(np.zeros((4, 5, 6)))
    m = oc.index_to_ras(img)
    assert m @ np.array([0, 0, 0, 1.0]) == pytest.approx([-10.0, -20.0, -30.0, 1.0])
    assert m @ np.array([1, 2, 3, 1.0]) == pytest.approx([-10.8, -21.6, -28.8, 1.0])
    b = oc.ras_bounds(img)
    assert b == pytest.approx([-14.0, -10.0, -23.2, -20.0, -30.0, -28.8])


def test_defect_index_centres_lie_on_their_piece():
    arr = np.ones((40, 30, 30), np.uint8)
    yy, xx = np.mgrid[:30, :30]
    ring = (np.hypot(yy - 15, xx - 15) > 8) & (np.hypot(yy - 15, xx - 15) < 10)
    arr[5:35][:, ring] = 3                        # a hollow tube of rot: its centroid lies in the hole
    arr[2:6, 2:4, 2:4] = 5                        # a small crack
    img = _image(arr, spacing=(2.0, 2.0, 2.0), origin=(0.0, 0.0, 0.0))
    pieces = oc.defect_index(img)
    rot = [p for p in pieces if p["class"] == 3]
    assert len(rot) == 1 and rot[0]["extent_mm"][2] == pytest.approx(60.0)
    for p in pieces:
        r, a, s = p["centre_ras"]
        i = img.TransformPhysicalPointToIndex((-r, -a, s))
        assert arr[i[2], i[1], i[0]] == p["class"]


def test_host_env_drops_slicers_libraries():
    slicer_env = {"PATH": "/slicer/bin:/usr/bin", "LD_LIBRARY_PATH": "/slicer/lib/Slicer-5.12", "HOME": "/h",
                  "PYTHONHOME": "/slicer/python"}
    env = br.host_env(slicer_env)
    assert "LD_LIBRARY_PATH" not in env and "PYTHONHOME" not in env and env["HOME"] == "/h"
    env = br.host_env(slicer_env, startup={"PATH": "/usr/bin", "SSH_AUTH_SOCK": "/s"})
    assert env == {"PATH": "/usr/bin", "SSH_AUTH_SOCK": "/s", "HOME": "/h"}


def test_plane_fov_fits_the_log_and_keeps_the_view_shape():
    size = (200.0, 180.0, 600.0)                              # R, A, S: a log standing along S
    axial = [[-1, 0, 0], [0, 1, 0]]                            # red: R and A in the plane
    coronal = [[-1, 0, 0], [0, 0, 1]]                          # green: R and S
    w, h = br.plane_fov(size, axial, aspect=2.0, margin=1.0)
    assert (w, h) == (pytest.approx(360.0), pytest.approx(180.0))
    w, h = br.plane_fov(size, coronal, aspect=2.0, margin=1.0)
    assert (w, h) == (pytest.approx(1200.0), pytest.approx(600.0))
    assert w >= 200 and h >= 600


def test_scan_ends_and_partial_caps_follow_the_log():
    arr = np.zeros((20, 12, 12), np.uint8)
    arr[:, 3:9, 3:9] = 1                          # the log's outline: 6 x 6 voxels
    arr[:3] = 7                                    # partial scan at both ends, whole slices, air included
    arr[17:] = 7
    img = _image(arr, spacing=(2.0, 2.0, 2.0), origin=(0.0, 0.0, 10.0))
    assert oc.scan_ends(img) == [pytest.approx([9.0, 15.0]), pytest.approx([43.0, 49.0])]
    cap = oc.mesh_mask(arr, 7)
    assert cap[0].sum() == 36 and not cap[:, 0, 0].any()        # inside the outline only
    assert oc.scan_ends(_image(np.ones((5, 4, 4)))) == []
    assert br.ends_text([[9.0, 15.0]]) == ["Partial scan (not labelled): 6 mm of the log at S 9 to 15"]


def test_colours_crack_red_knot_orange_all_distinct():
    r, g, b = br.COLORS[5]                        # crack: red
    assert r > 0.8 and g < 0.2 and b < 0.2
    r, g, b = br.COLORS[2]                        # knot: orange
    assert r > 0.9 and 0.4 < g < 0.7 and b < 0.15
    cols = [br.COLORS[v] for v in (*br.SHOWN, br.PARTIAL)]
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            assert sum(abs(x - y) for x, y in zip(cols[i], cols[j])) > 0.3, (i, j)
    # the defects stand out on a dark CT hole: luminance well above black
    for v in (2, 3, 5, 6):
        r, g, b = br.COLORS[v]
        assert 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.2, v


def test_neighbour_wraps_round_the_list():
    cases = ["DUB_2", "DUB_4", "DUB_6"]
    assert br.neighbour(cases, "DUB_4", 1) == "DUB_6"
    assert br.neighbour(cases, "DUB_6", 1) == "DUB_2"
    assert br.neighbour(cases, "DUB_2", -1) == "DUB_6"
    assert br.neighbour(cases, None, 1) == "DUB_2" and br.neighbour(cases, None, -1) == "DUB_6"
    assert br.neighbour([], "DUB_2", 1) is None


def test_ct_window_presets():
    meta = {"window": [-679.0, 3.0], "wood": [-283.0, 192.0]}
    assert br.ct_window(meta, 0) == [-679.0, 3.0]
    lo, hi = br.ct_window(meta, 1)                 # the healthy wood's range, a quarter wider each side
    assert lo == pytest.approx(-283 - 0.25 * 475) and hi == pytest.approx(192 + 0.25 * 475)
    assert br.ct_window(meta, 2) is None           # automatic
    assert br.ct_window({"window": [-1, 1]}, 1) == [-1, 1]     # no wood range: the release's window
    assert br.ct_window({}, 0) is None
    assert len(br.CONTRAST) == 3


def test_part_path_is_per_program(tmp_path):
    dst = tmp_path / "DUB_2_0000.nii.gz"
    a, b = br.part_path(dst, "slicer11"), br.part_path(dst, "slicer12")
    assert a != b and a.parent == dst.parent and a.name.startswith(dst.name) and a.suffix == ".part"


def test_compare_layout_puts_the_ct_alone_above_the_labelled_views():
    import xml.etree.ElementTree as ET
    root = ET.fromstring(br.compare_layout_xml())
    rows = [[v for v in item.iter("view")] for item in root.findall("./item")]
    assert len(rows) == 2 and all(len(r) == 3 for r in rows)
    tags = [[v.get("singletontag") for v in r] for r in rows]
    assert tags == [["CTRed", "CTGreen", "CTYellow"], ["Red", "Green", "Yellow"]]
    orient = [[v.find("./property[@name='orientation']").text for v in r] for r in rows]
    assert orient[0] == orient[1] == ["Axial", "Coronal", "Sagittal"]


def test_union_bounds_skips_empty_ones():
    assert br.union_bounds([[0, 1, 0, 2, -5, 0], [-1, 0.5, 1, 3, -2, 4], [1, -1, 1, -1, 1, -1]]) == [-1, 1, 0, 3, -5, 4]
    assert br.union_bounds([[1, -1, 1, -1, 1, -1]]) is None and br.union_bounds([]) is None


def test_view_direction_turns_from_the_front():
    assert br.view_direction(0, 0) == pytest.approx((0.0, 1.0, 0.0))          # anterior
    x, y, z = br.view_direction(-30, 15)
    assert x < 0 < y and z == pytest.approx(np.sin(np.radians(15)))
    assert x * x + y * y + z * z == pytest.approx(1.0)


el = _load("edit_labels")


def test_edit_keys_are_class_ids_tools_and_ctrl_commands():
    assert el.key_action(ord("0")) == ("class", 0) and el.key_action(ord("6")) == ("class", 6)
    assert el.key_action(ord("7")) is None                           # no class 7 to give: the partial scan
    assert el.key_action(ord("P")) == ("tool", "Paint") and el.key_action(ord("C")) == ("tool", el.EFFECT_PIECE)
    assert el.key_action(el.KEY_ESCAPE) == ("tool", None) and el.key_action(el.KEY_SPACE) == ("space",)
    assert el.key_action(ord("Z"), ctrl=True) == ("undo",)
    assert el.key_action(ord("Z"), ctrl=True, shift=True) == ("redo",) == el.key_action(ord("Y"), ctrl=True)
    assert el.key_action(ord("S"), ctrl=True) == ("save",) and el.key_action(ord("W"), ctrl=True) == ("block",)
    assert el.key_action(ord("P"), ctrl=True) is None                # Ctrl + other keys stay Slicer's
    assert el.key_action(ord("1"), shift=True) is None and el.key_action(ord("1"), alt=True) is None
    assert el.key_action(ord("R")) is None and el.key_action(ord("F")) is None   # the slice views' own keys


def test_grey_ranges_from_the_logs_healthy_wood():
    wood, ct = [-286.0, 203.0], (-1024.0, 3071.0)
    assert el.grey_range("dark", wood, ct) == (-1024.0, -489.0)
    assert el.grey_range("wood", wood, ct) == (-489.0, -83.0)
    assert el.grey_range("bright", wood, ct) == (-184.5, 3071.0)
    assert el.grey_range(None, wood, ct) is None and el.grey_range("dark", None, ct) is None


def test_every_class_has_a_segment_and_only_choice():
    assert set(el.SEGMENT) == set(range(7)) and el.SEGMENT[3] == "Segment_3"
    assert [c for _, mode, c in el.ONLY if mode == el.INSIDE_ONE] == [1, 2, 3, 4, 5, 6]


def test_edit_layout_has_the_three_slice_views():
    xml = br.edit_layout_xml()
    assert all(f'singletontag="{n}"' in xml for n in ("Red", "Green", "Yellow")) and "vtkMRMLViewNode" not in xml
