"""The user's pins as local corrections: the last labelling step before label 7 (review 2, 2026-10-27).

On the review page of 2026-10-26 the user pinned 504 spots on 28 logs, each with the class it should be (or a comment
Claude reads as one: `targets`), and asked for fixes by hand where a rule cannot do them ("if this or anything else is too
hard to do algorithmically do the fixes manually"). The rules of the review run fix the patterns; this step makes every
pin hold, with a correction of the structure the pin sits on, not of one voxel:

- Bark (from wood or knot): tissue from the surface down to the pin's depth (plus MARGIN_MM), within R_BARK_MM of the
  pin in the cross-section; from Background on material (a loose bark plate): the material piece at the pin;
- Healthy wood from Bark: bark from the pin's depth (minus MARGIN_MM) down, within R_BARK_MM;
- Insect damage, Crack, Rot on a defect piece (crack, insect, rot or air): that piece at the pin, within R_HOLE_MM,
  R_CRACK_MM or R_ROT_MM (a crack in air: only the air inside the local outline of the log, the mouth of the split);
- Insect damage, Crack on tissue: the voxels darker than the tissue around the pin (darkness at least DARK, DARK_CRACK
  for a crack's faint line, against the median of the window's tissue: a thin crack in a bright knot is dark there, dark
  bark is not) connected to the darkest voxel within SEED_VOX of the pin; at most CAP_VOX, else only those within
  R_CAP_MM of the pin; an insect pin also takes a small crack speck (SPECK_VOX) beside it;
- Rot on tissue: the darker-than-wood voxels (ROT_DARK) connected to the pin within R_ROT_MM, closed with a
  CLOSE_MM ball (the walls between the voids of cubical rot are rot too: DUB_36);
- Knot (from wood): the voxels at least as bright as the pin's neighbourhood less KNOT_TOL connected to it, R_KNOT_MM;
  a Knot drawing or pin with `scope: "log"` (the user asks for "the same problem elsewhere in this log", or Claude
  read it in the note) is then followed along the log through its bright tissue (`grow_knot`, KNOT_GROW_MM; round 5,
  DUB_36 #89 "fix in all other frames");
- Healthy wood from knot, crack, rot or insect: the piece of that class at the pin within R_PIECE_MM (material only;
  air becomes Background); from Background: the air within R_AIR_MM (the user calls it wood);
- Background from tissue or a defect: air within R_AIR_MM (below the air threshold plus BG_TOL of the way to wood: the
  gap between bark plates is partial volume).

A pin holds when its class lies on its voxel or a neighbour in the cross-section (the user clicked on a structure a
voxel or two wide). When the rule leaves a pin not holding (a faint line, a click beside a hole):
- Crack: per slice, the darkest path from the pin to the nearest crack (or the air outside the log) within R_PATH_MM,
  kept on the pin's slice and on others when it runs darker than PATH_B of the tissue;
- Insect damage beside a crack (within SEED_VOX): that crack's voxels within R_CAP_MM (DUB_14: "not exactly a crack");
- Background on tissue: the voxels darker than the tissue around the pin (DARK_CRACK, a gap between bark plates);
- then, if it still does not hold, a manual patch: the pin's voxel and its neighbours (3 x 3 x 3) take the class.

A stroke (a drag on the page, `stroke`: the voxels [x, y] along it on the pin's slice) is every STROKE_STEP-th of its
voxels as a pin of its own (`stroke_of` in the record). Since 2026-10-28 a drawn pin has `parts` instead: lines (as a
stroke) and areas (`fill`: a drag that came back to its start, the user's "make a circle and fill in the inner"), on the
pin's slice and *half* slices each way (Healthy wood, Bark) or at most AREA_SLICES (the other classes) (`fill_of` in
the record). The user drew with a slippery mouse ("my drawing may be a bit imprecise", 2026-10-28): an area's outline
overshoots into the air outside the log and into the structures next to it, so the area says what lies inside it and the
CT says which voxels (`paint`). Clear air (below the midpoint of air and the air threshold) never becomes tissue:
- Healthy wood: knot, rot and Background tissue inside the log become wood, and crack or insect voxels that are plainly
  tissue (above the air threshold); bark is the bark layer's (`bark.refine` moves the line to the area). Dim tissue joined
  to the log counts as inside where the log's mask leaves it out (DUB_16 #46: a wedge at a crack's mouth, darker than
  the air threshold in part);
- Bark: knot and Background material (a loose plate outside the log) become bark; wood is the layer's: with the layer
  given, wood it calls bark is bark (DUB_13 #16: on a log split in two, `background` gives the split-off half's layer
  bark back to its earlier label, also where the area moved the layer);
- Knot: tissue inside the log (wood, bark, Background, thin crack lines in the knot); rot in the knot stays rot;
- Rot: the voxels darker than the wood by ROT_DARK (air in them too), or all of the area inside the log when less than
  ROT_SHARE of it is darker (wet decay);
- Insect damage, Crack: the voxels darker than the wood (DARK, DARK_CRACK), Insect with its one-voxel rim inside the
  area; a crack takes the air between its lips outside the log too (the mouth of a split);
- Background: the clear air.
Where the CT shows nothing to follow on the pin's slice (a speck the user saw), the area there takes the class.
A line of a drawn pin (`parts`, not the earlier page's `stroke`) traces a structure, so its points are not clicks of
their own (the full run of 2026-10-29: windows made for one click, every second voxel of a line, grew knot around knot
lines, painted bark into the wood under bark lines where the log mask is full of holes, and patches of bark in the air
where a line ran out of the log): Knot and Rot take their voxels within LINE_R_MM of the line, bark included (the user
drew them there); Bark and Healthy wood across the bark line are the bark layer's (`bark.refine` takes the bark down to
the line); a Crack line on air takes the clear air within LINE_R_MM inside the log's outline over R_MOUTH_MM (a line
drawn out to the surface: the mouth, also where dim tissue beside it cuts the mouth out of the log's mask and a click's
window sees one side of it, DUB_16 #35/#47, DUB_4 #43), and the same where its point is already Crack (since
2026-11-12: the line takes the same air whichever label its point landed on); the other rules are those of a click;
no patch. The pins read the labels without the crack mouths (`apply(mouths=...)`), as the user saw them.
Since 2026-11-08 the page also takes drawings on 16 planes along the log, through its axis every 11.25 degrees (the
user's request to "label along the y and z axis"; `radial`, view "radial" with `plane`): a point [s, z] lies s voxels
from the axis along the plane's direction on slice z. Such a drawing reaches RADIAL_W_MM across its plane and no slices
beyond its own: a line's points reach LINE_R_MM along the log (a click's frame reach would smear a stroke drawn along
it), an area paints its slab (`paint`) and is judged on the plane, and bark and wood become the bark layer's hints on
every slice they cross (`layer_hints`).
A pin marked `scope: "log"` ("the same problem elsewhere in this log") is applied here like any other; Claude reads the
flag and looks for the rest by hand.

Round 8 (2026-11-26): Knot areas drawn on neighbouring frames over one knot are joined by their interpolated outline
(`knot_bridges`); a Crack line's points no longer leave specks off the crack (`_drop_specks`); a small Crack piece
wholly inside a Healthy wood area is wood (`_enclosed_specks`).

Along the log a correction reaches *half* slices each way: half the distance between the page's frames, so the pins of
one frame stand for the stretch of log around it. Only the classes named above change. A pin whose voxel already has
its class is left alone.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

BACKGROUND, WOOD, KNOT, ROT, BARK, CRACK, INSECT = 0, 1, 2, 3, 4, 5, 6
NAMES = {"Background": BACKGROUND, "Healthy wood": WOOD, "Knot": KNOT, "Rot": ROT, "Bark": BARK, "Crack": CRACK,
         "Insect damage": INSECT}
PINS = Path("data/annotation/human_review2")
# pins the author deleted after they were exported (every later export still holds them): never loaded
DELETED = Path(__file__).resolve().parents[3] / "configs" / "pins_deleted.json"
R_BARK_MM = 6.0
R_HOLE_MM = 4.0
R_CRACK_MM = 6.0
R_ROT_MM = 10.0
R_KNOT_MM = 12.0
R_PIECE_MM = 8.0
R_AIR_MM = 3.0
MARGIN_MM = 0.75
DARK = 0.35
DARK_CRACK = 0.2
SPECK_VOX = 200.0
BG_TOL = 0.25
SEED_VOX = 3
ROT_DARK = 0.15
KNOT_TOL = 0.12
CAP_VOX = 3000.0
R_CAP_MM = 3.0
CLOSE_MM = 2.0
PATH_B = 0.9
R_PATH_MM = 10.0
STROKE_STEP = 2
AREA_SLICES = 8
ROT_SHARE = 0.25
AREA_OK = 0.8
LINE_R_MM = 3.0
R_MOUTH_MM = 15.0
RADIAL_W_MM = 3.0
PLANE_GAP_DEG = 12.0      # round 6: neighbouring planes of the page (11.25 degrees apart)
KNOT_GROW_MM = 15.0
KNOT_GROW_WIDEN = 2.0
KNOT_GROW_ALONG_MM = 40.0
KNOT_BRIDGE_MM = 5.0        # knot areas on neighbouring frames are one knot when, widened this much, they overlap
LINE_SPECK_VOX = 6          # a crack line's new voxels: in-slice pieces smaller than this, off the crack, are dropped
WOOD_SPECK_VOX = 40         # a crack piece up to this size per slice wholly inside a Healthy wood area becomes wood
PARAMS ={k: v for k, v in globals().items() if k.isupper() and isinstance(v, float)}


def order(pin: dict) -> Tuple[int, str]:
    """The order pins apply in, the later winning where they overlap: Claude's own corrections (author "claude", the
    manual review of logs the author did not draw on, round 7) first, then the author's in the order they made them,
    so an author's pin always wins over Claude's."""
    return (0 if pin.get("author") == "claude" else 1, str(pin.get("created_at", "")))


def load(case: str, root: Path = PINS, deleted: Path = DELETED) -> List[dict]:
    """The pins of *case* with a target class, from every pins_*.json under *root* (later exports win by id), but
    those listed in *deleted* (the author deleted them: configs/pins_deleted.json)."""
    gone = {d["id"] for d in json.loads(Path(deleted).read_text()).get("deleted", [])} if Path(deleted).exists() \
        else set()
    by_id: Dict[str, dict] = {}
    for p in sorted(Path(root).glob("pins_*.json")) if Path(root).is_dir() else []:
        for pin in json.loads(p.read_text()).get("pins", []):
            if pin.get("case") == case and pin.get("target") in NAMES and pin["id"] not in gone:
                by_id[pin["id"]] = pin
    return list(by_id.values())


def reach(case_dir: Path, n_slices: int) -> int:
    """How far along the log a pin reaches each way, in slices: half the page's frame spacing (36 frames over the
    scanned range)."""
    from wood_seg.annotation import scan_range

    rng = scan_range.load_doc(case_dir)
    start, end = scan_range.effective_range(rng, Path(case_dir).name) if rng else (0, n_slices)
    return max(int(round((end - start) / 35 / 2)), 1)


def layer_hints(case: str, half: int, n_slices: int, root: Path = PINS, zooms: Optional[Sequence[float]] = None
                ) -> Dict[int, list]:
    """The user's drawn bark and wood for the bark layer (`bark.refine`): {slice: [(class, fill, xs, ys)]} over each
    pin's slice and *half* slices each way, from the lines and areas of drawn pins (`parts`) whose class is Bark or
    Healthy wood. Strokes of the earlier page (`stroke`) are left to the point rules, which made them hold. A pin with
    `z_from` (Claude's reading of its note, scripts/review2/pin_targets.py BY_REACH) reaches from there. A drawing on a
    plane along the log (`radial`) gives each slice it crosses its voxels there, RADIAL_W_MM across the plane (*zooms*:
    the volume's voxel size), and no slices beyond its own. Wood areas drawn on neighbouring planes on the same slice
    also cover the sector between them (`_between_planes`, round 6)."""
    out: Dict[int, list] = {}
    wood_on_planes: Dict[int, list] = {}         # slice -> [(direction, r_min, r_max, cx, cy)] of radial wood areas
    for pin in sorted(load(case, root), key=order):
        if _radial(pin) and pin.get("parts"):
            w = _across(zooms)
            cx, cy, th = _radial(pin)
            for part in pin["parts"]:
                T = NAMES[part.get("target") or pin["target"]]
                if T not in (BARK, WOOD):
                    continue
                ss, zs = area(part["pts"]) if part.get("fill") else _trace(part["pts"])
                xs, ys, zz = plane_voxels(pin, ss, zs, w)
                for k in np.unique(zz):
                    if 0 <= k < n_slices:
                        sel = zz == k
                        out.setdefault(int(k), []).append((T, bool(part.get("fill")), xs[sel], ys[sel]))
                if T == WOOD and part.get("fill"):
                    ss, zs = np.asarray(ss, float), np.asarray(zs, int)
                    for k in np.unique(zs):
                        s = ss[zs == k]
                        for d, side in ((th, s[s > 0]), (th + math.pi, -s[s < 0])):   # each side of the axis
                            if side.size and 0 <= k < n_slices:
                                wood_on_planes.setdefault(int(k), []).append(
                                    (d, float(side.min()), float(side.max()), cx, cy))
            continue
        if pin.get("view") != "x" or not pin.get("parts"):
            continue
        z = int(pin["z"])
        lo = min(z, int(pin.get("z_from", z))) - half
        for part in pin["parts"]:
            T = NAMES[part.get("target") or pin["target"]]
            if T not in (BARK, WOOD):
                continue
            if part.get("fill"):
                xs, ys = area(part["pts"])
            else:
                xs, ys = (np.array([q[i] for q in part["pts"]], int) for i in (0, 1))
            for k in range(max(lo, 0), min(z + half + 1, n_slices)):
                out.setdefault(k, []).append((T, bool(part.get("fill")), xs, ys))
    for k, ws in wood_on_planes.items():
        for xs, ys in _between_planes(ws):
            out.setdefault(k, []).append((WOOD, True, xs, ys))
    return out


def _between_planes(ws: Sequence[Tuple[float, float, float, float, float]]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Round 6 (DUB_30 #16-#22, 'this wasn't completely selected due to the step ... fix it based on the other
    context'): wood areas drawn on one slice on two neighbouring planes along the log (directions at most
    PLANE_GAP_DEG apart, on the same side of the axis) cover the sector between them, over the depths both drew: the
    user samples a bare stretch of the surface plane by plane. (x, y) voxels per filled sector."""
    out = []
    ws = sorted(ws, key=lambda w: w[0] % (2 * math.pi))
    for i in range(len(ws)):
        for j in range(len(ws)):
            a, b = ws[i], ws[j]
            gap = (b[0] - a[0]) % (2 * math.pi)
            if i == j or not (1e-6 < gap <= math.radians(PLANE_GAP_DEG)):
                continue
            r0, r1 = max(a[1], b[1]), min(a[2], b[2])
            if r1 < r0:
                continue
            r = np.arange(r0, r1 + 0.01, 0.5)
            n = max(int(np.ceil(gap * r1 / 0.5)), 2)
            phi = a[0] + np.linspace(0.0, gap, n)
            x = np.rint(a[3] + r[:, None] * np.cos(phi)[None, :]).astype(int).ravel()
            y = np.rint(a[4] + r[:, None] * np.sin(phi)[None, :]).astype(int).ravel()
            v = np.unique(np.stack([x, y], 1), axis=0)
            out.append((v[:, 0], v[:, 1]))
    return out


def parts(pin: dict) -> List[dict]:
    """A drawn pin's parts ({"pts": [[x, y], ...], "fill": bool}): its `parts`, or its one `stroke` as a line."""
    if pin.get("parts"):
        return list(pin["parts"])
    return [{"pts": pin["stroke"], "fill": False}] if pin.get("stroke") else []


def _radial(pin: dict) -> Optional[Tuple[float, float, float]]:
    """A drawing on one of the page's planes along the log (view "radial": planes through the log's axis at (cx, cy),
    `plane.theta` degrees from the x axis; a point [s, z] of it is s voxels from the axis along that direction on slice
    z): (cx, cy, theta in radians), else None."""
    pl = pin.get("plane") if pin.get("view") == "radial" else None
    return (float(pl["cx"]), float(pl["cy"]), math.radians(float(pl["theta"]))) if pl else None


def _across(zooms: Optional[Sequence[float]]) -> int:
    """RADIAL_W_MM in in-plane voxels (0.75 mm when the voxel size is not given)."""
    return max(int(round(RADIAL_W_MM / (float(zooms[0]) if zooms else 0.75))), 1)


def plane_voxels(pin: dict, ss: Sequence[float], zs: Sequence[int], across: int = 0
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The voxels (x, y, z) of the plane points (s, z) of a radial pin, widened to *across* voxels each way across the
    plane (in the cross-section), sampled at half voxels so a slab has no holes at oblique angles."""
    cx, cy, th = _radial(pin)
    c, sn = math.cos(th), math.sin(th)
    ss = np.asarray(ss, float).ravel()
    zs = np.asarray(zs, int).ravel()
    if across:
        ss, zs = np.concatenate([ss, ss + 0.5]), np.concatenate([zs, zs])
    t = np.arange(-across, across + 0.01, 0.5) if across else np.zeros(1)
    x = np.rint(cx + ss[:, None] * c - t[None, :] * sn).astype(int).ravel()
    y = np.rint(cy + ss[:, None] * sn + t[None, :] * c).astype(int).ravel()
    z = np.repeat(zs, len(t))
    v = np.unique(np.stack([x, y, z], 1), axis=0)
    return v[:, 0], v[:, 1], v[:, 2]


def _trace(pts: Sequence[Sequence[int]]) -> Tuple[np.ndarray, np.ndarray]:
    """A line's points (s, z) on its plane, with every slice between two of them (the page keeps one point per pixel,
    and a pixel along the log may be two slices)."""
    v = np.asarray(pts, float).reshape(-1, 2)
    out = [v[:1]]
    for a, b in zip(v[:-1], v[1:]):
        n = int(max(abs(b[1] - a[1]), abs(b[0] - a[0]), 1))
        f = np.arange(1, n + 1)[:, None] / n
        out.append(a + (b - a) * f)
    w = np.rint(np.concatenate(out)).astype(int)
    return w[:, 0], w[:, 1]


def area(pts: Sequence[Sequence[int]]) -> Tuple[np.ndarray, np.ndarray]:
    """The voxels (x, y) a closed outline covers on its slice: its own, the straight run that closes it, and those whose
    centre lies inside (even-odd), with the page's arithmetic (`areaOf` in scripts/review2/page.html) so both agree."""
    v = [(int(x), int(y)) for x, y in pts]
    got = set(v)
    (x0, y0), (x1, y1) = v[-1], v[0]
    m = max(abs(x1 - x0), abs(y1 - y0))
    got |= {(math.floor(x0 + (x1 - x0) * i / m + 0.5), math.floor(y0 + (y1 - y0) * i / m + 0.5)) for i in range(1, m)}
    xi = np.array([q[0] for q in v], float)
    yi = np.array([q[1] for q in v], float)
    xj, yj = np.roll(xi, 1), np.roll(yi, 1)          # edge i runs from vertex i - 1 to vertex i
    xs = np.arange(int(xi.min()), int(xi.max()) + 1)
    for y in range(int(yi.min()), int(yi.max()) + 1):
        e = (yi > y) != (yj > y)
        cut = (xj[e] - xi[e]) * (y - yi[e]) / (yj[e] - yi[e]) + xi[e]
        odd = (xs[:, None] < cut[None, :]).sum(1) % 2 == 1
        got |= {(int(x), y) for x in xs[odd]}
    a = np.array(sorted(got), int).reshape(-1, 2)
    return a[:, 0], a[:, 1]


def points(pin: dict) -> List[dict]:
    """The pin, or for a drawn pin every STROKE_STEP-th voxel along each of its lines (and its last), each as a pin;
    its areas are painted (`paint`), not pins."""
    ps = parts(pin)
    if not ps:
        return [pin]
    out = []
    for i, part in enumerate(ps):
        if part.get("fill"):
            continue
        st = part["pts"]
        keep = list(range(0, len(st), STROKE_STEP))
        if keep[-1] != len(st) - 1:
            keep.append(len(st) - 1)
        tag = f"{i}." if pin.get("parts") else ""
        if _radial(pin):
            xs, ys, _ = zip(*[(int(a[0]), int(b[0]), 0) for a, b, _ in
                              (plane_voxels(pin, [st[k][0]], [st[k][1]]) for k in keep)])
            out += [dict(pin, x=x, y=y, z=int(st[k][1]), id=f"{pin['id']}#{tag}{k}", stroke=None, parts=None,
                         stroke_of=pin["id"], line=True, radial=True) for k, x, y in zip(keep, xs, ys)]
            continue
        out += [dict(pin, x=int(st[k][0]), y=int(st[k][1]), id=f"{pin['id']}#{tag}{k}", stroke=None, parts=None,
                     stroke_of=pin["id"], line=bool(pin.get("parts"))) for k in keep]
    return out


def _enclosed_specks(out: np.ndarray, M: np.ndarray, b: Tuple[slice, ...]) -> np.ndarray:
    """In the box *b* of *out*, the Crack pieces (8-connected per cross-section, the log along axis 2) of at most
    WOOD_SPECK_VOX voxels that lie wholly inside the area *M* (round 8, DUB_40 #108-111: the author circled a dark
    speck labelled Crack as wood on four frames; a crack that runs out of the area keeps its dark voxels)."""
    s8 = np.ones((3, 3), bool)
    pb = tuple(slice(max(q.start - 2, 0), min(q.stop + 2, n)) for q, n in zip(b[:2], out.shape[:2])) + (b[2],)
    off = tuple(q.start - p.start for q, p in zip(b[:2], pb[:2]))
    Lp = out[pb]
    Mp = np.zeros(Lp.shape, bool)
    Mp[off[0]:off[0] + M.shape[0], off[1]:off[1] + M.shape[1]] = M
    res = np.zeros(Lp.shape, bool)
    for z in range(Lp.shape[2]):
        P = Lp[:, :, z] == CRACK
        if not (P & Mp[:, :, z]).any():
            continue
        lab2, _ = ndi.label(P, s8)
        ok = np.bincount(lab2.ravel()) <= WOOD_SPECK_VOX
        ok[0] = False
        ok[np.unique(lab2[P & ~Mp[:, :, z]])] = False
        res[:, :, z] = ok[lab2]
    return res[off[0]:off[0] + M.shape[0], off[1]:off[1] + M.shape[1]]


def paint(out: np.ndarray, ct: np.ndarray, inside: np.ndarray, pin: dict, k: int, half: int, air: float, wood: float,
          thr: float, layer: Optional[np.ndarray] = None, zooms: Optional[Sequence[float]] = None,
          cover: Optional[np.ndarray] = None, start: Optional[np.ndarray] = None,
          bg_cover: Optional[np.ndarray] = None) -> Tuple[dict, tuple]:
    """Area *k* of the pin, in place, read by its class (module doc): the page's x, y, z are the volume's axes 0, 1, 2
    (the log along 2). The record, and for the check the voxels that should hold the class: on a cross-section those of
    the pin's slice, on a plane along the log those on the plane (`_area_voxels`). *cover*: set True, in place, over a
    Healthy wood or Bark area (`apply`'s pockets); *bg_cover* over a Background area (`apply`'s mouths and pockets
    stay Background there). The check's voxels come with the area's voxels on its judged slice or plane (J), so `apply`
    can keep a gallery-crack piece under a Crack area Crack."""
    part = parts(pin)[k]
    name = part.get("target") or pin["target"]      # a part may carry its own class (pin_targets)
    T = NAMES[name]
    (xs, ys, zs), (jx, jy, jz) = _area_voxels(pin, part, T, half, out.shape, zooms)
    rec = {"id": f"{pin['id']}#{k}", "target": name, "label": -1, "voxels": 0, "rule": "fill",
           "fill_of": pin["id"], "area": int(jx.size)}
    if not xs.size or not jx.size:
        return rec, ((slice(0, 0),) * 3, np.zeros((0, 0, 0), bool), np.zeros((0, 0, 0), bool))
    lo = (int(xs.min()), int(ys.min()), int(zs.min()))
    b = tuple(slice(a, int(v.max()) + 1) for a, v in zip(lo, (xs, ys, zs)))
    M = np.zeros(tuple(q.stop - q.start for q in b), bool)
    M[xs - lo[0], ys - lo[1], zs - lo[2]] = True
    J = np.zeros_like(M)
    J[jx - lo[0], jy - lo[1], jz - lo[2]] = True
    L = out[b]
    C = np.asarray(ct[b], np.float32)
    I = np.asarray(inside[b], bool)
    rec["label"] = int(np.bincount(L[J]).argmax())
    if cover is not None and T in (WOOD, BARK):
        cover[b] |= M
    if bg_cover is not None and T == BACKGROUND:
        bg_cover[b] |= M
    clear = (air + thr) / 2.0
    den = max(wood - air, 1.0)
    tissue = C > clear
    if T == WOOD:
        own = tissue & M
        I = I | ndi.binary_propagation(I & own, mask=own)
        m = I & ((tissue & np.isin(L, (KNOT, ROT, BACKGROUND))) | ((C > thr) & np.isin(L, (CRACK, INSECT))))
        m |= _enclosed_specks(out, M, b)
    elif T == BARK:
        m = (C > thr) & np.isin(L, (KNOT, BACKGROUND))
        if layer is not None:
            from wood_seg.annotation.bark.layer import BARK as LAYER_BARK

            m |= (np.asarray(layer[b]) == LAYER_BARK) & (L == WOOD)
    elif T == KNOT:
        m = I & tissue & np.isin(L, (WOOD, BARK, BACKGROUND, CRACK))
    elif T == ROT:
        pool = I & M & np.isin(L, (WOOD, KNOT, BARK, BACKGROUND, CRACK))
        dark = (wood - C) / den >= ROT_DARK
        m = pool & dark if (pool & dark).sum() >= ROT_SHARE * max(pool.sum(), 1) else pool
    elif T in (INSECT, CRACK):
        dark = (wood - C) / den >= (DARK if T == INSECT else DARK_CRACK)
        m = dark & np.isin(L, (WOOD, BARK, KNOT, ROT, BACKGROUND, CRACK if T == INSECT else INSECT))
        m &= I if T == INSECT else (I | ~tissue)
        if T == INSECT and (m & M).any():
            rim = ndi.binary_dilation(m & M, np.ones((3, 3, 1), bool)) & I & tissue & np.isin(L, (WOOD, BARK))
            m |= rim
    else:
        m = ~tissue & (L != BACKGROUND)
    m &= M & (L != 7)
    if not (m & J).any() and T not in (WOOD, BARK, BACKGROUND):
        # nothing in the CT to follow where it is judged (a speck the user saw): the area there takes the class
        m |= J & (L != 7) & (I if T != CRACK else True)
    rec["voxels"] = int((m & (L != T)).sum())
    L[m] = T
    out[b] = L
    if T == KNOT and m.any() and not _radial(pin) and pin.get("scope") == "log":
        # round 5: a knot drawn on a cross-section, where the user asks for it ("the same problem elsewhere in this
        # log", or a note Claude read so), is followed along the log through its bright tissue (`grow_knot`); one
        # drawn on a plane along the log says itself how far it runs. A plain drawing is a local fix: grown, the knot
        # areas of earlier rounds took 117-353 cm3 of wood on DUB_13/15/36 (the round-5 rebuild)
        w = np.nonzero(m)
        rec["grown"] = grow_knot(out, ct, tuple(a + q.start for a, q in zip(w, b)), zooms or (0.75, 0.75, 0.4), 2,
                                 KNOT_TOL * den, wood + 0.5 * KNOT_TOL * den, start)
    # what should hold the class: for wood and bark the tissue the layer and this step decide
    if T in (WOOD, BARK):
        want = J & (C > thr) & np.isin(L, (WOOD, BARK, KNOT, BACKGROUND)) & (I if T == WOOD else True)
    else:
        want = m & J
    return rec, (b, want, J)


def grow_knot(out: np.ndarray, ct: np.ndarray, seed: Tuple[np.ndarray, ...], zooms: Sequence[float], axis: int,
              tol: float, floor: Optional[float] = None, start: Optional[np.ndarray] = None) -> int:
    """A drawn knot followed along the log (round 5, DUB_36 #89 "this is knot ... fix in all other frames"), in place:
    from the Knot voxels of *seed* (index arrays), slice by slice each way along *axis*, the Healthy wood, Bark and
    Knot voxels at least as bright as the seed's 75th percentile less *tol* (CT units; a drawn area is approximate and
    may be half wood) that touch the knot of the slice before,
    within KNOT_GROW_MM in the cross-section of that knot's centre (so a bright latewood ring through the knot is not
    followed round the log), until none is left. Never darker than *floor* (CT; the log's wood grey plus half of
    KNOT_TOL: an area drawn on plain wood does not walk along the sound wood), and it stops where the bright tissue on a
    slice is more than KNOT_GROW_WIDEN times the knot's largest cross-section on the drawn slices (it ran into a
    bright band or another knot), where what is left is a thin arc (nothing survives an opening with a 3x3 square: a
    latewood ring or the stripe under the bark), and at most KNOT_GROW_ALONG_MM along the log from the drawn slices.
    Wood and Bark there become Knot, but not a voxel an earlier pin changed (where *out* differs from *start*, the
    labels before the pins); the count."""
    from wood_seg.annotation.bark.pipeline import slice_of

    seed = tuple(np.asarray(i, int) for i in seed)
    ok = out[seed] == KNOT
    if not ok.any():
        return 0
    seed = tuple(i[ok] for i in seed)
    lo = float(np.percentile(np.asarray(ct)[seed], 75)) - float(tol)
    if floor is not None:
        lo = max(lo, float(floor))
    sp = [float(z) for k, z in enumerate(zooms) if k != axis]
    other = [k for k in range(3) if k != axis]
    g = np.ogrid[tuple(slice(0, d) for d in slice_of(out, axis, 0).shape)]
    s8 = np.ones((3, 3), bool)

    def follow(prev: np.ndarray, z: int, cap: float = np.inf) -> Tuple[np.ndarray, int]:
        """The knot on slice *z*: bright tissue joined to *prev* near its centre; it is made Knot. Nothing when it is
        larger than *cap* voxels."""
        c = np.array(ndi.center_of_mass(prev))
        near = np.hypot((g[0] - c[0]) * sp[0], (g[1] - c[1]) * sp[1]) <= KNOT_GROW_MM
        L = slice_of(out, axis, z)
        cand = near & (np.asarray(slice_of(ct, axis, z)) >= lo) & np.isin(L, (WOOD, BARK, KNOT))
        lab2, _ = ndi.label(cand, s8)
        hit = np.unique(lab2[ndi.binary_dilation(prev, s8) & cand])
        cur = np.isin(lab2, hit[hit > 0])
        if cur.sum() > cap or not ndi.binary_opening(cur, s8).any():
            return np.zeros_like(prev), 0
        new = cur & (L != KNOT)
        if start is not None:
            new &= L == slice_of(start, axis, z)
        L[new] = KNOT                         # slice_of is a view: writes reach *out*
        return cur, int(new.sum())

    n = 0
    ends = {}
    for z in np.unique(seed[axis]):
        prev = np.zeros(g[0].shape[0:1] + g[1].shape[1:2], bool)
        on = seed[axis] == z
        prev[seed[other[0]][on], seed[other[1]][on]] = True
        cur, k = follow(prev, int(z))
        n += k
        ends[int(z)] = cur
    cap = KNOT_GROW_WIDEN * max(float((slice_of(out, axis, z) == KNOT)[c].sum()) for z, c in ends.items())
    reach = int(round(KNOT_GROW_ALONG_MM / float(zooms[axis])))
    for zstart, step in ((max(ends), 1), (min(ends), -1)):
        prev, z = ends[zstart], zstart + step
        while 0 <= z < out.shape[axis] and abs(z - zstart) <= reach and prev.any():
            prev, k = follow(prev, z, cap)
            n += k
            z += step
    return n


def knot_bridges(pins: List[dict], half: int, shape, zooms: Sequence[float]) -> List[dict]:
    """Knot areas drawn on the cross-sections of neighbouring frames that are one knot, and the slices between them
    (round 8, 2026-11-26: on DUB_24 #34-37 and DUB_27 #20-22 the author outlined the end of a knot at the surface
    frame after frame; each area reaches AREA_SLICES, which left 20-odd slices of wood between the outlines): two areas
    at most 2 * *half* + 2 slices apart (the next frame) whose outlines, widened by KNOT_BRIDGE_MM, overlap. Per slice
    between them, the outline interpolated (the signed distance to each outline in mm, weighted by the slice's place
    between the two). A plain grow along the log flooded the sound wood in round 5 (`paint`); this stays inside what
    was drawn. [{"a", "b": the areas' record ids, "vox": (x, y, z)}]."""
    sp = (float(zooms[0]), float(zooms[1]))
    areas = []
    for pin in pins:
        if pin.get("target") != "Knot" or _radial(pin):
            continue
        for k, part in enumerate(parts(pin)):
            if part.get("fill") and (part.get("target") or pin["target"]) == "Knot":
                x, y = area(part["pts"])
                areas.append((int(pin["z"]), f"{pin['id']}#{k}", x, y))
    areas.sort(key=lambda a: a[0])
    out = []
    for i, (z1, id1, x1, y1) in enumerate(areas):
        for z2, id2, x2, y2 in areas[i + 1:]:
            if z2 - z1 > 2 * half + 2:
                break
            if z2 - z1 < 2:
                continue
            pad = int(math.ceil(KNOT_BRIDGE_MM / min(sp))) + 2
            x0, y0 = min(x1.min(), x2.min()) - pad, min(y1.min(), y2.min()) - pad
            w, h = max(x1.max(), x2.max()) - x0 + pad + 1, max(y1.max(), y2.max()) - y0 + pad + 1
            m1, m2 = np.zeros((w, h), bool), np.zeros((w, h), bool)
            m1[x1 - x0, y1 - y0] = True
            m2[x2 - x0, y2 - y0] = True
            d1 = ndi.distance_transform_edt(~m1, sampling=sp) - ndi.distance_transform_edt(m1, sampling=sp)
            d2 = ndi.distance_transform_edt(~m2, sampling=sp) - ndi.distance_transform_edt(m2, sampling=sp)
            if not ((d1 <= KNOT_BRIDGE_MM) & (d2 <= KNOT_BRIDGE_MM)).any():
                continue
            vx, vy, vz = [], [], []
            for z in range(z1 + 1, z2):
                t = (z - z1) / (z2 - z1)
                a, b = np.nonzero((1 - t) * d1 + t * d2 <= 0)
                vx.append(a + x0)
                vy.append(b + y0)
                vz.append(np.full(a.size, z))
            v = tuple(np.concatenate(q).astype(int) for q in (vx, vy, vz))
            ok = (v[0] >= 0) & (v[1] >= 0) & (v[2] >= 0) & (v[0] < shape[0]) & (v[1] < shape[1]) & (v[2] < shape[2])
            out.append({"a": id1, "b": id2, "vox": tuple(q[ok] for q in v)})
    return out


def _area_voxels(pin: dict, part: dict, T: int, half: int, shape, zooms: Optional[Sequence[float]]):
    """An area's voxels (x, y, z), and those it is judged on. On a cross-section: its outline's voxels over its slice and
    *half* slices each way (at most AREA_SLICES for the defect classes), judged on its slice. On a plane along the log:
    its voxels on the plane widened RADIAL_W_MM across it, over its own slices, judged on the plane."""
    a, c = area(part["pts"])
    if _radial(pin):
        vox, judge = plane_voxels(pin, a, c, _across(zooms)), plane_voxels(pin, a, c, 0)
    else:
        z = int(pin["z"])
        reach = half if T in (WOOD, BARK) else min(half, AREA_SLICES)
        zz = np.arange(max(z - reach, 0), min(z + reach + 1, shape[2]))
        vox = (np.repeat(a, len(zz)), np.repeat(c, len(zz)), np.tile(zz, len(a)))
        judge = (a, c, np.full(len(a), z))

    def inside_vol(v):
        x, y, z = v
        ok = (x >= 0) & (y >= 0) & (z >= 0) & (x < shape[0]) & (y < shape[1]) & (z < shape[2])
        return x[ok], y[ok], z[ok]
    return inside_vol(vox), inside_vol(judge)


def _window(p: Tuple[int, int, int], r_mm: float, half: int, zooms, shape, axis: int):
    pad = [int(np.ceil(r_mm / z)) + 1 for z in zooms]
    pad[axis] = half
    return tuple(slice(max(c - q, 0), min(c + q + 1, s)) for c, q, s in zip(p, pad, shape))


def _inplane_dist(sl, p, zooms, axis) -> np.ndarray:
    g = np.ogrid[sl]
    d2 = 0.0
    for k in range(3):
        if k != axis:
            d2 = d2 + ((g[k] - p[k]) * zooms[k]) ** 2
    return np.sqrt(d2)


def _depth(inside: np.ndarray, sl, zooms, axis) -> np.ndarray:
    """mm from the log's surface in the cross-section, over the window *sl* (per slice of the filled log mask)."""
    m = np.moveaxis(np.asarray(inside[sl], bool), axis, 0)
    sp = [z for k, z in enumerate(zooms) if k != axis]
    out = np.zeros(m.shape, np.float32)
    for i in range(m.shape[0]):
        f = ndi.binary_fill_holes(m[i])
        out[i] = ndi.distance_transform_edt(np.pad(f, 1), sampling=sp)[1:-1, 1:-1]
    return np.moveaxis(out, 0, axis)


def _connected(cand: np.ndarray, seed: Tuple[int, ...]) -> np.ndarray:
    """The 26-connected piece of *cand* at *seed*, or at the candidate voxel nearest to it within SEED_VOX voxels."""
    if not cand.any():
        return cand
    if not cand[seed]:
        lo = [max(s - SEED_VOX, 0) for s in seed]
        sub = cand[tuple(slice(a, s + SEED_VOX + 1) for a, s in zip(lo, seed))]
        pts = np.argwhere(sub)
        if not len(pts):
            return np.zeros_like(cand)
        d = ((pts + lo - np.asarray(seed)) ** 2).sum(1)
        seed = tuple(int(v) for v in pts[int(np.argmin(d))] + lo)
    lab, _ = ndi.label(cand, np.ones((3, 3, 3), bool))
    return lab == lab[seed]


def _hull(m: np.ndarray, axis: int) -> np.ndarray:
    """Per cross-section, the convex hull of *m* (closes the mouth of a split with a straight line)."""
    from scipy.spatial import ConvexHull, Delaunay
    mv = np.moveaxis(m, axis, 0)
    out = mv.copy()
    grid = np.argwhere(np.ones(mv.shape[1:], bool))
    for i in range(mv.shape[0]):
        pts = np.argwhere(mv[i])
        if len(pts) < 3 or np.linalg.matrix_rank(pts - pts[0]) < 2:
            continue
        ring = pts[ConvexHull(pts).vertices]
        out[i] = (Delaunay(ring).find_simplex(grid) >= 0).reshape(mv.shape[1:])
    return np.moveaxis(out, 0, axis)


def _drop_specks(m: np.ndarray, crack: np.ndarray, loc: Tuple[int, ...], axis: int) -> np.ndarray:
    """*m* without its in-slice pieces (8-connected, along *axis*) of fewer than LINE_SPECK_VOX voxels that neither touch
    *crack* nor lie within 2 voxels of the point *loc* (round 8, DUB_22 #49 and DUB_36 #139: a crack line's points took
    dark rays and pores a few millimetres off the crack, joined to it on other slices, as specks)."""
    s8 = np.ones((3, 3), bool)
    keep = m.copy()
    inpl = [k for k in range(3) if k != axis]
    for z in range(m.shape[axis]):
        idx = [slice(None)] * 3
        idx[axis] = z
        ms = m[tuple(idx)]
        if not ms.any():
            continue
        lab2, n = ndi.label(ms, s8)
        size = np.bincount(lab2.ravel())
        near = ndi.binary_dilation(crack[tuple(idx)], s8)
        g = np.ogrid[0:ms.shape[0], 0:ms.shape[1]]
        near |= (np.abs(g[0] - loc[inpl[0]]) <= 2) & (np.abs(g[1] - loc[inpl[1]]) <= 2)
        touch = np.unique(lab2[near & ms])
        drop = (size < LINE_SPECK_VOX)
        drop[0] = False
        drop[touch] = False
        keep[tuple(idx)] &= ~drop[lab2]
    return keep


def _dark_path(c2: np.ndarray, start: Tuple[int, int], goal: np.ndarray, lo: float, ref: float):
    """The cheapest 8-connected path in the cross-section *c2* from *start* to the nearest *goal* pixel, a pixel costing
    the more the nearer it is to *ref* (tissue) than to *lo* (air); with its mean brightness on that scale."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    h, w = c2.shape
    b = np.clip((c2 - lo) / max(ref - lo, 1.0), 0.0, 1.0).ravel()
    cost = 0.01 + b ** 4
    idx = np.arange(h * w).reshape(h, w)
    src, dst, wt = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = idx[0:h - dy, max(-dx, 0):w - max(dx, 0)].ravel()
        c = idx[dy:h, max(dx, 0):w - max(-dx, 0)].ravel()
        src.append(a), dst.append(c), wt.append((cost[a] + cost[c]) / 2 * np.hypot(dy, dx))
    g = coo_matrix((np.concatenate(wt), (np.concatenate(src), np.concatenate(dst))), shape=(h * w, h * w)).tocsr()
    s = int(idx[start])
    dist, pred = dijkstra(g, directed=False, indices=s, return_predecessors=True)
    ends = np.flatnonzero(goal.ravel())
    ends = ends[np.isfinite(dist[ends])]
    if not len(ends):
        return np.zeros((h, w), bool), 1.0
    k = int(ends[np.argmin(dist[ends])])
    path = [k]
    while k != s:
        k = int(pred[k])
        path.append(k)
    m = np.zeros(h * w, bool)
    m[path] = True
    return m.reshape(h, w), float(b[path].mean())


def fix_pin(out: np.ndarray, ct: np.ndarray, inside: np.ndarray, pin: dict, zooms: Sequence[float], axis: int,
            half: int, air: float, wood: float, thr: float, start: Optional[np.ndarray] = None) -> dict:
    """Correct the structure at one pin in place, by its rule and, where that leaves it not holding, by the fallbacks
    (module doc); what was done."""
    rec = _rule(out, ct, inside, pin, zooms, axis, half, air, wood, thr, start)
    if rec["rule"] != "already" and not holds(out, pin, axis):
        _fallback(out, ct, inside, pin, rec, zooms, axis, half, air, wood, patch=not pin.get("line"))
    return rec


def _fallback(out: np.ndarray, ct: np.ndarray, inside: np.ndarray, pin: dict, rec: dict, zooms: Sequence[float],
              axis: int, half: int, air: float, wood: float, patch: bool = True) -> None:
    p = (int(pin["x"]), int(pin["y"]), int(pin["z"]))
    T = NAMES[pin["target"]]
    den = max(wood - air, 1.0)
    plane = [k for k in range(3) if k != axis]
    if T in (CRACK, BACKGROUND, INSECT):
        r = {CRACK: R_PATH_MM, BACKGROUND: R_AIR_MM, INSECT: R_HOLE_MM}[T]
        sl = _window(p, r, half if T == CRACK else min(half, 8 if T == INSECT else 4), zooms, out.shape, axis)
        loc = tuple(c - q.start for c, q in zip(p, sl))
        dist = _inplane_dist(sl, p, zooms, axis)
        view, C3, ins = out[sl], np.asarray(ct[sl], np.float32), np.asarray(inside[sl], bool)
        tissue = (dist <= r) & np.isin(view, (WOOD, KNOT, BARK)) & ins
        ref = float(np.median(C3[tissue])) if tissue.any() else wood
        done = []
        if T == CRACK:
            V, Cv, Iv = (np.moveaxis(a, axis, 0) for a in (view, C3, ins))
            near = np.moveaxis(dist, axis, 0)[0] <= r
            st = (loc[plane[0]], loc[plane[1]])
            n = 0
            for i in range(V.shape[0]):
                goal = near & ((V[i] == CRACK) | ((V[i] == BACKGROUND) & ~Iv[i]))
                if not goal.any() or V[i][st] == CRACK:
                    continue
                m, mb = _dark_path(Cv[i], st, goal, air, ref)
                if i == loc[axis] or mb <= PATH_B:
                    m &= np.isin(V[i], (WOOD, KNOT, BARK))
                    V[i][m] = CRACK
                    n += int(m.sum())
            done.append(f"the darkest path to the crack ({n})")
        elif T == INSECT:
            pl = tuple(slice(max(loc[k] - SEED_VOX, 0), loc[k] + SEED_VOX + 1) if k != axis
                       else slice(loc[k], loc[k] + 1) for k in range(3))
            if (view[pl] == CRACK).any():
                m = (view == CRACK) & (dist <= R_CAP_MM)
                view[m] = INSECT
                done.append(f"the crack beside the pin ({int(m.sum())})")
            if pin.get("line") and not holds(out, pin, axis):
                # round 6 (DUB_25 #3/#8/#9/#11, DUB_24 #11-#16): a line drawn along a tunnel too faint for the dark
                # piece (grey, a quarter of the way to air) takes the voxels next to its points that are darker
                # than the tissue by DARK_CRACK; plain wood under a line stays
                near = tuple(slice(max(loc[k] - 1, 0), loc[k] + 2) for k in range(3))
                m = np.zeros(view.shape, bool)
                m[near] = True
                m &= ((ref - C3) / den >= DARK_CRACK) & np.isin(view, (WOOD, KNOT, BARK)) & ins
                view[m] = INSECT
                done.append(f"the faint tunnel at the line ({int(m.sum())})")
        else:
            cand = (dist <= r) & ((ref - C3) / den >= DARK_CRACK) & np.isin(view, (WOOD, KNOT, BARK)) & ins
            m = _connected(cand, loc)
            if m.sum() > CAP_VOX:
                m &= dist <= R_CAP_MM
            view[m] = BACKGROUND
            done.append(f"the dark gap at the pin ({int(m.sum())})")
        rec["fallback"] = "; ".join(done)
        if holds(out, pin, axis):
            return
    if not patch:
        return
    sl = tuple(slice(max(c - 1, 0), c + 2) for c in p)
    m = out[sl] != T
    out[sl][m] = T
    rec["patch"] = int(m.sum())


def _mouth_air(out: np.ndarray, ct: np.ndarray, inside: np.ndarray, p: Tuple[int, int, int], zooms: Sequence[float],
               axis: int, half: int, air: float, thr: float, through: Optional[int] = None):
    """A crack line's mouth at *p*: the clear Background air within LINE_R_MM inside the log's local outline (its hull
    over R_MOUTH_MM), the piece at *p*, joined through voxels labelled *through* if given; (window, mask in it)."""
    sl = _window(p, LINE_R_MM, half, zooms, out.shape, axis)
    big = _window(p, R_MOUTH_MM, half, zooms, out.shape, axis)
    cut = tuple(slice(a.start - b.start, a.stop - b.start) for a, b in zip(sl, big))
    near = _inplane_dist(sl, p, zooms, axis) <= LINE_R_MM
    view = out[sl]
    cand = (near & (view == BACKGROUND) & _hull(np.asarray(inside[big], bool), axis)[cut]
            & (np.asarray(ct[sl], np.float32) <= (air + thr) / 2.0))
    loc = tuple(c - q.start for c, q in zip(p, sl))
    if through is None:
        return sl, _connected(cand, loc)
    return sl, _connected(cand | (near & (view == through)), loc) & cand


def _rule(out: np.ndarray, ct: np.ndarray, inside: np.ndarray, pin: dict, zooms: Sequence[float], axis: int,
          half: int, air: float, wood: float, thr: float, start: Optional[np.ndarray] = None) -> dict:
    """The rule of the pin's class (module doc), in place; what was done."""
    p = (int(pin["x"]), int(pin["y"]), int(pin["z"]))
    T = NAMES[pin["target"]]
    C = int(out[p])
    rec = {"id": pin["id"], "target": pin["target"], "label": int(C), "voxels": 0, "rule": ""}
    line = bool(pin.get("line"))
    if C == T:
        rec["rule"] = "already"
        if line and T == CRACK:
            # a crack line takes the clear air beside its point inside the log's outline whether the point landed on
            # the crack's air labelled Crack or Background (module doc)
            sl, m = _mouth_air(out, ct, inside, p, zooms, axis, half, air, thr, through=CRACK)
            if m.any():
                out[sl][m] = CRACK
                rec.update(voxels=int(m.sum()), rule="the mouth's air beside the pin")
        return rec
    den = max(wood - air, 1.0)
    R = (lambda r: min(r, LINE_R_MM)) if line else (lambda r: r)    # noqa: E731
    loc_of = lambda sl: tuple(c - q.start for c, q in zip(p, sl))   # noqa: E731
    ins = lambda sl: np.asarray(inside[sl], bool)                     # noqa: E731
    if T == BARK and C == BACKGROUND:
        sl = _window(p, R_BARK_MM, half, zooms, out.shape, axis)
        near = _inplane_dist(sl, p, zooms, axis) <= R_BARK_MM
        mat = np.asarray(ct[sl], np.float32) > thr
        m = _connected(near & mat & (out[sl] == BACKGROUND), loc_of(sl))
        out[sl][m] = BARK
        rec.update(voxels=int(m.sum()), rule="the material piece at the pin (loose bark)")
        return rec
    if line and (T == BARK or (T == WOOD and C == BARK)):
        rec["rule"] = "the bark layer's (a drawn line)"
        return rec
    if T == BARK or (T == WOOD and C == BARK):
        sl = _window(p, R_BARK_MM, half, zooms, out.shape, axis)
        near = _inplane_dist(sl, p, zooms, axis) <= R_BARK_MM
        dep = _depth(inside, sl, zooms, axis)
        dp = float(dep[loc_of(sl)])
        view = out[sl]
        mat = np.asarray(ct[sl], np.float32) > thr
        if T == BARK:
            m = near & (dep <= dp + MARGIN_MM) & np.isin(view, (WOOD, KNOT)) & mat
            rec["rule"] = "bark down to the pin"
        else:
            m = near & (dep >= max(dp - MARGIN_MM, 0.0)) & (view == BARK)
            rec["rule"] = "wood from the pin down"
        view[m] = T
        rec["voxels"] = int(m.sum())
        return rec
    radius = {INSECT: R_HOLE_MM, CRACK: R_CRACK_MM, ROT: R(R_ROT_MM)}
    if line and T in (CRACK, INSECT) and C == BACKGROUND:
        # round 7: an insect line over air takes the air beside it the same way (DUB_16/17/22/40: the author's lines
        # along the bark/wood seam, which opens to the outside, so the log's closed outline never holds it)
        sl, m = _mouth_air(out, ct, inside, p, zooms, axis, half, air, thr)
        sl2 = m2 = None
        if T == INSECT:
            # and, as before, the Background piece at the point inside the log, whatever its grey: a narrow gallery's
            # air is dim (partial volume), which the mouth's clear-air test leaves out (the review of 2026-11-20:
            # DUB_25 #3, DUB_14 #58, DUB_23 #149 held on 11-18 and not after the seam rule)
            r = radius[T]
            sl2 = _window(p, r, half, zooms, out.shape, axis)
            near2 = _inplane_dist(sl2, p, zooms, axis) <= r
            m2 = _connected(near2 & (out[sl2] == BACKGROUND) & ins(sl2), loc_of(sl2))
        out[sl][m] = T
        n = int(m.sum())
        if m2 is not None:
            n += int((m2 & (out[sl2] != T)).sum())
            out[sl2][m2] = T
        rec.update(voxels=n, rule="the defect piece at the pin")
        return rec
    if T in radius and C in (CRACK, INSECT, ROT, BACKGROUND):
        r = radius[T]
        sl = _window(p, r, half, zooms, out.shape, axis)
        near = _inplane_dist(sl, p, zooms, axis) <= r
        # air at a crack pin may be the open mouth of a split, beyond the log's closed outline: the air inside the
        # local outline (the hull of the log in the window) is
        cand = near & (out[sl] == C)
        if C == BACKGROUND:
            cand &= _hull(ins(sl), axis) if T == CRACK else ins(sl)
        m = _connected(cand, loc_of(sl))
        out[sl][m] = T
        rec.update(voxels=int(m.sum()), rule="the defect piece at the pin")
        return rec
    if T in (INSECT, CRACK):
        r = radius[T]
        sl = _window(p, r, half if T == CRACK else min(half, 8), zooms, out.shape, axis)
        dist = _inplane_dist(sl, p, zooms, axis)
        near = dist <= r
        C3 = np.asarray(ct[sl], np.float32)
        view = out[sl]
        tissue = near & np.isin(view, (WOOD, KNOT, BARK)) & (C3 > thr)
        ref = float(np.median(C3[tissue])) if tissue.any() else wood
        dark = DARK_CRACK if T == CRACK else DARK
        cand = near & ((ref - C3) / den >= dark) & np.isin(view, (BACKGROUND, WOOD, BARK, KNOT)) & ins(sl)
        m = _connected(cand, loc_of(sl))
        if m.sum() > CAP_VOX:
            m &= dist <= R_CAP_MM
        if line and T == CRACK and m.any():
            m = _drop_specks(m, view == CRACK, loc_of(sl), axis)
        if T == INSECT:
            # a small crack speck beside the pin is the hole the user means (DUB_14)
            sp = _connected(near & (view == CRACK), loc_of(sl))
            if 0 < sp.sum() <= SPECK_VOX:
                m |= sp
        view[m] = T
        rec.update(voxels=int(m.sum()), rule="the voxels darker than the tissue around the pin")
        return rec
    if T == ROT:
        sl = _window(p, R(R_ROT_MM), half, zooms, out.shape, axis)
        near = _inplane_dist(sl, p, zooms, axis) <= R(R_ROT_MM)
        view = out[sl]
        C3 = np.asarray(ct[sl], np.float32)
        if pin.get("rot_smooth_mm"):
            # Claude's reading of a click on diffuse decay (`pin_targets.BY_ROT`, round 10, DUB_36 #145): darkness on
            # the tissue's CT smoothed over the growth rings (air left out, so the tissue beside a crack does not read
            # dark), so the dark earlywood bands around the decay are not taken
            sig = [float(pin["rot_smooth_mm"]) / z for z in zooms]
            tis = C3 >= thr
            w = ndi.gaussian_filter(tis.astype(np.float32), sig, mode="nearest")
            sm = ndi.gaussian_filter(np.where(tis, C3, 0.0).astype(np.float32), sig, mode="nearest")
            C3 = np.where(w > 0.05, sm / np.maximum(w, 0.05), C3)
        dark = (wood - C3) / den >= ROT_DARK
        on = (WOOD, KNOT, CRACK, BACKGROUND) + ((BARK,) if line else ())
        if pin.get("rot_tissue_only"):
            on = (WOOD, KNOT)                   # the decayed tissue; the cracks through it stay as drawn (DUB_36 #139)
        cand = near & dark & np.isin(view, on) & ins(sl)
        if pin.get("rot_tissue_only"):
            # reached through the rot already labelled there: the earlier Rot pins at the same pocket (DUB_36 #97's
            # area) left the tissue at the click in pieces, and the click took a 21-voxel one (the round-10 run)
            m = _connected(cand | (near & (view == ROT) & ins(sl)), loc_of(sl)) & cand
        else:
            m = _connected(cand, loc_of(sl))
        if m.any():
            k = [max(int(round(CLOSE_MM / z)), 1) for z in zooms]
            g = np.ogrid[tuple(slice(-q, q + 1) for q in k)]
            ball = sum((gi * z / CLOSE_MM) ** 2 for gi, z in zip(g, zooms)) <= 1.0
            m = ndi.binary_closing(np.pad(m, max(k)), ball)[tuple(slice(max(k), -max(k)) for _ in range(3))] | m
            m &= near & np.isin(view, on) & ins(sl)
        view[m] = ROT
        rec.update(voxels=int(m.sum()), rule="darker-than-wood tissue at the pin, closed")
        return rec
    if T == KNOT:
        sl = _window(p, R(R_KNOT_MM), half, zooms, out.shape, axis)
        near = _inplane_dist(sl, p, zooms, axis) <= R(R_KNOT_MM)
        C3 = np.asarray(ct[sl], np.float32)
        loc = loc_of(sl)
        ref = float(np.median(C3[tuple(slice(max(c - 1, 0), c + 2) for c in loc)]))
        cand = near & (C3 >= ref - KNOT_TOL * den) & np.isin(out[sl], (WOOD, BARK) if line else (WOOD,))
        m = _connected(cand, loc)
        out[sl][m] = KNOT
        rec.update(voxels=int(m.sum()), rule="bright tissue at the pin")
        if pin.get("scope") == "log" and m.any():
            # round 5: "the same problem elsewhere in this log": the knot followed along the log (`grow_knot`)
            w = np.nonzero(m)
            rec["grown"] = grow_knot(out, ct, tuple(a + q.start for a, q in zip(w, sl)), zooms, axis, KNOT_TOL * den,
                                     wood + 0.5 * KNOT_TOL * den, start)
        return rec
    if T == WOOD:
        if C == BACKGROUND:
            sl = _window(p, R_AIR_MM, min(half, 4), zooms, out.shape, axis)
            m = (_inplane_dist(sl, p, zooms, axis) <= R_AIR_MM) & (out[sl] == BACKGROUND) & ins(sl)
            out[sl][m] = WOOD
            rec.update(voxels=int(m.sum()), rule="the air at the pin (the user calls it wood)")
            return rec
        sl = _window(p, R(R_PIECE_MM), half, zooms, out.shape, axis)
        near = _inplane_dist(sl, p, zooms, axis) <= R(R_PIECE_MM)
        view = out[sl]
        m = _connected(near & (view == C), loc_of(sl))
        mat = np.asarray(ct[sl], np.float32) > thr
        view[m & mat] = WOOD
        view[m & ~mat] = BACKGROUND
        rec.update(voxels=int(m.sum()), rule="the piece at the pin")
        return rec
    if T == BACKGROUND:
        sl = _window(p, R_AIR_MM, min(half, 4), zooms, out.shape, axis)
        near = _inplane_dist(sl, p, zooms, axis) <= R_AIR_MM
        view = out[sl]
        m = near & (np.asarray(ct[sl], np.float32) <= thr + BG_TOL * (wood - thr)) \
            & np.isin(view, (WOOD, KNOT, BARK, ROT, CRACK, INSECT))
        view[m] = BACKGROUND
        rec.update(voxels=int(m.sum()), rule="air at the pin")
        return rec
    rec["rule"] = "no rule"
    return rec


def holds(labels: np.ndarray, pin: dict, axis: int) -> bool:
    """Whether the pin's class lies on its voxel or a neighbour in the cross-section."""
    p = [int(pin["x"]), int(pin["y"]), int(pin["z"])]
    sl = tuple(slice(p[k], p[k] + 1) if k == axis else slice(max(p[k] - 1, 0), p[k] + 2) for k in range(3))
    return bool((labels[sl] == NAMES[pin["target"]]).any())


def apply(labels: np.ndarray, ct: np.ndarray, inside: np.ndarray, pins: List[dict], zooms: Sequence[float],
          axis: int, half: int, air: float, wood: float, thr: float, layer: Optional[np.ndarray] = None,
          mouths: Optional[np.ndarray] = None, pockets: Optional[np.ndarray] = None,
          gallery_crack: Optional[np.ndarray] = None, seen_wood: Optional[np.ndarray] = None
          ) -> Tuple[np.ndarray, List[dict]]:
    """The labels with every pin's correction (module doc), in the order the user made them; per pin what was done.
    *layer*: the bark layer the labels were built with (Bark areas, `paint`). *mouths*: the voxels
    `background.crack_mouths` made Crack; the pins read the labels without them (Background, as the user saw
    them when drawing until round 4), and they are Crack again where the pins left Background (round 4, DUB_16
    #34: a wood area does not take a mouth's dim tissue, and a wood line's points that slipped into the air erased
    the crack around them). *pockets*: the same for the closed pockets `voids` made a defect (round 5): hidden from
    the pins, their class again where the pins left Background, except inside a Healthy wood or Bark area (the user
    called it wood there; its air stays Background as it was drawn). *gallery_crack*: the crack pieces `voids.galleries`
    made Insect (round 6): Crack to the pins, as the user saw them; Insect again after them unless a Crack pin's point
    lies in the piece (DUB_24 #1). *seen_wood*: the voxels round 10's rules took from Healthy wood (the air pockets at
    the edge of the rot that `rot_zone` made Rot, the closed air `voids.wood_air` made Insect): Healthy wood to the
    pins, as the author saw them, and their class again where the pins left them wood, except inside a Healthy wood or
    Bark area and around a Healthy wood click that would no longer hold (a Rot click on such a voxel found it "already"
    Rot and grew nothing: DUB_36 #15 lost 2.5 cm3 of the rot it had made; read as Background, the new insect at the
    cambium was air to the author's Bark areas, which left it Background). Whether a pin held by the rules is judged on
    *labels*."""
    out = np.array(labels, np.uint8, copy=True)
    held = None
    if mouths is not None:
        held = np.asarray(mouths, bool) & (out == CRACK)
        out[held] = BACKGROUND
    gc = None
    if gallery_crack is not None and np.asarray(gallery_crack).any():
        gc = np.asarray(gallery_crack, bool) & (out == INSECT)
        out[gc] = CRACK
    pk, pk_cls, cover = None, None, None
    if pockets is not None and np.asarray(pockets).any():
        pk = np.nonzero(np.asarray(pockets, bool) & (out != BACKGROUND))
        pk_cls = out[pk].copy()
        out[pk] = BACKGROUND
        cover = np.zeros(out.shape, bool)
    rz, rz_cls = None, None
    if seen_wood is not None and np.asarray(seen_wood).any():
        rz = np.nonzero(np.asarray(seen_wood, bool) & (out != WOOD) & (out != BACKGROUND))
        rz_cls = out[rz].copy()
        out[rz] = WOOD
        if cover is None:
            cover = np.zeros(out.shape, bool)
    # where the author drew Background (an area, or the air around a click) the mouths and pockets stay Background
    # (the review of 2026-11-20: DUB_23 #155, a Background area over a crack mouth, was Crack again after the pins)
    bg_cover = np.zeros(out.shape, bool) if (held is not None or pk is not None) and \
        any(p.get("target") == "Background" for p in pins) else None
    done = []                                   # (record, the point pin, or an area's voxels on its slice)
    zooms = tuple(float(z) for z in zooms)
    along = max(int(round(LINE_R_MM / zooms[axis])), 1)   # a point of a line drawn along the log reaches this far along it
    # the labels before any pin, kept only when a knot is to be grown along the log (`grow_knot` leaves what pins set)
    start = out.copy() if any(p.get("scope") == "log" and p.get("target") == "Knot" for p in pins) else None
    # knot areas on neighbouring frames (`knot_bridges`): the labels the pins found there, so a later pin wins
    bridges = knot_bridges(pins, half, out.shape, zooms) if axis == 2 else []
    for br in bridges:
        br["base"] = out[br["vox"]].copy()
    for pin in sorted(pins, key=order):
        for q in points(pin):
            h = along if q.get("radial") else half
            done.append((fix_pin(out, ct, inside, q, zooms, axis, h, air, wood, thr, start), q))
            if bg_cover is not None and q.get("target") == "Background":
                # the air the Background rule reaches around the click (R_AIR_MM, a few slices), as left by the pin
                p = (int(q["x"]), int(q["y"]), int(q["z"]))
                sl = _window(p, R_AIR_MM, min(h, 4), zooms, out.shape, axis)
                bg_cover[sl] |= (_inplane_dist(sl, p, zooms, axis) <= R_AIR_MM) & (out[sl] == BACKGROUND)
        done += [paint(out, ct, inside, pin, k, half, air, wood, thr, layer, zooms, cover, start, bg_cover)
                 for k, part in enumerate(parts(pin)) if part.get("fill")]
    by_id = {r["id"]: r for r, _ in done if r["rule"] == "fill"}
    for br in bridges:
        v = br["vox"]
        L = out[v]
        m = (np.asarray(inside[v], bool) & (np.asarray(ct[v], np.float32) > (air + thr) / 2.0)
             & np.isin(L, (WOOD, BARK, BACKGROUND, CRACK)) & (L == br["base"]))
        out[tuple(q[m] for q in v)] = KNOT
        r = by_id.get(br["b"])
        if r is not None:
            r.setdefault("bridge", []).append({"from": br["a"], "voxels": int(m.sum())})
    if held is not None:
        back = held & (out == BACKGROUND)
        if bg_cover is not None:
            back &= ~bg_cover
        out[back] = CRACK
    if gc is not None:
        lab_gc, _ = ndi.label(gc, np.ones((3, 3, 3), bool))
        keep = {int(lab_gc[int(q["x"]), int(q["y"]), int(q["z"])]) for r, q in done
                if r["rule"] != "fill" and r.get("target") == "Crack" and isinstance(q, dict)}
        for r, q in done:
            # a Crack area keeps the pieces it covers on its slice (the review of 2026-11-20)
            if r["rule"] == "fill" and r.get("target") == "Crack" and q[2].any():
                b, _, J = q
                keep |= {int(v) for v in np.unique(lab_gc[b][J])}
        keep.discard(0)
        back = gc & (out == CRACK) & ~np.isin(lab_gc, list(keep))
        out[back] = INSECT
        del lab_gc
    if pk is not None:
        back = (out[pk] == BACKGROUND) & ~cover[pk]
        if bg_cover is not None:
            back &= ~bg_cover[pk]
        out[tuple(i[back] for i in pk)] = pk_cls[back]
    if rz is not None:
        ok = (out[rz] == WOOD) & ~cover[rz]
        sel = tuple(i[ok] for i in rz)
        out[sel] = rz_cls[ok]
        back = np.zeros(out.shape, bool)
        back[sel] = True
        del sel, ok
        for r, q in done:
            if r["rule"] != "fill" and isinstance(q, dict) and q.get("target") == "Healthy wood" \
                    and not holds(out, q, axis):
                p = (int(q["x"]), int(q["y"]), int(q["z"]))
                h = along if q.get("radial") else half
                sl = _window(p, R_PIECE_MM, h, zooms, out.shape, axis)
                undo = back[sl] & (_inplane_dist(sl, p, zooms, axis) <= R_PIECE_MM)
                out[sl][undo] = WOOD
        del back
    if cover is not None:
        del cover
    del bg_cover
    for r, q in done:
        if r["rule"] == "fill":                 # an area holds where AREA_OK of what it should change has its class
            b, want = q[0], q[1]
            T = NAMES[r["target"]]
            n = max(int(want.sum()), 1)
            r["share"] = round(float((out[b][want] == T).sum()) / n, 3) if want.any() else 1.0
            r["ok"] = r["share"] >= AREA_OK
            r["ok_by_rules"] = bool(want.any()) and float((labels[b][want] == T).sum()) / n >= AREA_OK
            continue
        r["after"] = int(out[int(q["x"]), int(q["y"]), int(q["z"])])
        r["ok"] = holds(out, q, axis)
        r["ok_by_rules"] = holds(labels, q, axis)
        if q.get("stroke_of"):
            r["stroke_of"] = q["stroke_of"]
    return out, [r for r, _ in done]
