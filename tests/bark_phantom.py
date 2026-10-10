"""Synthetic logs with known bark geometry, for the bark-layer tests."""
from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np

SPACING = (0.766, 0.766, 0.4)
BARK, WOOD = 4, 1


def _polar(shape, spacing, centre_mm=(0.0, 0.0)):
    yy, xx = np.indices(shape, dtype=float)
    c = (np.array(shape) - 1) / 2
    dy = (yy - c[0]) * spacing[0] - centre_mm[0]
    dx = (xx - c[1]) * spacing[1] - centre_mm[1]
    return dy, dx


def disc_thickness(theta):
    """Bark thickness (mm) by polar angle: 6 + 4 sin, none on [0, 60) degrees."""
    deg = np.degrees(theta) % 360
    return np.where(deg < 60, 0.0, 6.0 + 4.0 * np.sin(theta))


def make_log(n_slices=24, shape=(200, 200), spacing=SPACING, peanut=False, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    sp = spacing[:2]
    dy, dx = _polar(shape, sp)
    r, theta = np.hypot(dy, dx), np.arctan2(dy, dx) % (2 * np.pi)
    if not peanut:
        th = disc_thickness(theta)
        notch = (np.abs(np.degrees(theta) - 200) <= 5) & (r >= 52)
        log = (r <= 60) & ~notch
        depth = 60 - r
        bark = log & (depth < th)
        sap = log & ~bark & (depth < th + 8)
        frag = (r >= 65) & (r <= 68) & (np.abs(np.degrees(theta) - 300) <= 2.6)
        notch_angles = [200.0]
        rings = 150 * np.sin(2 * np.pi * r / 3.0)
        thickness = disc_thickness
    else:
        from scipy import ndimage

        log = (np.hypot(dy, dx + 25) <= 45) | (np.hypot(dy, dx - 25) <= 35)
        depth = ndimage.distance_transform_edt(log, sampling=sp)
        bark = log & (depth < 5)
        sap = log & ~bark & (depth < 13)
        frag = np.zeros(shape, bool)
        cy, cx = dy[log].mean(), dx[log].mean()
        xw = 8.0                                            # the circles meet at x = 8, y = +-30.6 mm
        yw = np.sqrt(45 ** 2 - (xw + 25) ** 2)
        notch_angles = [float(np.degrees(np.arctan2(s * yw - cy, xw - cx)) % 360) for s in (1, -1)]
        rings = 150 * np.sin(2 * np.pi * depth / 3.0)
        thickness = lambda t: np.full(np.shape(t), 5.0)  # noqa: E731
    grey = np.where(log, 1000.0 + rings, 0.0)
    grey = np.where(sap, 800.0 + rings, grey)
    vol = np.repeat(grey[..., None], n_slices, axis=2)
    rough = rng.normal(0, 120, vol.shape)
    vol = np.where((bark | frag)[..., None], 600.0 + rough, vol) + rng.normal(0, 20, vol.shape)

    lab = np.where(log, WOOD, 0).astype(np.uint8)
    voted = bark.copy()
    if not peanut:
        voted |= sap & (np.degrees(theta) >= 120) & (np.degrees(theta) < 180)   # like DUB_36
    lab[voted] = BARK
    lab = np.repeat(lab[..., None], n_slices, axis=2)
    rep = lambda m: np.repeat(m[..., None], n_slices, axis=2)  # noqa: E731
    return {"ct": vol.astype(np.float32), "voters": [lab, lab.copy()], "spacing": tuple(spacing),
            "thickness": thickness, "notch_angles": notch_angles,
            "masks": {"sapwood": rep(sap), "fragment": rep(frag), "notch_angles": notch_angles}}


def near(angles_rad, centres_deg, deg) -> np.ndarray:
    a = np.degrees(np.asarray(angles_rad)) % 360
    out = np.zeros(a.shape, bool)
    for c in centres_deg:
        out |= np.abs((a - c + 180) % 360 - 180) <= deg
    return out


def layer_volume_for_test(ct, res, cand) -> np.ndarray:
    from wood_seg.annotation.bark.surface import air_threshold, layer_mask, slice_geometry

    sp = tuple(s for i, s in enumerate(res.spacing) if i != res.axis)
    thr = air_threshold(ct)
    out = np.zeros(ct.shape, bool)
    for i, z in enumerate(res.slices):
        g = slice_geometry(np.take(ct, z, axis=res.axis), thr, sp)
        m = layer_mask(g, res.depth[cand][res.part(i)], sp)
        idx = [slice(None)] * 3
        idx[res.axis] = z
        out[tuple(idx)] = m
    return out


def toy_result(depth_A, depth_B, depth_D=None):
    from wood_seg.annotation.bark.pipeline import BarkResult

    m = len(depth_A)
    ang = np.linspace(0, 2 * np.pi, m, endpoint=False).astype(np.float32)
    outline = np.stack([np.sin(ang), np.cos(ang)], axis=1) * 60 / 0.766 + 100
    normal = -np.stack([np.sin(ang), np.cos(ang)], axis=1)
    depth = {"D": np.asarray(depth_A if depth_D is None else depth_D, np.float32),
             "A": np.asarray(depth_A, np.float32), "B": np.asarray(depth_B, np.float32)}
    return BarkResult(np.array([0]), np.array([0, m]), outline.astype(np.float32), normal.astype(np.float32),
                      ang, depth, 2, SPACING, False)


def phantom_case(tmp_path, name="T", with_annotation=False) -> Path:
    """The disc phantom as a case dir under tmp_path/cases (valid range: slices 3..21 of 24)."""
    log = make_log()
    src = Path(tmp_path) / f"src_{name}"
    src.mkdir(parents=True, exist_ok=True)
    aff = np.diag([*SPACING, 1.0])
    paths = {}
    for key, arr in (("ct", log["ct"].astype(np.int16)), ("teacher", log["voters"][0]),
                     ("student", log["voters"][1])):
        paths[key] = src / f"{key}.nii.gz"
        nib.save(nib.Nifti1Image(arr, aff), str(paths[key]))
    root = Path(tmp_path) / "cases"
    case_dir = root / name
    if with_annotation:
        from typer.testing import CliRunner

        from wood_seg.annotation.cli import app

        r = CliRunner().invoke(app, ["case", "--case", name, "--voter", str(paths["teacher"]), "--voter",
                                     str(paths["student"]), "--ct", str(paths["ct"]), "--out", str(root),
                                     "--filter", str(src / "missing.joblib")])
        assert r.exit_code == 0, r.output
    else:
        case_dir.mkdir(parents=True, exist_ok=True)
        meta = {"case": name, "ct": str(paths["ct"]), "voters": [str(paths["teacher"]), str(paths["student"])],
                "window": [0, 1200], "zooms": list(SPACING), "axis": 2}
        (case_dir / "meta.json").write_text(json.dumps(meta))
    (case_dir / "valid_range.json").write_text(json.dumps({"axis": 2, "n_slices": 24, "start": 3, "end": 21}))
    return case_dir


def dispute_sectors(case_dir, n):
    """Mark exactly the first n sectors of a case disputed, with options D/A (how many the phantom
    disputes on its own depends on the candidates). Returns the disputed sectors."""
    p = Path(case_dir) / "bark" / "sectors.json"
    secs = json.loads(p.read_text())
    for i, s in enumerate(secs):
        s.update(disputed=i < n)
        if i < n:
            s.update(options=["D", "A"])
    p.write_text(json.dumps(secs))
    return [s for s in secs if s["disputed"]]


def furrowed_slice(shape=(260, 260), sp=0.8, seed=0) -> dict:
    """One cross-section like DUB_14: bright furrowed bark (10 mm) over dark sapwood (12 mm) over ringed
    heartwood; bare and smooth on [0, 60) degrees; an air sheet under the bark on [200, 215); a radial
    crack at 300 degrees. Returns the image, the true cambium radius by angle and the masks."""
    rng = np.random.default_rng(seed)
    dy, dx = _polar(shape, (sp, sp))
    r, theta = np.hypot(dy, dx), np.arctan2(dy, dx) % (2 * np.pi)
    deg = np.degrees(theta)
    cambium = lambda t: 80.0 + 3.0 * np.cos(2 * t)  # noqa: E731
    rc = cambium(theta)
    bare = deg < 60
    phase = (deg % 8.0) / 8.0                                   # furrows every 8 degrees, 5 mm deep
    furrow = np.where(phase < 0.35, 5.0 * (1 - np.abs(phase - 0.175) / 0.175), 0.0)
    rs = np.where(bare, rc, rc + 10.0 - furrow)
    gap = (deg >= 200) & (deg < 215) & (r > rc) & (r < rc + 1.5)
    crack = (np.abs(deg - 300) < 0.4) & (r > rc - 25)
    log = (r <= rs) & ~gap & ~crack
    bark = log & (r > rc)
    sap = log & ~bark & (r > rc - 12)
    img = np.where(log, 800.0 + 100 * np.sin(2 * np.pi * r / 3.0), 0.0)
    img = np.where(sap, 500.0 + 40 * np.sin(2 * np.pi * r / 3.0), img)
    img = np.where(bark, 900.0 + rng.normal(0, 60, shape), img)
    img = img + rng.normal(0, 25, shape)
    return {"img": img.astype(np.float32), "cambium": cambium, "sp": (sp, sp), "log": log,
            "bare_deg": (0.0, 60.0), "gap_deg": (200.0, 215.0), "crack_deg": 300.0}
