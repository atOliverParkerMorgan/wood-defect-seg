"""Which sections were cut from one stem: match end faces (docs/NEXT_PHASE.md, decision 8).

Two sections sawn apart show the two sides of one cut. Up to a rotation, and a mirror when one section was scanned the
other way round, the faces share their outline, the pith's offset from the centre, and the knots and cracks crossing
the cut. A face's outline r(theta) is matched against every other face over all rotations and both mirrors; at the best
alignment the pith offsets and the polar maps of knots and cracks are compared too.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import ndimage as ndi

N_ANG = 360
DEF_ANG, DEF_RAD = 72, 10


def face_features(lab: np.ndarray, pith_yx, sp: Sequence[float]) -> dict:
    """Outline radius per degree (mm, from the section's centroid), the pith offset (mm, y and x), and polar
    presence maps (DEF_ANG x DEF_RAD, radius as a share of the mean radius) of knots (2) and cracks (5)."""
    m = ndi.binary_fill_holes((lab > 0) & (lab != 7))
    ys, xs = np.nonzero(m)
    y, x = ys * sp[0], xs * sp[1]
    cy, cx = y.mean(), x.mean()
    dy, dx = y - cy, x - cx
    r = np.hypot(dy, dx)
    th = np.mod(np.degrees(np.arctan2(dy, dx)), 360.0)
    b = np.minimum((th * N_ANG / 360.0).astype(int), N_ANG - 1)
    prof = np.zeros(N_ANG)
    np.maximum.at(prof, b, r)
    if (prof == 0).any():                                  # empty bins: from the neighbours
        good = prof > 0
        prof = np.interp(np.arange(N_ANG), np.where(good)[0], prof[good], period=N_ANG)
    R = float(prof.mean())
    maps = {}
    lv = lab[ys, xs]
    ab = np.minimum((th * DEF_ANG / 360.0).astype(int), DEF_ANG - 1)
    rb = np.minimum((r / R * DEF_RAD).astype(int), DEF_RAD - 1)
    for name, c in (("knot", 2), ("crack", 5)):
        mp = np.zeros((DEF_ANG, DEF_RAD))
        np.add.at(mp, (ab[lv == c], rb[lv == c]), 1.0)
        tot = np.zeros((DEF_ANG, DEF_RAD))
        np.add.at(tot, (ab, rb), 1.0)
        maps[name] = mp / np.maximum(tot, 1.0)
    pith = None
    if pith_yx is not None and np.all(np.isfinite(pith_yx)):
        pith = (float(pith_yx[0]) * sp[0] - cy, float(pith_yx[1]) * sp[1] - cx)
    return {"profile": prof, "radius": R, "pith": pith, "maps": maps}


def _transform(prof: np.ndarray, mirror: bool, shift: int) -> np.ndarray:
    """prof as seen after mirroring (theta -> -theta) and turning by shift degrees: out[t] = prof[mirror?(-t):t - shift]."""
    t = np.arange(N_ANG)
    src = np.mod(-(t - shift), N_ANG) if mirror else np.mod(t - shift, N_ANG)
    return prof[src]


def align(p1: np.ndarray, p2: np.ndarray) -> tuple:
    """Best (mirror, shift, rms_mm, corr) turning p2 onto p1, by the circular correlation of the centred profiles."""
    a = p1 - p1.mean()
    best = None
    for mirror in (False, True):
        q = p2[np.mod(-np.arange(N_ANG), N_ANG)] if mirror else p2
        b = q - q.mean()
        cc = np.real(np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(b))))   # cc[s] = sum a[t] b[t - s]
        s = int(np.argmax(cc))
        q2 = _transform(p2, mirror, s)
        rms = float(np.sqrt(np.mean((p1 - q2) ** 2)))
        corr = float(cc[s] / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        if best is None or rms < best[2]:
            best = (mirror, s, rms, corr)
    return best


def _turn_point(p, mirror: bool, shift: int):
    if p is None:
        return None
    y, x = p
    if mirror:
        y = -y
    a = np.radians(shift)
    return (x * np.sin(a) + y * np.cos(a), x * np.cos(a) - y * np.sin(a))


def _turn_map(mp: np.ndarray, mirror: bool, shift: int) -> np.ndarray:
    k = DEF_ANG
    t = np.arange(k)
    s = int(round(shift * k / 360.0))
    src = np.mod(-(t - s), k) if mirror else np.mod(t - s, k)
    return mp[src]


def _map_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.sum() == 0 or b.sum() == 0:
        return None
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def compare(f1: dict, f2: dict) -> dict:
    """Face f2 aligned onto face f1: outline rms and correlation, pith offset distance, knot and crack map correlation."""
    mirror, shift, rms, corr = align(f1["profile"], f2["profile"])
    p2 = _turn_point(f2["pith"], mirror, shift)
    pith_mm = (float(np.hypot(f1["pith"][0] - p2[0], f1["pith"][1] - p2[1]))
               if f1["pith"] is not None and p2 is not None else None)
    out = {"mirror": bool(mirror), "shift_deg": shift, "outline_rms_mm": round(rms, 2), "outline_corr": round(corr, 3),
           "radius_diff_mm": round(abs(f1["radius"] - f2["radius"]), 2),
           "pith_mm": None if pith_mm is None else round(pith_mm, 1)}
    for name in ("knot", "crack"):
        c = _map_corr(f1["maps"][name], _turn_map(f2["maps"][name], mirror, shift))
        out[f"{name}_corr"] = None if c is None else round(c, 3)
    return out
