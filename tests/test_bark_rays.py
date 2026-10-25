"""Bark thinned where oak's rays show wood above the approved line (review 2, 2026-10-25)."""
import numpy as np

from wood_seg.annotation.bark import rays
from wood_seg.annotation.bark.layer import BARK, OUTSIDE, WOOD

SP = (0.7, 0.7, 0.5)
N, NZ = 300, 24
R_LOG, BARK_MM = 95.0, 4.0
AIR, WOOD_HU, BARK_HU = -1000.0, -150.0, -400.0


def _log(seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = (np.mgrid[0:N, 0:N] - N / 2) * SP[0]
    r, th = np.hypot(yy, xx), np.arctan2(yy, xx)
    ct = np.full((N, N), AIR, np.float32)
    wood = r < R_LOG - BARK_MM
    ct[wood] = WOOD_HU
    # rays: narrow bright radial lines every 1.5 degrees through all the wood
    ray = (np.abs(((np.degrees(th) + 0.75) % 1.5) - 0.75) * np.pi / 180 * r) < 0.45
    ct[wood & ray] += 180.0
    bark = (r >= R_LOG - BARK_MM) & (r < R_LOG)
    ct[bark] = BARK_HU
    vol = np.repeat(ct[..., None], NZ, axis=2) + rng.normal(0, 25, (N, N, NZ)).astype(np.float32)
    return vol, r, th


def _layer(r, th, deep_sector_mm=0.0):
    """The approved layer: bark down to the true line, and *deep_sector_mm* deeper in the sector 20-80 degrees."""
    line = np.full(r.shape, R_LOG - BARK_MM)
    sector = (np.degrees(th) > 20) & (np.degrees(th) < 80)
    line[sector] -= deep_sector_mm
    lay = np.where(r < R_LOG, WOOD, OUTSIDE).astype(np.uint8)
    lay[(r >= line) & (r < R_LOG)] = BARK
    return np.repeat(lay[..., None], NZ, axis=2), sector


def test_a_line_too_deep_in_wood_with_rays_moves_up_and_a_right_line_stays():
    ct, r, th = _log()
    layer, sector = _layer(r, th, deep_sector_mm=6.0)
    new, st = rays.trim_layer(ct, layer, 2, SP, air_thr=-700.0)
    z = NZ // 2
    gained = (layer[..., z] == BARK) & (new[..., z] == WOOD)
    band = sector & (r < R_LOG - BARK_MM - 1.0) & (r >= R_LOG - BARK_MM - 6.0)
    assert gained[band].mean() > 0.7                                  # the wood above the deep line is wood again
    assert not gained[~sector & (np.abs(np.degrees(th) - 50) > 40)].any()   # elsewhere the line stays
    assert not (gained & (r >= R_LOG - BARK_MM + 0.5)).any()           # the real bark stays bark
    assert st["bark_to_wood_vox"] > 0


def test_no_rays_no_trim():
    ct, r, th = _log()
    ct[:] = np.where(ct > -600, WOOD_HU, AIR) + np.random.default_rng(1).normal(0, 25, ct.shape).astype(np.float32)
    layer, _ = _layer(r, th, deep_sector_mm=6.0)
    new, st = rays.trim_layer(ct, layer, 2, SP, air_thr=-700.0)
    assert st["bark_to_wood_vox"] == 0
