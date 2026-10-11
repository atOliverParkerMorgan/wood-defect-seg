"""Crack labels redrawn from the CT (docs/superpowers/specs/2026-10-11-crack-labels-design.md)."""
import numpy as np

from wood_seg.annotation.crack.darkness import air_level, darkness, local_wood, slab_mean

AIR, WOOD = -1000.0, -200.0


def _block(n=40):
    """Air volume with a wood block in the middle (1 mm voxels, log axis 2)."""
    ct = np.full((n, n, n), AIR, np.float32)
    ct[5:35, 5:35, :] = WOOD
    material = ct > (AIR + WOOD) / 2
    return ct, material


def test_darkness_is_air_fraction():
    d = darkness(np.array([-600.0, -200.0, -1000.0]), np.full(3, WOOD), AIR)
    assert np.allclose(d, [0.5, 0.0, 1.0])


def test_local_wood_ignores_crack_and_dark_band():
    ct, material = _block()
    ct[5:35, 5:21, :] = -450.0                    # a dried band, 16 mm wide
    ct[20, 5:35, :] = -900.0                      # a crack plane through both
    w = local_wood(ct, material, (1.0, 1.0, 1.0), 2, AIR)
    assert abs(w[20, 28, 20] - WOOD) < 0.05 * abs(WOOD)          # at the crack, outside the band
    assert abs(w[12, 13, 20] - (-450.0)) < 0.10 * 450.0          # inside the band


def test_darkness_on_uint8_ct():
    ct, material = _block()
    ct[20, 10:30, :] = -600.0
    scale = lambda v: np.round((v - AIR) * 180.0 / (WOOD - AIR)).astype(np.uint8)
    d_hu = darkness(ct, local_wood(ct, material, (1, 1, 1), 2, air_level(ct, ~material)), air_level(ct, ~material))
    c8 = scale(ct)
    a8 = air_level(c8, ~material)
    d_u8 = darkness(c8, local_wood(c8, material, (1, 1, 1), 2, a8), a8)
    assert np.allclose(d_u8[material], d_hu[material], atol=0.02)
    assert abs(d_u8[20, 20, 20] - 0.5) < 0.02


def test_slab_mean_averages_along_the_log():
    v = np.zeros((2, 2, 5), np.float32)
    v[..., 2] = 3.0
    assert np.allclose(slab_mean(v, 2, 3)[0, 0], [0, 1, 1, 1, 0])
