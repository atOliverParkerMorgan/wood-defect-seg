import numpy as np
import pytest

from wood_seg.annotation import volumes


def _aff(dz, z0):
    a = np.diag([-0.8, -0.8, dz, 1.0])
    a[:3, 3] = [217.6, 397.6, z0]
    return a


def test_to_grid_resampled_and_cropped():
    fine = _aff(0.652, -538.5)
    coarse = _aff(0.7283582, -538.5 + 30.0)          # coarser along the log, 30 mm cropped at the start
    src = np.ones((4, 4, 500), np.uint8)
    src[1:3, 1:3, 100:200] = 2
    out, cover = volumes.to_grid(src, coarse, (4, 4, 671), fine)
    assert out.shape == (4, 4, 671)
    z = np.where(cover[0, 0])[0]
    # covered from the crop on, for 500 coarse slices
    assert abs(z.min() * 0.652 - 30.0) < 0.652
    assert abs((z.max() - z.min()) * 0.652 - 499 * 0.7283582) < 0.652 + 0.7283582
    assert out[~cover].max() == 0 and out[cover].min() >= 1
    # the block keeps its world position within half a target voxel at each end
    k = np.where(out[1, 1] == 2)[0]
    w = lambda i: i * 0.652 - 538.5
    assert abs(w(k.min()) - (-508.5 + 100 * 0.7283582)) <= 0.652
    assert abs(w(k.max()) - (-508.5 + 199 * 0.7283582)) <= 0.652


def test_to_grid_identity():
    a = _aff(0.65, -10.0)
    src = np.random.default_rng(0).integers(0, 8, (5, 6, 7)).astype(np.uint8)
    out, cover = volumes.to_grid(src, a, src.shape, a)
    assert cover.all() and (out == src).all()


def test_to_grid_rejects_rotation():
    a = np.eye(4)
    b = np.eye(4)
    b[:2, :2] = [[0, 1], [1, 0]]
    with pytest.raises(ValueError):
        volumes.to_grid(np.zeros((2, 2, 2), np.uint8), b, (2, 2, 2), a)
