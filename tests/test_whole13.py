"""Round 13: a change inside a cavity covers the whole cavity or nothing."""
import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("whole13", Path(__file__).parents[1] / "scripts/review2/r13/whole13.py")
wh = importlib.util.module_from_spec(spec); spec.loader.exec_module(wh)
NO = np.zeros((0, 4), int)


def tunnel(changed, to=6, was=5):
    B = np.ones((20, 20, 60), np.uint8); ct = np.full(B.shape, 0, np.int16)
    B[7:13, 7:13, 5:55] = was; ct[8:12, 8:12, 6:54] = -900           # a tunnel with a one-voxel margin
    M = B.copy(); s = M[:, :, changed]; s[s == was] = to
    return B, M, ct


def test_most_of_the_tunnel_extends():
    B, M, ct = tunnel(slice(5, 42)); R, log, left = wh.settle(B, M, ct, NO)
    assert (R[B == 5] == 6).all() and (R[B == 1] == 1).all() and left == 0 and log[0]["act"] == "extend"


def test_a_small_part_goes_back():
    B, M, ct = tunnel(slice(20, 30)); R, log, left = wh.settle(B, M, ct, NO)
    assert (R == B).all() and left == 0


def test_the_authors_pin_stops_the_extension():
    B, M, ct = tunnel(slice(5, 42)); R, _, left = wh.settle(B, M, ct, np.array([[10, 10, 50, 5]]))
    assert (R == B).all() and left == 0


def test_background_is_never_extended_and_whole_changes_stay():
    B, M, ct = tunnel(slice(5, 42), to=0); assert (wh.settle(B, M, ct, NO)[0] == B).all()
    B, M, ct = tunnel(slice(0, 60)); R, log, _ = wh.settle(B, M, ct, NO); assert (R == M).all() and not log


def test_sparse_groups_equal_the_volume_labelling():
    from scipy import ndimage as ndi
    rng = np.random.default_rng(1)
    for dens in (.02, .06, .15):
        m = rng.random((17, 23, 31)) < dens; q = np.column_stack(np.nonzero(m)); n, lb = wh.groups(q, m.shape)
        c, k = ndi.label(m, np.ones((3, 3, 3))); r = c[tuple(q.T)]
        assert n == k and len(set(zip(lb.tolist(), r.tolist()))) == k
