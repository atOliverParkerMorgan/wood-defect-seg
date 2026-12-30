"""Round 14: the author's points against later edits."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/review2/r14"))
import pins_held, undone  # noqa: E402


def cube(k, shape=(30, 30, 12)):
    a = np.ones(shape, np.uint8); a[5:15, 5:15, 2:10] = k; return a


def test_a_drawing_that_lost_its_class_is_reported():
    before, after = cube(3), cube(4); pts = np.array([[10, 10, 5, 3], [22, 22, 5, 1]])
    lost, a, b = pins_held.lost(before, after, (.7, .7, .4), pts)
    assert lost.tolist() == [True, False] and a.all() and b.tolist() == [False, True]


def test_an_edge_that_moves_a_little_and_ignore_are_not_losses():
    before, after = cube(3), cube(3); after[5:7] = 1
    assert not pins_held.lost(before, after, (.7, .7, .4), np.array([[5, 10, 5, 3]]))[0].any()
    assert not pins_held.lost(before, np.full_like(before, 7), (.7, .7, .4), np.array([[10, 10, 5, 3]]))[0].any()


def test_only_the_piece_with_a_point_comes_back():
    x, y, z = np.nonzero(np.isin(cube(3), (3,))); p = np.column_stack([x, y, z]); q = p + [40, 0, 0]; v = np.concatenate([p, q])
    was, to = np.full(len(v), 3, np.uint8), np.full(len(v), 4, np.uint8)
    r = undone.pieces(v, was, to, np.array([[10, 10, 5, 3], [10, 10, 5, 5]]))
    assert len(r) == 1 and r[0][0] == 3 and (v[r[0][1]] == p).all()
    assert undone.pieces(v, was, to, np.array([[10, 10, 5, 5]])) == []


def test_edits_are_chained_first_was_last_to(tmp_path):
    for i, (t, w) in enumerate(((4, 3), (1, 4))): np.savez(tmp_path / f"{i}.npz", x=np.array([1]), y=np.array([2]), z=np.array([3]), to=np.array([t]), was=np.array([w]))
    p, was, to = undone.chain([tmp_path / "0.npz", tmp_path / "1.npz"])
    assert p.tolist() == [[1, 2, 3]] and was.tolist() == [3] and to.tolist() == [1]
