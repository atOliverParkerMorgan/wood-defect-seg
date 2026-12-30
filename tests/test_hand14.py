"""Round 14: cracks followed along a corridor, and gaps inside the outline."""
import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("hand14", Path(__file__).parents[1] / "scripts/review2/r14/hand14.py")
h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
SP, ORG = np.array([.7, .7, .4]), np.array([100, 200, 300])


def wood():
    rng = np.random.default_rng(0); ct = rng.normal(0, 20, (60, 60, 20)).astype(np.float32)
    ct[10:50, 30, :] = -300                                          # a crack along x
    ct[30, :, :] = -300                                              # a growth ring across it
    return ct, np.ones(ct.shape, np.uint8)


def test_a_crack_is_followed_but_not_the_ring_across_it(monkeypatch):
    ct, lab = wood(); monkeypatch.setitem(h.CRACKS, "t", [(100, 6, (1, 2), [(105, 230), (155, 230)])])
    new = h.crack("t", ct, lab, SP, ORG)
    assert (new[15:45, 30, 5:15] == 5).mean() > .95
    assert (new[30, 34:37, :] == 5).mean() < .1 and (new[:, 38:, :] == 1).all()


def test_only_the_listed_classes_change(monkeypatch):
    ct, lab = wood(); lab[:, :, :10] = 4; monkeypatch.setitem(h.CRACKS, "t", [(100, 6, (1,), [(105, 230), (155, 230)])])
    new = h.crack("t", ct, lab, SP, ORG)
    assert (new[:, :, :10] == 4).all() and (new[:, :, 10:] == 5).any()


def test_a_slit_open_to_the_outside_is_inside_the_outline():
    ct = np.full((40, 40, 3), -1000, np.float32); ct[:, :25] = 0; ct[19:21, 10:25] = -1000
    c = h.cavities(ct, 5)
    assert c[19:21, 10:23].all() and not c[:, 30:].any() and not (c & (ct > -600)).any()
