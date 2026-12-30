import numpy as np, torch
from cc_loss import cc_dice_ce, regions


def two():
    t = torch.zeros(1, 1, 40, 40, 40, dtype=torch.long); t[0, 0, 4:20, 4:20, 4:20] = 6; t[0, 0, 30:33, 30:33, 30:33] = 6
    return t


def logits(mask):
    x = torch.zeros(1, 7, 40, 40, 40); x[:, 1] = 8.0; x[:, 6][mask] = 16.0
    return x.requires_grad_()


def test_regions_split_the_patch_and_keep_each_component():
    m = two()[0, 0] == 6; r, n = regions(m); r = r.numpy()
    assert n == 2 and set(np.unique(r)) == {0, 1} and len(np.unique(r[30:33, 30:33, 30:33])) == 1
    assert r[5, 5, 5] != r[31, 31, 31]


def test_a_missed_small_piece_costs_as_much_as_a_missed_large_one():
    t = two(); big, small = torch.zeros(1, 40, 40, 40, dtype=bool), torch.zeros(1, 40, 40, 40, dtype=bool)
    big[0, 4:20, 4:20, 4:20] = True; small[0, 30:33, 30:33, 30:33] = True
    full, no_small, no_big = (float(cc_dice_ce(logits(m), t, 6)) for m in (big | small, big, small))
    assert full < -0.95 and 0.4 < no_small - full < 0.8 and no_big - full > 0.4


def test_gradient_and_empty():
    t = two(); x = logits(torch.zeros(1, 40, 40, 40, dtype=bool)); cc_dice_ce(x, t, 6).backward()
    assert torch.isfinite(x.grad).all() and x.grad[0, 6, 31, 31, 31] < 0 and x.grad[0, 6, 25, 10, 35] >= 0
    assert float(cc_dice_ce(logits(torch.zeros(1, 40, 40, 40, dtype=bool)), t * 0, 6)) == 0


def test_specks_are_left_to_the_global_loss():
    t = torch.zeros(1, 1, 40, 40, 40, dtype=torch.long); t[0, 0, 5:7, 5:7, 5:7] = 6
    assert float(cc_dice_ce(logits(torch.zeros(1, 40, 40, 40, dtype=bool)), t, 6)) == 0


def test_half_precision_stays_finite():
    t = two(); x = (logits(torch.zeros(1, 40, 40, 40, dtype=bool)).detach() * 20).half()
    for y in (t, t * 0):
        assert torch.isfinite(cc_dice_ce(x, y, 6))
    x.requires_grad_(); cc_dice_ce(x, t, 6).backward(); assert torch.isfinite(x.grad).all()
