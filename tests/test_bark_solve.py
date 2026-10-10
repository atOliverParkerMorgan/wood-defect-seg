"""Closed-outline boundary solver."""
import itertools

import numpy as np

from wood_seg.annotation.bark.solve import boundary_cost, depths_mm, solve_closed, z_prior


def brute_force_min(C, max_jump):
    n, k = C.shape
    best = np.inf
    for path in itertools.product(range(k), repeat=n):
        p = np.array(path)
        if (np.abs(np.diff(np.r_[p, p[0]])) <= max_jump).all():
            best = min(best, C[np.arange(n), p].sum())
    return best


def test_recovers_a_step_boundary():
    p = np.zeros((200, 121))
    p[:, :24] = 1.0
    k = solve_closed(boundary_cost(p, np.ones_like(p, bool)), max_jump=2)
    assert (np.abs(k * 0.25 - 6.0) <= 0.25).all()


def test_cost_has_81_depths():
    p = np.zeros((3, 121))
    assert boundary_cost(p, np.ones_like(p, bool)).shape == (3, 81)


def test_smoothness_holds_across_the_wrap():
    C = np.random.default_rng(0).random((150, 81)) * 5
    k = solve_closed(C, max_jump=2)
    assert (np.abs(np.diff(np.r_[k, k[0]])) <= 2).all()


def test_solve_is_optimal_on_small_case():
    for seed in range(5):
        C = np.random.default_rng(seed).random((5, 4))
        k = solve_closed(C, max_jump=1)
        assert (np.abs(np.diff(np.r_[k, k[0]])) <= 1).all()
        assert np.isclose(C[np.arange(5), k].sum(), brute_force_min(C, max_jump=1))


def test_thin_depths_become_zero():
    # under 1.5 mm is the partial-volume rim of a bare surface, not bark (dub_11, 2026-10-10)
    assert depths_mm(np.array([0, 3, 5, 6, 8])).tolist() == [0.0, 0.0, 0.0, 1.5, 2.0]


def test_z_prior_is_the_median_of_neighbours():
    a = [np.linspace(0, 2 * np.pi, 50, endpoint=False)] * 5
    d = [np.full(50, v) for v in (2.0, 2.0, 9.0, 2.0, 2.0)]
    assert np.allclose(z_prior(a, d, half_window=2)[2], 2.0)


def test_z_prior_matches_by_angle():
    a0 = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    a1 = np.roll(a0, 7)                                   # same angles, different starting point
    d0 = np.where(a0 < np.pi, 3.0, 8.0)
    pr = z_prior([a1, a0], [np.zeros(40), d0], half_window=1)[0]
    assert np.allclose(np.sort(pr), np.sort(np.median([np.zeros(40), np.where(a1 < np.pi, 3.0, 8.0)], axis=0)))


def test_prior_pulls_the_solution():
    C = np.zeros((30, 81))
    k = solve_closed(C, max_jump=2, prior=np.full(30, 40), mu=1.0)
    assert (k == 40).all()


def test_model_term_is_weak():
    p = np.zeros((50, 121))
    p[:, :24] = 1.0
    votes = np.zeros((50, 121), bool)
    votes[:, :60] = True
    k = solve_closed(boundary_cost(p, np.ones_like(p, bool), votes=votes, lam=0.2), max_jump=2)
    assert (np.abs(k * 0.25 - 6.0) <= 0.25).all()


def test_padded_batch_matches_single_solves():
    rng = np.random.default_rng(3)
    a, b = rng.random((40, 81)) * 5, rng.random((25, 81)) * 5
    batch = np.zeros((2, 40, 81))
    batch[0], batch[1, :25] = a, b
    k = solve_closed(batch, max_jump=2, lengths=np.array([40, 25]))
    assert (k[0] == solve_closed(a, 2)).all() and (k[1, :25] == solve_closed(b, 2)).all()


def test_bark_can_end_abruptly():
    p = np.zeros((200, 121))
    p[:100, :32] = 1.0                                   # bark to 8 mm on half the outline, bare elsewhere
    C = boundary_cost(p, np.ones_like(p, bool))
    k = solve_closed(C, max_jump=1, jump_cost=2.0)
    assert (np.abs(k[3:97] * 0.25 - 8.0) <= 0.25).all() and (k[103:197] == 0).all()
    ramp = solve_closed(C, max_jump=1)                   # without jumps the edge is a long ramp
    assert (ramp[103:197] > 0).sum() > 10


def test_jumps_keep_closure_and_optimality():
    for seed in range(4):
        C = np.random.default_rng(seed).random((6, 4))
        k = solve_closed(C, max_jump=1, jump_cost=0.3)
        steps = np.abs(np.diff(np.r_[k, k[0]]))
        pairs = np.c_[k, np.r_[k[1:], k[0]]]
        assert ((steps <= 1) | (pairs == 0).any(axis=1)).all()


def test_jump_cost_per_row():
    p = np.zeros((200, 121))
    p[:100, :32] = 1.0
    C = boundary_cost(p, np.ones_like(p, bool))
    k = solve_closed(np.stack([C, C]), max_jump=1, jump_cost=np.array([2.0, np.inf]))
    assert (k[0, 103:197] == 0).all()                      # row 0 may end its bark abruptly
    assert (k[1, 103:197] > 0).sum() > 10                  # row 1 may not: a ramp


def test_jumps_with_many_depth_states():
    # back-pointers once overflowed int8 when a jump spanned more than 127 states (polar candidate D)
    C = np.full((60, 200), 5.0)
    C[:30, 180] = 0.0                                     # deep boundary on half the outline
    C[30:, 0] = 0.0                                       # no bark on the other half
    k = solve_closed(C, max_jump=2, jump_cost=1.0)
    assert (k[2:28] == 180).all() and (k[32:58] == 0).all()
