"""python -m pytest -q test_y_confirm.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_y_confirm as y  # noqa: E402


def brute(n, need, N, misses, goal, runs=40000):
    """draw samples, pick the smallest limit that passes one after the other, and count what the user receives"""
    rng = np.random.default_rng(3); low = 0
    for _ in range(runs):
        s = np.zeros(N, bool); s[rng.choice(N, n, replace=False)] = True; kept = None
        for b in misses:                                    # the first b partners are the ones that this limit misses (nested)
            if s[:b].sum() > n - need:
                break
            kept = b
        low += kept is not None and (~s[:kept]).sum() > (1 - goal) * N + 1e-9
    return low / runs


def test_formula_against_draws():
    for n, need, N, misses, goal in ((100, 95, 479, [0, 3, 12, 30, 80], .95), (100, 90, 214, [0, 0, 8, 19], .95), (40, 38, 120, [2, 5, 5, 9, 30], .95), (100, 101, 300, [0, 40], .95), (60, 50, 200, [0, 11, 14, 60], .90)):
        assert abs(y.shortfall(n, need, N, misses, goal) - brute(n, need, N, misses, goal)) < .01


def test_no_loss_without_misses():
    assert y.shortfall(100, 90, 400, [0, 0, 19, 20], .95) == 0          # 20 of 400 is exactly .95


def test_identity():
    pi, r, goal = .63, .91, .95; overall = pi + (1 - pi) * r
    assert (r < goal) == (overall < goal + (1 - goal) * pi)


def test_supg_equals_the_code_of_experiment_3():
    from b_policies import COEF, supg_count, supg_sample, verify_selected
    rng = np.random.default_rng(5); W = 400; size = rng.integers(0, 40, W); rank = np.where((rng.random(W) < .5) & (size > 0), (rng.random(W) ** 3 * size).astype(int), -1); right, extra = 300, 4
    sim = np.concatenate([-np.sort(-np.round(rng.random(k), 2)) for k in size]); u = y.Whole(size, rank, sim, right, extra)
    q = np.repeat(np.arange(W), size); j = np.arange(len(q)) - np.repeat(np.cumsum(size) - size, size); first = np.where(rank >= 0, rank, y.x.NEVER); lab = j == first[q]
    ex = np.zeros(right + extra, bool); ex[:right] = True; full = np.r_[ex, lab]; a = np.r_[np.ones(right + extra), sim]; o = np.argsort(-a, kind="stable"); a = a[o]
    for seed in range(20):
        S, mass = supg_sample(a, 500, np.random.default_rng(seed)); S2, mass2 = u.sample(500, np.random.default_rng(seed)); assert (S == S2).all() and np.allclose(mass, mass2); pick = o[S]; known = np.zeros(len(full), bool); known[pick] = True
        for z, coef in COEF.items():
            m = supg_count(a, full[pick], S, mass, coef, .95, public=z == "official"); sel = np.zeros(len(full), bool); sel[o[:m]] = True
            got, ask, done = verify_selected(q, j, lab, first, W, sel[right + extra:], known[right + extra:]); g2, ask2, labels, done2 = u.verify(m, pick)
            assert (got == g2).all() and (done == done2).all() and ask == ask2 and labels == known[right + extra:].sum()
            assert sel[:right].sum() == (min(m, right) if m <= u.ne else right)
