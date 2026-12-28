import math, sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_z_confirm as z


def test_tolerated_is_the_largest_level_alpha_count():
    for m in (10, 58, 59, 92, 93, 200, 777):
        c = z.tolerated(m)
        assert (c < 0 or binom.cdf(c, m, .05) <= .05) and binom.cdf(c + 1, m, .05) > .05
    assert z.tolerated(58) == -1 and z.tolerated(59) == 0


def test_formula_matches_a_simulation_for_any_order():
    """T partners in a random order after `right` exact links; the formula knows only N, T and m"""
    rng = np.random.default_rng(1)
    for right, N, m in ((800, 200, 100), (3000, 500, 300), (100, 900, 150)):
        T = right + N; short = 0
        for _ in range(3000):
            t = z.threshold(rng.integers(0, T, m), test=z.exact); kept = T if t is None else t + 1; short += (max(0, kept - right) / N) < .95
        assert abs(short / 3000 - z.hidden(m, N, T)) < .03


def test_aimed_at_the_residual_the_same_formula_stays_below_alpha():
    assert all(z.hidden(m, N, N) <= .05 for m in (59, 100, 400, 2000) for N in (120, 500, 3000))


def test_betting_test_rarely_certifies_a_mean_below_the_target():
    rng = np.random.default_rng(2)
    assert np.mean([z.bet((rng.random(300) < .945).astype(float), .95, .05) for _ in range(2000)]) <= .06
    assert z.bet(np.ones(100), .95, .05)


def test_public_loop_stops_at_the_first_threshold_that_fails():
    pos = np.array([5, 9, 1, 7]); assert z.threshold(pos, goal=.5, test=lambda s, m, a: s.mean() >= .75) == 7
    assert z.threshold(np.array([], int)) is None
