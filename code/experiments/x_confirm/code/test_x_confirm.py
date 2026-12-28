"""python -m pytest -q test_x_confirm.py"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_x_confirm as x


def make(exact, ranks, empty, wrong=0):
    """a small case: exact links, residual queries with the given ranks, residual queries without a partner"""
    n = exact + len(ranks) + empty; ex = np.arange(n) < exact; rank = np.r_[np.full(exact, -1), ranks, np.full(empty, -1)].astype(np.int32); q = "c|k|s|"
    return {"c|k|exact": ex, "c|k|right": np.arange(n) < exact - wrong, "c|k|positive": np.arange(n) < exact + len(ranks), "c|k|asked": np.zeros(n, np.int32), q + "rank": rank,
            q + "truth": np.where(rank >= 0, .5, np.nan), q + "n0": np.where(ex, 0, 60).astype(np.int32), q + "n1": np.where(ex, 0, 60).astype(np.int32)}


def test_window_by_hand():
    c = x.Case(make(800, [0] * 160 + [2] * 30 + [30] * 10, 50), "c", "k", "s"); w = c.window(.95)          # recall .80 at one, .95 at three candidates
    assert c.pi == .8 and abs(w["slack"] - .75) < 1e-9 and w["largest_short_limit"] == 2 and w["in_window"] == [2, 1]
    assert x.Case(make(0, [0] * 160 + [2] * 40, 0), "c", "k", "s").window(.95)["in_window"] == []


def test_wrong_links_do_not_count():
    assert x.Case(make(800, [0] * 200, 0, wrong=100), "c", "k", "s").pi == 700 / 900


def test_formula_equals_direct_count():
    """P(all limits down to K0 pass) = P(K0 passes), also with several limits below the target"""
    N, n, c = 300, 100, 9; rank = np.r_[np.zeros(240), np.full(30, 1), np.full(20, 4), np.full(10, 40)]; rng = np.random.default_rng(0); hits = 0
    for _ in range(4000):
        r = rank[rng.permutation(N)[:n]]; fail = {k: int((r >= (k or 10 ** 9)).sum()) for k in x.v.LADDER}; kept = None
        for k in x.v.LADDER:
            if fail[k] > c:
                break
            kept = k
        hits += kept is not None and (rank < (kept or 10 ** 9)).mean() < .95
    assert abs(hits / 4000 - hypergeom.cdf(c, N, 30, n)) < .03          # K0 = 3 misses 30 of 300


def test_risk_and_supg_run():
    p = make(800, [0] * 160 + [2] * 30 + [30] * 10, 50); x.REPS = 300; r = x.risk((p, "c", "k", "s", None, 0, (.95,))); o = {q["policy"]: q for q in r["policies"]}
    assert abs(o["overall"]["predicted_short"] - o["overall"]["simulated_short"]) < .08 and o["residual"]["predicted_short"] <= .05 and o["overall"]["simulated_short"] < 1
    c = x.Case(p, "c", "k", "s"); s = x.supg_whole(c.n0, c.rank, c.right, 0, {"rank": lambda j: 1 / (1. + j)}, [2000] * 20, np.random.default_rng(1), 0, c.asked)
    assert set(s) == {"rank, formulas", "rank, public code"} and all(.5 < z["recall"] <= 1 and z["overall"] >= z["recall"] for z in s.values())
