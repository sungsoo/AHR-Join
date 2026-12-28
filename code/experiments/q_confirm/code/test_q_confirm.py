import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_q_confirm as q  # noqa: E402

rng = np.random.default_rng(5)


def world(W=60, seed=1):
    """a small residual with distinct scores: lists of candidate scores (best first) and the place of the partner or -1"""
    r = np.random.default_rng(seed); size = r.integers(0, 9, W); sims = [np.sort(r.random(k) * .9 + .1)[::-1] for k in size]; rank = np.array([r.integers(0, k) if k and r.random() < .7 else -1 for k in size]); return size, sims, rank


class Fake:
    def __init__(self, size, rank):
        self.W, self.n0, self.rank, self.has = len(size), size, rank, rank >= 0; self.N = int(self.has.sum()); self.asked = np.zeros(self.W, int); self.key_calls = 0; self.scan = np.where(self.has, rank + 1, size)


def test_deliver_equals_a_loop_that_asks_the_oracle():
    size, sims, rank = world(); c = Fake(size, rank); O = q.Orders(c, np.concatenate(sims))
    for o in O.key:
        for t in range(20):
            vis = rng.random(c.W) < .3; value = float(rng.choice(O.partner[o][c.has])); calls = found = 0
            for i in range(c.W):
                a = {"mixed": sims[i] / np.sqrt(1 + np.arange(size[i])), "score": sims[i], "rank": -np.arange(size[i], dtype=float)}[o]
                for j in range(size[i]):                                                # best first; a visited query is scanned to its partner, another one down to the cut
                    if vis[i] or a[j] >= value:
                        calls += 1
                        if j == rank[i]:
                            found += 1; break
            r = O.deliver(o, value, vis); assert (round(r[0] * c.N), r[1]) == (found, calls)


def test_orders_keep_the_list_of_every_query():
    size, sims, rank = world(seed=4)                                                    # within a query every order asks the best candidate first
    for s in sims:
        assert (np.diff(q.order_value(s, np.arange(len(s)))) < 0).all()


def test_cut_tolerates_what_the_exact_test_tolerates():
    a = rng.random(100); assert q.cut(a, 100) == np.sort(a)[1] and q.cut(a[:59], 59) == a[:59].min() and q.cut(a[:58], 58) is None


def test_wrong_cuts_stay_below_the_level_for_any_order():
    N, n = 300, 100; bad = 0; runs = 20000                                              # partners in the order 0 (last) ... N-1; a simple random sample; a cut is wrong if it leaves out more than 5%
    for _ in range(runs):
        bad += q.cut(rng.choice(N, n, replace=False).astype(float), n) > .05 * N
    assert bad / runs <= .05
