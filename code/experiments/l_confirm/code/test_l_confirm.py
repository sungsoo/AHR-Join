import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l_confirm as l  # noqa: E402


def world(W=40, seed=3):
    """questions of a small residual: one partner in some of the lists, similarities best first"""
    r = np.random.default_rng(seed); n0 = r.integers(0, 7, W); sim = np.concatenate([np.sort(np.round(r.random(k), 1))[::-1] for k in n0]); truth = np.zeros(len(sim), bool); start = np.cumsum(n0) - n0
    for i in range(W):
        if n0[i] and r.random() < .7:
            truth[start[i] + r.integers(0, n0[i])] = True
    return {"n0": n0, "similarity": sim, "partner": truth, "easy": np.zeros(len(sim), bool), "asked": np.zeros(W, int), "key_calls": 0, "exact_right": 50, "exact_wrong": 2}


def test_the_order_of_a_model_is_a_permutation_of_the_same_candidates():
    Q = world(); p = np.random.default_rng(1).random(len(Q["partner"])); c = l.Residual(Q, p); start = np.cumsum(Q["n0"]) - Q["n0"]
    for i in range(c.W):
        a = slice(start[i], start[i] + Q["n0"][i]); o = np.argsort(-p[a], kind="stable"); assert np.array_equal(c.sim[a], p[a][o]) and np.array_equal(c.truth[a], Q["partner"][a][o])
        assert c.rank[i] == (np.flatnonzero(Q["partner"][a][o])[0] if Q["partner"][a].any() else -1)


def test_spread_has_no_ties_and_keeps_the_mixed_order():
    Q = world(); c = l.Residual(Q, Q["similarity"]); w = l.spread(c, Q["similarity"]); assert len(np.unique(w)) == len(w); mixed = l.q.order_value(c.sim, np.arange(len(w)) - c.start[c.who]); o = np.argsort(-w); assert (np.diff(mixed[o]) <= 0).all()
    for i in range(c.W):
        assert (np.diff(w[c.who == i]) < 0).all()                                       # within a query the best candidate comes first


def test_a_right_verifier_gives_the_scan_when_the_residual_is_small():
    Q = world(); c = l.Residual(Q, Q["similarity"]); r = l.believed(c, l.spread(c, Q["similarity"]), c.truth, np.random.default_rng(2)); assert r[0] == 1 and r[2] == 0 and r[1] == c.scan.sum()


def test_overlooked_partners_and_wrong_links_are_counted():
    Q = world(); c = l.Residual(Q, Q["similarity"]); v = l.spread(c, Q["similarity"]); rng = np.random.default_rng(2); assert l.believed(c, v, np.zeros(len(c.truth), bool), rng)[0] == 0
    r = l.believed(c, v, np.ones(len(c.truth), bool), rng); n = (c.n0 > 0).sum(); assert r[0] == (c.rank == 0).sum() / c.N and np.isclose(r[2], 1 - (c.rank == 0).sum() / n)


def test_prompt_names_the_fields():
    a = {"title": "A  study", "authors": "", "venue": "vldb", "year": "2001"}; t = l.prompt("publication", a, a); assert "Record 1: title: A study, venue: vldb, year: 2001" in t and "same publication" in t
    assert l.text("product", {"title": "x 1", "manufacturer": "m", "price": None}) == "name: x 1, manufacturer: m"
