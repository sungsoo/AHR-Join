"""python -m pytest test_o_confirm.py   small checks of experiment 19 on made-up candidates"""
import numpy as np

import run_o_confirm as o


def toy(rng, W=400, N=260, length=6):
    n0 = np.full(W, length); m = W * length; truth = np.zeros(m, bool); has = rng.permutation(W)[:N]; truth[has * length + rng.integers(0, length, N)] = True
    s = -np.sort(-rng.random((W, length)), 1).ravel(); t = np.where(truth, .5, 0) + .6 * rng.random(m)
    return {"easy": np.zeros(m, bool), "n0": n0, "similarity": s, "partner": truth, "asked": np.zeros(W, int), "key_calls": 0, "exact_right": 0, "exact_wrong": 0, "jaccard": t, "tfidf": t, "trigram": t, "neural": t}


def test_the_order_does_not_change_which_partners_count():
    Q = toy(np.random.default_rng(1)); a, b = o.lm.Residual(Q, Q["similarity"]), o.lm.Residual(Q, Q["trigram"]); assert a.N == b.N == 260 and np.array_equal(a.has, b.has) and a.W == b.W


def test_a_better_order_costs_less_and_stays_safe(tmp_path, monkeypatch):
    Q = toy(np.random.default_rng(2)); [Q.pop(k) for k in ("easy",)]; np.savez(tmp_path / "pairs_acm_first.npz", **Q); monkeypatch.setattr(o, "REPS", 300); monkeypatch.setattr(o, "METHOD_REPS", 5); r = o.simulate((tmp_path, "acm_first"))["one cut"]
    assert r["trigram"]["calls"] < r["learned"]["calls"] and r["trigram"]["low"] <= .08 and r["learned"]["low"] <= .08


def test_one_cut_against_a_literal_loop():
    rng = np.random.default_rng(3); Q = toy(rng); c = o.lm.Residual(Q, Q["trigram"]); value = o.lm.spread(c, Q["similarity"]); O = o.lm.Cut(c, value); n, drawn = c.draw(rng); s = drawn[c.has[drawn]]; vis = np.zeros(c.W, bool); vis[drawn] = True; got = O.deliver("mixed", o.q.cut(O.partner["mixed"][s], n), vis)
    lists = []
    for k in range(c.W):
        at = np.arange(6 * k, 6 * k + 6); at = at[np.lexsort((np.arange(6), -Q["similarity"][at], -Q["trigram"][at]))]; lists.append([(Q["trigram"][i] / np.sqrt(j + 1), Q["similarity"][i], bool(Q["partner"][i])) for j, i in enumerate(at)])
    first = {k: next(j for j, t in enumerate(lists[k]) if t[2]) for k in range(c.W) if any(t[2] for t in lists[k])}; sample = [k for k in drawn if k in first]; tail = sorted(lists[k][first[k]][0] for k in sample); level = tail[o.z.tolerated(n, .95, .05)]; calls = found = 0
    for k in range(c.W):
        for j, (t, _, true) in enumerate(lists[k]):
            if not vis[k] and t < level:
                continue
            calls += 1
            if true:
                found += 1; break
    assert got[:2] == (found / len(first), calls)
