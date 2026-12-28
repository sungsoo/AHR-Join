"""Unit tests on invented records; no benchmark data."""
import random

import numpy as np

import run_n_confirm as n
from analyze_n_confirm import judge


def toy(m=400, seed=3):
    rng = random.Random(seed); left, right, partners = [], [], {}
    for i in range(m):
        t = frozenset(f"w{rng.randrange(90)}" for _ in range(6)); left.append((f"L{i}", (f"k{i}",) if i % 3 else (f"d{i // 6}",), t))
        q = frozenset(x if rng.random() > .3 else f"w{rng.randrange(90)}" for x in t)
        right.append((f"R{i}", (f"k{i}",) if i % 4 == 0 else (f"d{i // 6}",) if i % 3 == 0 else None, q))
        if i % 5:
            partners[f"R{i}"] = {f"L{i}"} | ({f"L{(i + 1) % m}"} if i % 7 == 0 else set())
    return left, right, partners


def test_profile_agrees_with_a_plain_loop():
    left, right, partners = toy(); p = n.profile(left, right, partners, chunk=37)
    for j, (rid, key, t) in enumerate(right):
        hits = [l for l in left if key is not None and l[1] == key]; own = partners.get(rid, set())
        assert p["exact"][j] == (len(hits) == 1) and p["exact_ok"][j] == (len(hits) == 1 and hits[0][0] in own) and p["positive"][j] == bool(own)
        if len(hits) == 1:
            continue
        s = sorted(((-len(t & l[2]) / len(t | l[2]), i, l[0]) for i, l in enumerate(left) if len(t & l[2]) / len(t | l[2]) >= .10))
        at = [k for k, x in enumerate(s) if x[2] in own]
        assert p["rank"][j] == (at[0] if at else -1) and p["scan_calls"][j] == (at[0] + 1 if at else len(s))
        assert np.allclose(p["scores"][j], [-x[0] for x in s])


def test_outcome_agrees_with_measure_k_of_the_earlier_experiments():
    w = n.KWorkload(n.profile(*toy())); rng = np.random.default_rng(1); out = n.evaluate(w, np.random.default_rng(5), 60, 1)
    d = w.draw(np.random.default_rng(5), 60); m = w.measure_k(n.T0, int(next(iter(out["ahr"]["limits"]))), d)
    assert np.isclose(out["ahr"]["all"], m["final_residual_recall"]) and np.isclose(out["ahr"]["cost"], m["cost_ratio"])
    assert np.isclose(out["ahr"]["overall"], m["overall_final_recall"])
    assert n.evaluate(w, rng, int(w.has.sum()), 1)["status"] == "exhaustive"


def test_words_and_verdicts():
    assert n.words("Köpcke, H.: Data-Matching 2.0") == ["kopcke", "h", "data", "matching", "2", "0"]
    r = lambda a, s, c, x: {"status": "sampled", "reps": 2000, "ahr": {"all": a, "below_count": x, "cost": c, "cost_sd": .05}, "slack": {"all": s}}
    ok = judge([{"pair": "a", "rule": r(.98, .90, .2, 10)}, {"pair": "b", "rule": r(.98, .98, .3, 0)}])
    assert ok["supported"] == {"H1": True, "H2": True, "H3": True} and ok["estimates"]["H2"]["b"]["label"] == "none"
    no = judge([{"pair": "a", "rule": r(.98, .97, .6, 150)}, {"pair": "b", "rule": {"status": "exhaustive"}}])
    assert no["supported"] == {"H1": False, "H2": False, "H3": False}


def test_year_is_a_number_in_any_spelling():
    assert [n.year_of(x) for x in ("1997", "1997.0", " 1997 ", "", None, "n/a")] == [1997, 1997, 1997, None, None, None]
