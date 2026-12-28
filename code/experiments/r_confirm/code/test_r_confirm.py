import numpy as np
import run_r_confirm as r


def test_rule_and_cap():
    assert r.rule(1000) == 100 and r.rule(20741) == 519
    ones = np.ones(100)
    assert r.select(ones, np.zeros(100, int), .95) == 1
    assert r.select(ones, np.full(100, 60), .95) == 0          # only the unlimited scan passes
    assert r.select(ones, np.full(100, 60), .95, cap=20) is None  # the cap turns the same sample into a refusal
    assert r.select(ones, np.full(100, 7), .95, cap=20) == 10


def test_same_choice_as_locked_code():
    rng = np.random.default_rng(0)
    for _ in range(200):
        s, k = rng.uniform(.1, 1, 100), rng.geometric(.3, 100) - 1
        assert r.select(s, k, .95) == r.rw.select_k_cp(s, k, .95)


def test_judge_needs_every_criterion():
    import analyze_r_confirm as an
    e = lambda b, **k: {"below": b, **k}
    def seed(i, gap, cost, bad):
        j = i * 1e-4
        ev = {"n100": {"ahr": {"decidable": .99}, "slack": {"decidable": .99 - gap - j}, "cap10": e(.01 + j)}, "rule": {"ahr": e(bad + j, cost=cost + j)}}
        return ev
    st = lambda c, b: [{"pi80": seed(i, 0, c, b), "natural": seed(i, 0, c, b)} for i in range(20)]
    ab = lambda g, b: [{k: seed(i, g, .3, b)} for i in range(20) for k in "AB"]
    full = [{"all": seed(i, .05, .1, .01)} for i in range(8)]
    assert all(an.judge(st(.4, .01), ab(.08, .01), full)["supported"].values())
    x = an.judge(st(.6, .06), ab(.03, .01), full)["supported"]
    assert not x["H1"] and x["H2"] and not x["H3"] and not x["H4"]
