import numpy as np
import run_w_confirm as rw
from run_k_confirm import KWorkload

ST = [(f"s{i%90}", f"r{i%4}", f"o{i}", (("q1", f"a{i%9}"), ("q2", f"b{i%5}"))) for i in range(1500)]


def work(seed=3, **k):
    return KWorkload(rw.profile(*rw.perturb(ST, seed), **k))


def test_perturbation_is_reproducible_and_marks_unmatched():
    a, b = rw.perturb(ST, 5), rw.perturb(ST, 5)
    assert a == b and len(a[1]) == len(ST)
    assert {x[0] for x in a[1] if x[6]} == set(range(len(ST))) - {x[0] for x in a[0]}


def test_every_partner_is_found_or_reported_below_floor():
    w = work()
    assert w.pos - int(w.has.sum()) >= 0 and (w.rank[w.has] >= 0).all()
    assert w.scan[w.has].tolist() == (w.rank[w.has] + 1).tolist()


def test_no_noise_matches_the_noise_free_path():
    r = rw.noisy(work(), np.random.default_rng(1), 0.0, reps=30)
    assert r["wrong_link_rate"] == 0 and r["certified_below"] <= .1


def test_noise_breaks_links():
    assert rw.noisy(work(), np.random.default_rng(1), 0.05, reps=30)["wrong_link_rate"] != 0


def test_subset_keeps_the_requested_mix():
    p = rw.profile(*rw.perturb(ST, 3)); w = KWorkload(rw.subset(p, np.random.default_rng(0), 50, 200, 40))
    assert (w.n_exact, w.n_res, int(w.has.sum())) == (50, 240, 200)


def test_exhaustive_check_has_unit_cost_ratio():
    w = work(); assert w.measure_k(rw.T0, 0, np.array([], int))["cost_ratio"] == 1.0


def test_slack_goal_below_zero_takes_the_cheapest_limit():
    assert rw.select_k_cp(np.ones(100), np.zeros(100, int), -1.0) == 1
