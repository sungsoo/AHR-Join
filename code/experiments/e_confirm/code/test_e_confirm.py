"""python -m pytest test_e_confirm.py   small checks of experiment 22 on made-up candidates (no data needed)"""
import numpy as np

import run_e_confirm as e


def made_up(W=4000, share=.5, seed=1):
    """one partner for a share of the queries; half of the partners have a high similarity of titles, all others only a high learned score"""
    rng = np.random.default_rng(seed); has = rng.random(W) < share; q = np.repeat(np.arange(W), 4); place = np.tile(np.arange(4), W); hit = (place == rng.integers(0, 4, W)[q]) & has[q]; easy = rng.random(W) < .5
    title = np.where(hit & easy[q], .7 + .3 * rng.random(len(q)), .39 * rng.random(len(q))); learned = np.where(hit, .5 + .5 * rng.random(len(q)), .6 * rng.random(len(q)))
    return {"W": W, "every": int(has.sum()), "query": q, "partner": hit, "in learned": learned > .3, "learned": learned, "trigram": title, "title": title}


def test_the_way_counts_scans_as_a_plain_loop_does():
    d = made_up(300); s = e.Way(d, ("learned", None)); k = d["in learned"]
    for r in range(0, 300, 7):
        w = np.flatnonzero(k & (d["query"] == r)); w = w[np.lexsort((-d["learned"][w], -d["trigram"][w]))]; hit = np.flatnonzero(d["partner"][w]); assert s.scan[r] == (hit[0] + 1 if len(hit) else len(w)) and s.has[r] == (len(hit) > 0)


def test_the_choice_prefers_coverage_and_then_the_shorter_list():
    a, b, c = ("title", .6), ("title", .5), ("learned", None); count = {a: 10, b: 20, c: 90}
    assert e.choose({a: 28, b: 29, c: 30}, count) == b and e.choose({a: 29, b: 29, c: 30}, count) == a and e.choose({a: 10, b: 20, c: 30}, count) == c


def test_the_pilot_finds_the_partner_and_knows_which_ways_hold_it():
    d = made_up(500); ways = [("learned", None), ("title", .5)]; has, cost, holds = e.searched(d, ways)
    assert has.sum() == d["every"] and (cost[has] >= 1).all() and holds["learned", None][has].all() and 0 < holds["title", .5].sum() < has.sum() and not holds["title", .5][~has].any()


def test_one_cut_after_a_pilot_is_safe_and_leaves_the_pilot_alone():
    d = made_up(); s = e.Way(d, ("learned", None)); rng = np.random.default_rng(3); short = 0
    for _ in range(300):
        rest = np.ones(d["W"], bool); rest[rng.choice(d["W"], 60, replace=False)] = False; got, ask = s.cut(rest, rng); assert not got[~rest].any() and 0 < ask <= s.scan[rest].sum(); short += got.sum() < .95 * (s.has & rest).sum()
    assert short / 300 <= .08


def test_few_partners_mean_a_complete_search():
    d = made_up(100); s = e.Way(d, ("learned", None)); rest = np.ones(100, bool); got, ask = s.cut(rest, np.random.default_rng(0)); assert (got == s.has).all() and ask == s.scan.sum()


def test_the_halves_share_no_query():
    d = made_up(101); a, b = (e.part(d, h, "x") for h in ("explored", "fresh")); assert a["W"] + b["W"] == 101 and a["partner"].sum() + b["partner"].sum() == d["partner"].sum()
