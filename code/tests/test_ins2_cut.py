"""Experiment 16: the engine with one cut against a literal re-implementation, and its certificate."""
import math
import random

import pytest

from .test_ins1_floor import FakeCanon
from txagentrag.join.cut import OneCutJoinEngine, tolerated
from txagentrag.join.models import JoinRecord
from txagentrag.join.presets import residual_contract


class Table(FakeCanon):
    def __init__(self, score):
        self.score = score

    def tanimoto(self, a, b):
        return self.score[a.raw, b.raw]


def batch(seed, W=400, size=6, exact=30):
    """W queries in blocks of ``size`` records; three quarters have a partner, whose score is usually but not always high"""
    rng = random.Random(seed); left, right, score = [], [], {}
    for i in range(W):
        q = {"target": f"T{i}"}; partner = rng.randrange(size) if rng.random() < .75 else -1
        for j in range(size):
            left.append(JoinRecord(f"L{i}.{j}", f"l{i}.{j}", q, truth_key=f"p{i}" if j == partner else f"x{i}.{j}")); score[f"l{i}.{j}", f"r{i}"] = rng.random() * (.6 if j != partner else 1)
        right.append(JoinRecord(f"R{i}", f"r{i}", q, truth_key=f"p{i}"))
    for i in range(exact):
        q = {"target": f"E{i}"}; left.append(JoinRecord(f"LE{i}", f"same{i}", q, truth_key=f"e{i}")); right.append(JoinRecord(f"RE{i}", f"same{i}", q, truth_key=f"e{i}"))
    return left, right, score


def run(data, **kw):
    left, right, score = data; asked = []
    e = OneCutJoinEngine(residual_contract(connectivity_tier="off", **kw), canonicalizer=Table(score)); r = e.join(left, right, oracle=lambda l, x: asked.append((l.key, x.key)) or l.truth_key == x.truth_key)
    return e, r, asked


@pytest.mark.parametrize("seed", range(4))
def test_engine_equals_a_literal_loop(seed):
    data = left, right, score = batch(seed); e, r, asked = run(data, random_seed=seed); assert r.trace.certificate_status == "certified" and len(asked) == len(set(asked)) == r.trace.calibration_oracle_calls + r.trace.oracle_calls
    order = list(right); random.Random(seed).shuffle(order); lists = {}
    for x in right:
        lists[x.key] = sorted(((score[l.representation, x.representation], l) for l in left if l.qualifiers == x.qualifiers and (l.representation, x.representation) in score and score[l.representation, x.representation] >= .10), key=lambda z: -z[0])
    values, found, want = [], {}, []
    for x in order:                                                              # calibration
        if len(values) == 100:
            break
        if x.key.startswith("RE"):
            continue
        found[x.key] = None
        for i, (s, l) in enumerate(lists[x.key]):
            want.append((l.key, x.key))
            if l.truth_key == x.truth_key:
                values.append(s / math.sqrt(i + 1)); found[x.key] = l.key; break
    cut = sorted(values)[1]; assert e.cut == cut
    for x in right:                                                              # execution
        if x.key.startswith("RE") or x.key in found:
            continue
        for i, (s, l) in enumerate(lists[x.key]):
            if s / math.sqrt(i + 1) >= cut:
                want.append((l.key, x.key))
                if l.truth_key == x.truth_key:
                    found[x.key] = l.key; break
    assert sorted(want) == sorted(asked) and {m.right_key: m.left_key for m in r.matches if not m.right_key.startswith("RE")} == {k: v for k, v in found.items() if v}


def test_wrong_certificates_stay_below_the_level():
    data = left, right, score = batch(9, W=900); U = {}
    for i, x in enumerate(right[:900]):
        s = sorted((score[f"l{i}.{j}", x.representation], left[6 * i + j].truth_key == x.truth_key) for j in range(6))[::-1]; hit = next((k for k, (v, t) in enumerate(s) if t and v >= .10), None)
        if hit is not None:
            U[x.key] = s[hit][0] / math.sqrt(hit + 1)
    bad = 0
    for seed in range(150):
        e, r, _ = run(data, random_seed=seed); bad += sum(v >= e.cut for v in U.values()) < .95 * len(U)
    assert bad <= 14                                                             # at most .05 in expectation; 14 of 150 has probability below .02 at .05


def test_what_it_needs():
    assert (tolerated(100, .95, .95), tolerated(59, .95, .95), tolerated(58, .95, .95)) == (1, 0, -1)
    with pytest.raises(ValueError):
        OneCutJoinEngine(residual_contract(max_limit=10))
    small = run(batch(3, W=60)); assert small[1].trace.certificate_status == "exhaustive"
    a, b = run(batch(1))[1].trace, run(batch(1), threshold=.12)[1].trace; assert a.contract_commitment != b.contract_commitment


@pytest.mark.parametrize("seed", range(4))
def test_a_second_score_orders_the_pairs_and_the_first_keeps_the_candidates(seed):
    """experiment 19: the floor uses the similarity, everything else the second score; compared with a literal loop"""
    left, right, score = batch(seed); rng = random.Random(100 + seed); truth = {l.representation: l.truth_key for l in left}; second = {k: round(rng.random() * .5 + .5 * (truth[k[0]] == "p" + k[1][1:]), 2) for k in score}; asked = []
    e = OneCutJoinEngine(residual_contract(connectivity_tier="off", random_seed=seed), order=lambda l, r: second[l.representation, r.representation], order_name="second", canonicalizer=Table(score))
    r = e.join(left, right, oracle=lambda l, x: asked.append((l.key, x.key)) or l.truth_key == x.truth_key); by = {}
    for (l, x), s in score.items():
        if s >= .10:
            by.setdefault(x, []).append((-second[l, x], -s, l))
    truth_of = {x.representation: x.truth_key for x in right}; want, values, hit, order = set(), [], {}, list(right); random.Random(seed).shuffle(order)
    walk = lambda x: [(-t / math.sqrt(i + 1), l) for i, (t, _, l) in enumerate(sorted(by.get(x, [])))]
    for x in (x.representation for x in order if not x.key.startswith("RE")):
        if len(values) == 100:
            break
        hit[x] = None
        for v, l in walk(x):
            want.add((l, x))
            if truth[l] == truth_of[x]:
                values.append(v); hit[x] = l; break
    cut = sorted(values)[1]; assert e.cut == cut and r.trace.calibration_oracle_calls == len(want)
    for x in (x.representation for x in right if not x.key.startswith("RE") and x.representation not in hit):
        for v, l in walk(x):
            if v < cut:
                break
            want.add((l, x))
            if truth[l] == truth_of[x]:
                hit[x] = l; break
    name = {z.key: z.representation for z in (*left, *right)}; assert {(name[a], name[b]) for a, b in asked} == want and len(asked) == len(want)
    assert {name[m.right_key]: name[m.left_key] for m in r.matches if not m.right_key.startswith("RE")} == {x: l for x, l in hit.items() if l}
    plain = run((left, right, score), random_seed=seed)[1]; assert plain.trace.contract_commitment != r.trace.contract_commitment


def test_a_second_score_needs_a_name():
    with pytest.raises(ValueError):
        OneCutJoinEngine(residual_contract(), order=lambda l, r: 0.)
