"""Several ways to select candidates under one contract: the lists take turns (Proposition 5)."""
import math
import random

import pytest

from txagentrag.join import residual_contract
from txagentrag.join.lists import ListsJoinEngine, in_turn
from .test_ins2_cut import Table, batch, tolerated


def two_lists(score, seed):
    """the list by score, and one by a random score that also holds pairs below every floor"""
    rng = random.Random(seed); a = sorted((p for p, s in score.items() if s >= .3), key=lambda p: (-score[p], p)); other = {p: rng.random() for p in score}; b = sorted((p for p in score if other[p] >= .6), key=lambda p: (-other[p], p)); return a, b


def test_the_lists_take_turns_without_repetition():
    assert in_turn(["a", "b", "c"], ["c", "a", "d"]) == {"a": 0, "b": 2, "c": 1, "d": 5}


@pytest.mark.parametrize("seed", range(5))
def test_the_order_needs_at_most_as_many_times_the_pairs_as_there_are_lists(seed):
    rng = random.Random(seed); pairs = range(300); lists = [rng.sample(pairs, rng.randrange(150, 300)) for _ in range(3)]; order = sorted((t := in_turn(*lists)), key=t.get)
    for own in lists:
        for m in range(1, len(own) + 1):
            assert set(own[:m]) <= set(order[:3 * m])


@pytest.mark.parametrize("seed", range(4))
def test_the_engine_agrees_with_a_literal_loop(seed):
    left, right, score = batch(seed); key_l = {l.representation: l.key for l in left}; key_r = {r.representation: r.key for r in right}; a, b = ([(key_l[l], key_r[x]) for l, x in s] for s in two_lists(score, 50 + seed)); turn = in_turn(a, b); asked = []; name = {r.key: r for r in (*left, *right)}
    e = ListsJoinEngine(residual_contract(connectivity_tier="off", random_seed=seed), {"score": a, "other": b}, canonicalizer=Table(score)); result = e.join(left, right, oracle=lambda l, x: asked.append((l.key, x.key)) or l.truth_key == x.truth_key); own = {}
    for (l, r), t in turn.items():
        own.setdefault(r, []).append((t, l))
    order = list(right); random.Random(seed).shuffle(order); want, turns, hit = set(), [], {}; rest = [r.key for r in order if not r.key.startswith("RE")]; true = lambda l, r: name[l].truth_key == name[r].truth_key
    for r in rest:
        if len(turns) == 100:
            break
        hit[r] = None
        for t, l in sorted(own.get(r, [])):
            want.add((l, r))
            if true(l, r):
                turns.append(t); hit[r] = l; break
    if len(turns) < 100:
        assert result.trace.certificate_status == "exhaustive"; last = math.inf
    else:
        last = sorted(turns, reverse=True)[tolerated(100, .95, .95)]; assert -e.cut == last
    for r in rest:
        for t, l in sorted(own.get(r, [])) if r not in hit else ():
            if t > last:
                break
            want.add((l, r))
            if true(l, r):
                hit[r] = l; break
    assert set(asked) == want and len(asked) == len(want); assert {m.right_key: m.left_key for m in result.matches if not m.right_key.startswith("RE")} == {r: l for r, l in hit.items() if l}


def test_the_lists_are_part_of_the_contract():
    left, right, score = batch(1); L = [(l.key, r.key) for l in left[:20] for r in right[-20:]]; run = lambda lists: ListsJoinEngine(residual_contract(connectivity_tier="off"), lists, canonicalizer=Table(score)).join(left, right, oracle=lambda l, x: l.truth_key == x.truth_key).trace.contract_commitment
    assert run({"a": L}) != run({"a": L[::-1]})
    for bad in ({}, {"a": []}, {"a": [L[0], L[0]]}):
        with pytest.raises(ValueError):
            ListsJoinEngine(residual_contract(), bad)
