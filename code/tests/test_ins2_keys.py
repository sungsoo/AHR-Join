"""The calls of the README on a batch in which exact keys link some queries: a second score, and lists in turn, with the default tier for loose keys."""
import random

import pytest

from txagentrag.join import JoinRecord, residual_contract
from txagentrag.join.cut import OneCutJoinEngine
from txagentrag.join.lists import ListsJoinEngine
from txagentrag.join.statements import StatementCanonicalizer, encode


def batch(strict, loose, W=1200, seed=5):
    """statements; a share ``strict`` of the queries copies its record, a share ``loose`` has another ending of the subject, so that the loose tier proposes the record and the oracle confirms it, the others have a new subject"""
    rng = random.Random(seed); left, right = [], []
    for i in range(2 * W):
        block, quals = {"target": f"relation {i % 20}"}, [(f"q{k}", rng.randrange(6)) for k in range(3)]; left.append(JoinRecord(f"L{i}", encode(f"s{i}-a", f"o{i % 50}", quals), block, truth_key=str(i)))
        if i < W:
            u = rng.random(); right.append(JoinRecord(f"R{i}", encode(f"s{i}-a" if u < strict else f"s{i}-b" if u < strict + loose else f"new{i}", f"o{i % 50}", quals), block, truth_key=str(i)))
    return left, right


def engines(left, right, **kw):
    """one score, a second score, two lists; the lists hold every pair of a block, by two different orders"""
    c = residual_contract(random_seed=3, **kw); rng = random.Random(8); value = {}; order = lambda l, r: value.setdefault((l.key, r.key), rng.random() + (l.truth_key == r.truth_key))
    blocks = {}
    for l in left:
        blocks.setdefault(l.qualifiers["target"], []).append(l)
    pairs = [(l, r) for r in right for l in blocks[r.qualifiers["target"]]]; lists = {n: [(l.key, r.key) for l, r in sorted(pairs, key=lambda p: (-f(*p), p[0].key, p[1].key))] for n, f in (("value", order), ("other", lambda l, r: rng.random() + .5 * (l.truth_key == r.truth_key)))}
    return {"one score": lambda: OneCutJoinEngine(c, canonicalizer=StatementCanonicalizer()), "second score": lambda: OneCutJoinEngine(c, order=order, order_name="value", canonicalizer=StatementCanonicalizer()), "lists": lambda: ListsJoinEngine(c, lists, canonicalizer=StatementCanonicalizer())}


@pytest.mark.parametrize("strict,loose", [(0, 0), (.1, 0), (.5, 0), (.5, .1), (0, .3)])
@pytest.mark.parametrize("name", ["one score", "second score", "lists"])
def test_the_calls_of_the_readme_work_with_keys(name, strict, loose):
    left, right = batch(strict, loose); asked = []; result = engines(left, right)[name]().join(left, right, oracle=lambda l, r: asked.append((l.key, r.key)) or l.truth_key == r.truth_key); t = result.trace
    copies = {r.key for r in right if any(r.representation == l.representation for l in left[int(r.key[1:]):int(r.key[1:]) + 1])}; found = {m.right_key: m.left_key for m in result.matches}
    assert t.certificate_status == "certified" and len(asked) == len(set(asked)) and not copies & {r for _, r in asked}          # a query that a strict key links is never asked about
    assert copies <= set(found) and all(l[1:] == r[1:] for r, l in found.items())
    proposed = {r.key for r in right if f"s:s{r.key[1:]}-b" in r.representation}; assert bool(proposed) == bool(loose) and proposed <= set(found) and proposed <= {r for _, r in asked}          # the loose links are confirmed, one by one
    rest = [r.key for r in right if r.key not in copies]; assert sum(k in found for k in rest) >= .9 * len(rest)


@pytest.mark.parametrize("name", ["second score", "lists"])
def test_without_loose_links_the_tier_changes_nothing(name):
    left, right = batch(.5, 0); out = []
    for tier in ("off", residual_contract().connectivity_tier):
        asked = []; r = engines(left, right, connectivity_tier=tier)[name]().join(left, right, oracle=lambda l, x: asked.append((l.key, x.key)) or l.truth_key == x.truth_key); out.append((asked, sorted((m.left_key, m.right_key) for m in r.matches), r.trace.certificate_status))
    assert out[0] == out[1]
