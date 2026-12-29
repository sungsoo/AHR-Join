"""One contract for several ways to select candidates (Proposition 5 of the paper).

A floor on one score hides partners, and a choice among several scores can lose partners again. This engine needs no choice: every
way gives a list of candidate pairs, best first, and the certificate covers every partner that at least one list contains. The lists
take turns: the best pair of each list, then the second best, and so on, without repetition. This order is fixed before calibration,
so one cut through it has the guarantee of every fixed order, and to reach the same partners it selects at most (number of lists)
times as many pairs as the best single list.

    lists = {"titles": [(left_key, right_key), ...], "names": [...]}      # pairs of all queries, best pair first
    ListsJoinEngine(residual_contract(), lists).join(left, right, oracle=oracle)
"""
from __future__ import annotations

import hashlib
import math

from .cut import OneCutJoinEngine


def in_turn(*lists):
    """{pair: turn} for lists of pairs, best first: a pair has the first turn at which some list names it"""
    k, turn = len(lists), {}
    for j, pairs in enumerate(lists):
        for i, pair in enumerate(pairs):
            t = i * k + j
            if t < turn.get(pair, math.inf):
                turn[pair] = t
    return turn


class _EveryPair:
    """identity as before; the lists, not a similarity, decide which pairs are candidates"""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def tanimoto(self, a, b):
        return 1.0

    def bulk_tanimoto(self, items, query):
        return [1.0] * len(items)


class ListsJoinEngine(OneCutJoinEngine):
    def __init__(self, contract=None, lists=None, **kw):
        if not lists or not all(lists.values()):
            raise ValueError("give at least one list of candidate pairs, and no empty one")
        for name, pairs in lists.items():
            if len(set(pairs)) != len(pairs):
                raise ValueError(f"the list {name!r} names a pair twice")
        self._turn = in_turn(*lists.values()); self._own = {}
        for (l, r), t in self._turn.items():
            self._own.setdefault(r, {})[l] = -float(t)
        digest = hashlib.sha256(repr(sorted(self._turn.items())).encode()).hexdigest()
        super().__init__(contract, order=lambda l, r: self._own.get(r.key, {}).get(l.key, -math.inf), order_name=f"in turn ({', '.join(lists)}) {digest}", **kw)
        self.canonicalizer = _EveryPair(self.canonicalizer)

    def _values(self, items, right):
        return [self._value(item, right) for item in items]                     # the turn itself, without the square root of the place

    def _candidate_set(self, right, block, left_canon, right_canon, threshold):
        own = self._own.get(right.key, {}); items = [(l, 1.0, 1.0, 1.0) for l in block if l.key in own and self._compatible(self._q(l), self._q(right))]
        items.sort(key=lambda item: -own[item[0].key])
        return items if self.cut is None else [item for item in items if own[item[0].key] >= self.cut]
