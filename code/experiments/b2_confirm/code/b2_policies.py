"""REQ-3 보강 실험의 예산 배분. 같은 확인 예산을 쿼리마다 순위대로 나누어 쓴다. 배열만 다룬다."""
from __future__ import annotations

import numpy as np

NEVER = 10 ** 9


def rank_in_query(q, score, tie):
    """쿼리 안에서의 순위(0이 가장 높음). 점수가 같으면 tie가 큰 쪽, 그다음 주어진 순서."""
    o = np.lexsort((-tie, -score, q))
    qo = q[o]
    r = np.empty(len(o), int)
    r[o] = np.arange(len(o)) - np.searchsorted(qo, qo)
    return r


def verify_in_order(q, lab, order, budget, n_query):
    """order의 차례로 budget번까지 확인한다. 짝이 나온 쿼리는 더 묻지 않는다. (짝을 받은 쿼리, 호출 수)."""
    pos = np.arange(len(order))
    found = np.full(n_query, NEVER)
    found[q[order][lab[order]]] = pos[lab[order]]
    need = pos <= found[q[order]]
    asked = need & (np.cumsum(need) <= budget)
    got = np.zeros(n_query, bool)
    got[q[order][asked & lab[order]]] = True
    return got, int(asked.sum())


def ranked_verify(q, lab, score, tie, budget, n_query):
    """모든 쿼리의 1순위를 먼저, 그다음 2순위를 확인한다. 같은 순위 안에서는 점수가 높은 쌍부터, 같으면 tie 순."""
    k = rank_in_query(q, score, tie)
    return verify_in_order(q, lab, np.lexsort((-tie, -score, k)), budget, n_query)
