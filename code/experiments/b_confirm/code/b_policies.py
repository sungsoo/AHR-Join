"""REQ-3 남은 비교의 방법: SUPG(재현율 목표), 같은 예산의 순서 확인, 도구만 쓰는 연결. 배열만 다룬다.

SUPG: Kang 외, PVLDB 2020(arXiv 2004.00827) Algorithm 4(IS-CI-R). 기록 하나 = 쿼리와 후보의 쌍 하나.
"""
from __future__ import annotations

import numpy as np

DELTA = 0.05
# Algorithm 4는 UB, LB에 실패 확률 d = DELTA / 2를 준다. 원문 식 (7), (8)은 sqrt(2 ln(1/d)), 공개 코드는 sqrt(2 ln(1/(2d))).
COEF = {"paper": float(np.sqrt(2 * np.log(2 / DELTA))), "official": float(np.sqrt(2 * np.log(1 / DELTA)))}
NEVER = 10 ** 9  # 바닥 이상에 참 대응이 없는 쿼리의 순위


def supg_sample(a, s, rng):
    """대리 점수의 제곱근에 비례한 가중치와 균등 분포를 .9 : .1로 섞어 복원 추출한다. (뽑힌 위치, 보정 계수)."""
    n = len(a)
    w = np.sqrt(a)
    w = .9 * w / w.sum() + .1 / n
    S = rng.choice(n, s, p=w)
    return S, (1 / n) / w[S]


def supg_count(a, labels, S, m, coef, target=0.95, public=False):
    """SUPG Algorithm 4. 고른 앞쪽 쌍의 수. a는 내림차순, labels는 S의 정답이다.

    원문 식(기본)과 공개 코드 RecallSelector의 관례(public)는 두 곳이 다르다.
    1. 점수가 같은 쌍: 원문은 임계값이므로 함께 고른다. 공개 코드는 순서로 자른다(같은 쌍의 중복 추출도 나뉜다).
    2. 오른쪽 하한이 음수일 때: 0으로 둔다(양은 음수일 수 없으므로 여전히 하한이며 덜 고른다). 공개 코드는 모두 고른다.
    표본에 짝이 하나도 없으면 재현율을 추정할 수 없으므로 어느 쪽이든 모두 고른다.
    """
    n, s = len(a), len(S)
    order = np.argsort(S, kind="stable")
    r, o = S[order], (labels * m)[order]
    cum = np.cumsum(o)
    if cum[-1] == 0:
        return n

    def cut(goal):  # 표본 재현율이 goal 이상이 되는 첫 표본. (그 자리, 고르는 쌍의 수)
        i = min(int(np.searchsorted(cum, goal * cum[-1] - (0 if public else 1e-12))), s - 1)
        return i, int(r[i]) + 1 if public else int(np.searchsorted(-a, -a[r[i]], side="right"))

    i, c = cut(target)
    left = np.arange(s) <= i if public else r < c
    z1, z2 = o * left, o * ~left
    ub = z1.mean() + coef / np.sqrt(s) * z1.std()
    lb = z2.mean() - coef / np.sqrt(s) * z2.std()
    if public and ub / (ub + lb) >= 1:
        return n
    return cut(ub / (ub + max(lb, 0.0)))[1]


def verify_selected(q, j, lab, first, n_query, selected, known):
    """고른 쌍을 쿼리마다 순위 순서로 확인하고 짝이 나오면 멈춘다. 이미 라벨을 단 쌍은 다시 묻지 않는다.

    (짝을 받은 쿼리, 새 oracle 호출 수, 표본에서 이미 짝이 나온 쿼리)."""
    done = np.zeros(n_query, bool)
    done[q[known & lab]] = True
    ask = selected & ~known & ~done[q] & (j <= first[q])
    got = done.copy()
    got[q[selected & lab]] = True
    return got, int(ask.sum()), done


def budgeted_verify(q, lab, score, tie, budget, n_query):
    """모든 쌍을 점수순으로 budget번까지 확인한다. 짝이 나온 쿼리는 더 묻지 않는다. (짝을 받은 쿼리, 호출 수)."""
    o = np.lexsort((-tie, -score))
    pos = np.arange(len(o))
    found = np.full(n_query, NEVER)
    found[q[o][lab[o]]] = pos[lab[o]]
    need = pos <= found[q[o]]
    asked = need & (np.cumsum(need) <= budget)
    got = np.zeros(n_query, bool)
    got[q[o][asked & lab[o]]] = True
    return got, int(asked.sum())


def label_until(cost, start_cost, order, budget):
    """order의 쿼리에 차례로 라벨을 달다가 예산을 넘기 직전에 멈춘다. (라벨을 단 쿼리, 누적 비용)."""
    c = start_cost + np.cumsum(cost[order])
    k = int(np.searchsorted(c, budget, side="right"))
    return order[:k], int(c[k - 1]) if k else int(start_cost)


def best_candidate(q, score, tie):
    """쿼리마다 점수가 가장 높은 쌍의 위치. 점수가 같으면 유사도, 그다음 순위 순서."""
    o = np.lexsort((-tie, -score, q))
    return o[np.r_[True, q[o][1:] != q[o][:-1]]] if len(o) else o


def f1_threshold(score, correct, positives):
    """쿼리별 최고 후보의 점수와 정오로 F1이 가장 큰 임계값을 고른다. 같으면 엄격한 쪽(정밀도에 유리)."""
    if len(score) == 0:
        return np.inf
    o = np.argsort(-score, kind="stable")
    s, c = score[o], np.cumsum(correct[o])
    last = np.r_[s[1:] != s[:-1], True]  # 같은 점수는 함께 연결된다
    f1 = 2 * c / (np.arange(1, len(s) + 1) + positives)
    i = np.flatnonzero(last)[np.argmax(f1[last])]
    return float(s[i])
