"""중심 주장 확인 실험의 임계값 선택 방법. 점수 배열만 다루며 엔진과 데이터에 의존하지 않는다.

점수는 참 대응의 유사도다. 임계값 t에서 점수 >= t이면 참 대응이 후보로 남는다(성공).
격자는 엄격한 값에서 느슨한 값 순서다. 인증할 수 없으면 None(거부)을 돌려준다.
"""
from __future__ import annotations

from functools import lru_cache
from math import log

import numpy as np
from scipy.stats import beta

FINE = tuple(round(0.99 - 0.01 * i, 2) for i in range(89))  # .99 ~ .11 (주 격자)
COARSE = (0.99, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.15)  # 보조 격자
FLOOR = 0.10  # 점수 바닥 z0. 두 격자 모두 이 값보다 크다.


@lru_cache(maxsize=None)
def cp_table(n: int, confidence: float) -> np.ndarray:
    """성공 0..n에 대한 단측 Clopper-Pearson 하한."""
    a = 1.0 - confidence
    out = np.zeros(n + 1)
    if n:
        s = np.arange(1, n)
        out[1:n] = beta.ppf(a, s, n - s + 1)
        out[n] = a ** (1.0 / n)
    return out


def select_cp(scores, grid, target, confidence=0.95, procedure="fixed_sequence", exact=0):
    """하한이 target 이상인 가장 엄격한 임계값. exact는 항상 성공으로 세는 정확 식별 수(전체 범위용)."""
    scores = np.asarray(scores, float)
    g = np.asarray(grid)
    n = len(scores) + exact
    if n == 0:
        return None
    conf = confidence if procedure == "fixed_sequence" else 1.0 - (1.0 - confidence) / len(g)
    ok = cp_table(n, conf)[(scores[:, None] >= g).sum(0) + exact] >= target
    return float(g[np.argmax(ok)]) if ok.any() else None


def slack_target(n_exact: int, n_residual: int, target=0.95) -> float:
    """BaS 보조정리 5.1의 환산 목표. 잔여의 참 대응 수를 그 상한인 잔여 쿼리 수로 바꿔 쓴다."""
    if n_residual <= 0:
        return 0.0
    return max(0.0, target - (1.0 - target) * n_exact / n_residual)


def betting_passes(obs, m, delta, variant="paper"):
    """BARGAIN 보조정리 B.1의 검정. obs는 (표본 순서, 임계값) 0/1 배열. 평균 >= m으로 판정한 열이 True.

    paper: lambda_i = sqrt(2 ln(2/delta) / (i ln(i+1) sigma^2_{i-1})), 원문 식 (15).
    official: 공식 구현(ucbepic/BARGAIN, MIT)의 고정 표본 방식. 분모의 i ln(i+1)을 표본 크기 n으로 바꾼다.
    """
    x = np.asarray(obs, float)
    n = x.shape[0]
    if n == 0:
        return np.zeros(x.shape[1], bool)
    i = np.arange(1, n + 1)[:, None]
    mu = (0.5 + np.cumsum(x, 0)) / (i + 1)
    var = (0.25 + np.cumsum((x - mu) ** 2, 0)) / (i + 1)
    prev = np.vstack([np.full((1, x.shape[1]), 0.25), var[:-1]])
    denom = i * np.log(i + 1) if variant == "paper" else n
    lam = np.minimum(np.sqrt(2.0 * log(2.0 / delta) / (denom * prev)), 0.75 / m)
    wealth = np.cumsum(np.log1p(lam * (x - m)), 0)
    return wealth.max(0) >= log(1.0 / delta)


def select_bargain(scores, grid, target, delta=0.05, variant="paper"):
    """BARGAIN 4.2.1절 균등 표본 방식. scores는 뽑은 순서를 지키며, 정확 식별은 점수 1.0으로 넣는다."""
    g = np.asarray(grid)
    obs = np.asarray(scores, float)[:, None] >= g
    ok = betting_passes(obs, target, delta, variant)
    if variant == "official":  # 느슨한 쪽에서 시작해 처음 실패하면 멈춘다
        ok = ok & (obs.mean(0) >= target)
        ok = np.logical_and.accumulate(ok[::-1])[::-1]
    return float(g[np.argmax(ok)]) if ok.any() else None
