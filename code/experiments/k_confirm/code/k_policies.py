"""REQ-10 확인 실험의 선택 방법. 성공 = 참 대응의 점수 >= 임계값이고 순위 < K(0부터 셈). K = 0은 무제한이다."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "c1_confirm" / "code"))
from confirm_policies import FINE, betting_passes, cp_table, select_cp  # noqa: E402

LADDER = (0, 50, 20, 10, 5, 3, 2, 1)
T0 = min(FINE)


def in_top(rank, k):
    return np.ones(len(rank), bool) if k == 0 else np.asarray(rank) < k


def success_matrix(truth, rank, t=T0):
    """(표본 순서, K) 성공 배열. 열의 순서는 LADDER와 같다."""
    ok = np.asarray(truth) >= t
    return np.stack([ok & in_top(rank, k) for k in LADDER], 1)


def last_before_failure(passed):
    """큰 K부터 처음 실패하기 직전의 K. 첫 단계에서 실패하면 None(거부)."""
    kept = None
    for k, p in zip(LADDER, passed):
        if not p:
            break
        kept = k
    return kept


def select_k_cp(truth, rank, target, confidence=0.95):
    m = success_matrix(truth, rank)
    return last_before_failure(cp_table(len(m), confidence)[m.sum(0)] >= target)


def select_k_bargain(truth, rank, target, delta=0.05):
    """BARGAIN 보조정리 B.1의 검정(원문 식)을 같은 K 순서에 적용. 표본은 뽑은 순서를 지킨다."""
    return last_before_failure(betting_passes(success_matrix(truth, rank).astype(float), target, delta))


def select_t_topk(truth, rank, k, target):
    """K를 고정하고 임계값을 고른다. 상위 K 밖의 대응은 어느 임계값에서도 실패이므로 점수를 -1로 둔다."""
    return select_cp(np.where(in_top(rank, k), truth, -1.0), FINE, target)
