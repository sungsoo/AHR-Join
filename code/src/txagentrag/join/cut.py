"""One cut instead of a list of verification limits (experiment 16 of the paper).

All candidate pairs of the residual at or above the floor are ordered by score / sqrt(place), where place is the position of the
candidate in the list of its query. The operator certifies the shortest prefix of this order that ends at a sampled partner and leaves
out no more sampled partners than the exact binomial test tolerates. Visits, scans and the sample size are those of the engine; its files
stay as they are, because the locked plans name their hashes. There is no list of limits and no threshold, and a sample that reaches its
size always yields a certificate. Who has an upper limit on the work per query uses the engine with ``max_limit`` instead.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import replace

from .engine import AHRJoinEngine
from .models import PolicyStep
from .policy import AdaptiveJoinPolicy
from .presets import residual_contract
from .stats import clopper_pearson_lower_bound

ORDER = "score/sqrt(place)"


def tolerated(n: int, target: float, confidence: float) -> int:
    """largest number of failures among n sampled partners with which the test still certifies the target (-1: none)"""
    c = -1
    while c + 1 < n and clopper_pearson_lower_bound(n - c - 1, n, confidence) >= target:
        c += 1
    return c


class OneCutJoinEngine(AHRJoinEngine):
    """``OneCutJoinEngine(residual_contract()).join(left, right, oracle=oracle)``; the trace holds the cut in ``engine.cut``."""

    def __init__(self, contract=None, **kw) -> None:
        contract = contract or residual_contract()
        if contract.calibration_success != "topk" or not contract.verify_all_approximate or contract.calibration_scope != "residual" or contract.verify_limit_ladder[:1] != (0,):
            raise ValueError("one cut needs the residual contract without a limit per query (presets.residual_contract, max_limit=0)")
        super().__init__(replace(contract, verify_limit_ladder=(0,)), **kw)
        self.cut = None

    @staticmethod
    def _values(items):
        return [item[3] / math.sqrt(i + 1) for i, item in enumerate(items)]                # item: record, combined score, qualifier score, similarity

    def _candidate_set(self, right, block, left_canon, right_canon, threshold):
        items = super()._candidate_set(right, block, left_canon, right_canon, self.contract.effective_floor)
        return items if self.cut is None else [item for item, v in zip(items, self._values(items)) if v >= self.cut]

    def _calibrate_threshold(self, left, right, left_canon, right_canon, blocks, oracle, trace):
        self.cut = None
        threshold = super()._calibrate_threshold(left, right, left_canon, right_canon, blocks, oracle, trace)
        if oracle is None or not trace.policy_steps:
            return threshold
        by_key, values = {r.key: r for r in right}, []
        for key, hit in self._answers.items():                                  # the partners that calibration has confirmed
            if hit is not None:
                r = by_key[key]; items = self._candidate_set(r, self._block_candidates(r, blocks), left_canon, right_canon[key], threshold)
                values.append(next(v for item, v in zip(items, self._values(items)) if item[0].key == hit[0].key))
        n, confidence, target = len(values), self.contract.confidence, self.contract.target_recall; c = tolerated(n, target, confidence); values.sort()
        trace.verify_limit_steps = []; trace.selected_verify_limit = 0; last = trace.policy_steps.pop()
        if c >= 0:
            self.cut = values[c]
        kept = sum(v >= self.cut for v in values) if c >= 0 else 0
        trace.policy_steps.append(PolicyStep(threshold=threshold, sampled_queries=n, successes=kept, estimated_recall=kept / n if n else 0., recall_lower_bound=clopper_pearson_lower_bound(kept, n, confidence) if n else 0.,
                                             mean_candidates=last.mean_candidates, action=AdaptiveJoinPolicy.STOP if c >= 0 else AdaptiveJoinPolicy.STOP_UNMET))
        return threshold

    def join(self, left, right, **kw):
        result = super().join(left, right, **kw); t = result.trace
        t.bound_method = "one_cut_exact_binomial" if t.bound_method != "deterministic_exact_identity" else t.bound_method
        t.contract_commitment = hashlib.sha256(f"{t.contract_commitment}|one cut|{ORDER}".encode()).hexdigest()
        return result
