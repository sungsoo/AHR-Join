from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class JoinPolicyState:
    """Observable state exposed to the adaptive join controller."""

    threshold: float
    recall_lower_bound: float
    target_recall: float
    mean_candidates: float
    sampled_queries: int
    is_last_threshold: bool = False
    deterministic_exact: bool = False


@dataclass(frozen=True)
class JoinPolicyDecision:
    action: str
    reason: str


class AdaptiveJoinPolicy:
    """Small, auditable policy used by AHR-Join.

    The policy deliberately avoids an LLM in the benchmark path.  It maps an observable
    state to an execution action, making the feedback loop reproducible while leaving the
    same action interface available to a learned/LLM policy in optional deployments.
    """

    STOP = "STOP"
    STOP_EXACT = "STOP_DETERMINISTIC_EXACT"
    RELAX = "RELAX_BLOCKING"
    VERIFY = "VERIFY_EXACT"
    STOP_UNMET = "STOP_CONTRACT_UNMET"

    def decide(self, state: JoinPolicyState) -> JoinPolicyDecision:
        if state.deterministic_exact:
            return JoinPolicyDecision(self.STOP_EXACT, "all execution queries resolved by unique deterministic identity")
        if state.recall_lower_bound >= state.target_recall:
            return JoinPolicyDecision(self.STOP, "simultaneous lower bound satisfies the join contract")
        if state.is_last_threshold:
            return JoinPolicyDecision(self.STOP_UNMET, "threshold family exhausted without satisfying the contract")
        return JoinPolicyDecision(self.RELAX, "lower bound is below target; widen the candidate set")
