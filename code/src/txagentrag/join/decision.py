from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class DecisionBound:
    candidate_survival_lower_bound: float
    expected_recall_at_k_lower_bound: float
    assumptions: tuple[str, ...]


def expected_recall_at_k_bound(candidate_survival_lower_bound: float) -> DecisionBound:
    """Restricted decision bridge, not a general scientific-quality guarantee.

    If each top-k item is a unique correspondence, the calibrated survival probability applies to
    those items, and downstream ranking preserves the score order of surviving true matches, then
    linearity of expectation gives E[Recall@k] >= p. No independence assumption is required.
    """
    p = min(1.0, max(0.0, float(candidate_survival_lower_bound)))
    return DecisionBound(p, p, (
        "unique true correspondence per decision item",
        "calibration survival bound transports to top-k decision items",
        "downstream ranking preserves order among surviving true matches",
    ))
