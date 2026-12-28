"""The contract of the paper as one call. ``JoinContract()`` keeps the older defaults of the library; use this instead."""
from __future__ import annotations

from .models import JoinContract
from .stats import calibration_size, proposition_condition, required_all_success_sample_size  # noqa: F401  (calibration_size is re-exported)

LIMITS = (0, 50, 20, 10, 5, 3, 2, 1)      # 0 = no limit


def residual_contract(*, target_recall: float = .95, alpha: float = .05, sample_size: int = 100, sample_divisor: int = 40,
                      sample_basis: str = "partners", threshold: float = .11,
                      floor: float = .10, max_limit: int = 0, key_limit: int = 3, qualifier_keys=("target",), tautomer_key: bool = False,
                      random_seed: int = 17, **other) -> JoinContract:
    """Certify the final recall of the residual, verify every approximate match, and refuse without a certificate.

    ``max_limit`` caps the candidates verified per query. With a cap the operator refuses when no limit up to the cap
    can be certified. Without one it can fall back to scanning whole blocks and refuses only if too many sampled
    partners score below the threshold; then have the remaining candidates checked, or fix a larger sample in advance.
    ``key_limit`` bounds the candidates of a loose key that are confirmed (3 in all experiments of the paper).
    The engine first finds sample_size partners. With ``sample_basis="partners"`` it then estimates from the number of visited
    queries how many residual queries have a partner, and goes on until it has found one partner per sample_divisor of them.
    ``sample_basis="queries"`` divides the number of all residual queries instead, which is known before sampling (the rule of
    experiments 6 to 9); it is expensive if few queries have a partner. ``sample_divisor=0`` keeps sample_size.
    ``random_seed`` fixes the order in which queries are drawn. The guarantee is a probability over this order: draw a new seed
    at random for every batch, before looking at the batch, and do not try several. The default serves reproduction only.
    """
    if not threshold > floor:
        raise ValueError("the threshold must exceed the floor; otherwise the certificate states nothing")
    if not proposition_condition(target_recall, alpha, sample_size):
        raise ValueError("Proposition 1 does not cover this combination of target_recall, alpha and sample_size")
    if sample_size < (need := required_all_success_sample_size(target_recall, confidence=1 - alpha)):
        raise ValueError(f"a sample of {sample_size} partners can never certify this target; at least {need} are needed")
    limits = LIMITS if max_limit == 0 else (max_limit, *(k for k in LIMITS if 0 < k < max_limit))
    return JoinContract(target_recall=target_recall, confidence=1 - alpha, sample_size=sample_size, sample_divisor=sample_divisor,
                        sample_basis=sample_basis if sample_divisor else "queries", thresholds=(threshold,),
                        coverage_floor=floor, calibration_success="topk", verify_limit_ladder=limits, verify_all_approximate=True,
                        max_oracle_candidates=key_limit,
                        qualifier_keys=tuple(qualifier_keys), tautomer_tier="verify_collisions" if tautomer_key else "off",
                        random_seed=random_seed, **other)
