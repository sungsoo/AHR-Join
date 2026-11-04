from __future__ import annotations

from dataclasses import dataclass

from .stats import simultaneous_lower_bound


def qualifier_compatibility(left: dict[str, str], right: dict[str, str], keys: tuple[str, ...]) -> float:
    """Compatibility in [0,1], ignoring qualifiers missing on either side."""
    comparable = agree = 0
    for key in keys:
        lv, rv = left.get(key), right.get(key)
        if lv in (None, "") or rv in (None, ""):
            continue
        comparable += 1
        if str(lv).casefold() == str(rv).casefold():
            agree += 1
    return 1.0 if comparable == 0 else agree / comparable


def hard_qualifier_compatible(left: dict[str, str], right: dict[str, str], keys: tuple[str, ...]) -> bool:
    for key in keys:
        lv, rv = left.get(key), right.get(key)
        if lv in (None, "") or rv in (None, ""):
            continue
        if str(lv).casefold() != str(rv).casefold():
            return False
    return True


def reliability_aware_compatible(
    left: dict[str, str],
    right: dict[str, str],
    keys: tuple[str, ...],
    reliability: dict[str, float] | None = None,
    *,
    min_hard_reliability: float = 0.8,
) -> bool:
    """Hard-reject only contradictions on qualifiers declared sufficiently reliable."""
    reliability = reliability or {}
    for key in keys:
        lv, rv = left.get(key), right.get(key)
        if lv in (None, "") or rv in (None, ""):
            continue
        if str(lv).casefold() == str(rv).casefold():
            continue
        if float(reliability.get(key, 1.0)) >= float(min_hard_reliability):
            return False
    return True


def reliability_weighted_compatibility(
    left: dict[str, str],
    right: dict[str, str],
    keys: tuple[str, ...],
    reliability: dict[str, float] | None = None,
) -> float:
    reliability = reliability or {}
    num = den = 0.0
    for key in keys:
        lv, rv = left.get(key), right.get(key)
        if lv in (None, "") or rv in (None, ""):
            continue
        w = max(0.0, min(1.0, float(reliability.get(key, 1.0))))
        den += w
        if str(lv).casefold() == str(rv).casefold():
            num += w
    return 1.0 if den <= 0 else num / den


@dataclass(frozen=True)
class QualifierReliabilityEstimate:
    key: str
    comparable_pairs: int
    agreements: int
    empirical_agreement: float | None
    lower_bound: float | None
    hard_eligible: bool


def estimate_qualifier_reliability(
    trusted_same_entity_pairs: list[tuple[dict[str, str], dict[str, str]]],
    keys: tuple[str, ...],
    *,
    confidence: float = 0.95,
    min_hard_reliability: float = 0.8,
    simultaneous: bool = True,
) -> dict[str, QualifierReliabilityEstimate]:
    """Estimate rho_q from a *trusted identity* validation set without hiding missingness.

    The recommended hard/soft decision uses a one-sided Clopper-Pearson lower bound on agreement,
    with Bonferroni correction across qualifier keys when ``simultaneous`` is true. A qualifier is
    hard-eligible only when the lower bound, not merely the empirical agreement, clears tau_H.
    This estimates cross-source *agreement conditional on trusted identity*; it is not a proof that
    a metadata field is scientifically correct.
    """
    family = max(1, len(keys)) if simultaneous else 1
    out: dict[str, QualifierReliabilityEstimate] = {}
    for key in keys:
        comparable = agreements = 0
        for left, right in trusted_same_entity_pairs:
            lv, rv = left.get(key), right.get(key)
            if lv in (None, "") or rv in (None, ""):
                continue
            comparable += 1
            agreements += int(str(lv).casefold() == str(rv).casefold())
        if comparable == 0:
            out[key] = QualifierReliabilityEstimate(key, 0, 0, None, None, False)
            continue
        lb = simultaneous_lower_bound(
            agreements,
            comparable,
            confidence=confidence,
            family_size=family,
            method="clopper_pearson",
        )
        out[key] = QualifierReliabilityEstimate(
            key,
            comparable,
            agreements,
            agreements / comparable,
            lb,
            lb >= min_hard_reliability,
        )
    return out
