from __future__ import annotations

from dataclasses import dataclass
from math import ceil, log, sqrt
from statistics import NormalDist

from scipy.stats import binom


def _clip_confidence(confidence: float) -> float:
    return min(max(float(confidence), 0.500001), 0.999999)


def wilson_lower_bound(successes: int, n: int, confidence: float = 0.95) -> float:
    """One-sided Wilson lower confidence bound for a Bernoulli proportion.

    Wilson is useful as a diagnostic sensitivity interval, but AHR-Join does not use it for the
    default finite-family certificate because it is an asymptotic construction.
    """
    if n <= 0:
        return 0.0
    confidence = _clip_confidence(confidence)
    z = NormalDist().inv_cdf(confidence)
    phat = successes / n
    z2 = z * z
    den = 1.0 + z2 / n
    center = phat + z2 / (2.0 * n)
    radius = z * sqrt((phat * (1.0 - phat) + z2 / (4.0 * n)) / n)
    return max(0.0, (center - radius) / den)


def clopper_pearson_lower_bound(successes: int, n: int, confidence: float = 0.95) -> float:
    """Exact one-sided Clopper-Pearson lower bound for Bernoulli coverage.

    The guarantee is conditional on the calibration queries being exchangeable/i.i.d. with the
    execution workload. SciPy is used when available; Wilson is a portability fallback only. The
    artifact verifier records whether SciPy was available whenever the exact certificate is used.
    """
    if n <= 0 or successes <= 0:
        return 0.0
    confidence = _clip_confidence(confidence)
    if successes >= n:
        alpha = 1.0 - confidence
        return alpha ** (1.0 / n)
    alpha = 1.0 - confidence
    try:
        from scipy.stats import beta

        return float(beta.ppf(alpha, successes, n - successes + 1))
    except Exception:  # pragma: no cover - exercised only in minimal installs
        return wilson_lower_bound(successes, n, confidence)


def jeffreys_lower_bound(successes: int, n: int, confidence: float = 0.95) -> float:
    """One-sided Jeffreys posterior lower quantile for sensitivity analysis.

    This is intentionally *not* labeled an exact frequentist certificate in AHR-Join. It is exposed
    to answer the practical question of how much conservatism is attributable to the default
    Clopper-Pearson choice.
    """
    if n <= 0:
        return 0.0
    confidence = _clip_confidence(confidence)
    alpha = 1.0 - confidence
    try:
        from scipy.stats import beta

        return float(beta.ppf(alpha, successes + 0.5, n - successes + 0.5))
    except Exception:  # pragma: no cover
        return wilson_lower_bound(successes, n, confidence)


def family_adjusted_confidence(confidence: float, family_size: int) -> float:
    """Bonferroni one-sided confidence for one member of a predeclared finite family."""
    alpha = 1.0 - _clip_confidence(confidence)
    return 1.0 - alpha / max(1, int(family_size))


def simultaneous_lower_bound(
    successes: int,
    n: int,
    *,
    confidence: float = 0.95,
    family_size: int = 1,
    method: str = "clopper_pearson",
) -> float:
    """Family-adjusted lower bound under a *fixed, predeclared* Bonferroni family.

    ``clopper_pearson`` is the default certified path. Wilson and Jeffreys are diagnostic
    comparators; callers must not relabel them as the paper's exact finite-sample certificate.
    """
    c = family_adjusted_confidence(confidence, family_size)
    if method == "clopper_pearson":
        return clopper_pearson_lower_bound(successes, n, c)
    if method == "wilson":
        return wilson_lower_bound(successes, n, c)
    if method == "jeffreys":
        return jeffreys_lower_bound(successes, n, c)
    raise ValueError(f"unsupported lower-bound method={method!r}")


def proposition_condition(target: float, alpha: float, n: int) -> bool:
    """Condition of Proposition 1: the number c of tolerated failures satisfies c <= n(1 - target) - 1 (or no c exists)."""
    c = int(binom.ppf(alpha, n, 1 - target))
    while c >= 0 and binom.cdf(c, n, 1 - target) > alpha:
        c -= 1
    return c < 0 or c <= n * (1 - target) - 1


def calibration_size(residual: int, *, divisor: int = 40, minimum: int = 100, target: float = .95, alpha: float = .05) -> int:
    """Rule used in the paper: 100 sampled partners, or one per 40 residual queries if that is more.  The next larger n is
    taken in the rare case that Proposition 1 does not cover the first one."""
    n = max(minimum, ceil(residual / divisor))
    while not proposition_condition(target, alpha, n):
        n += 1
    return n


def required_all_success_sample_size(
    target_recall: float,
    *,
    confidence: float = 0.95,
    family_size: int = 1,
) -> int:
    """Smallest fixed n whose Bonferroni-CP bound clears Rmin if all n trials succeed.

    For x=n, the one-sided CP lower bound is (alpha/family_size)^(1/n). This provides an auditable
    *planning floor*, not a promise that n observations will suffice when failures are observed.
    """
    r = float(target_recall)
    if not 0.0 < r < 1.0:
        raise ValueError("target_recall must be in (0,1)")
    alpha = 1.0 - _clip_confidence(confidence)
    per_alpha = alpha / max(1, int(family_size))
    return max(1, int(ceil(log(per_alpha) / log(r))))


def required_sample_size_for_expected_rate(
    target_recall: float,
    expected_success_rate: float,
    *,
    confidence: float = 0.95,
    family_size: int = 1,
    max_n: int = 100000,
) -> int | None:
    """Conservative pre-experiment sizing guide for an anticipated success rate.

    The routine searches for the smallest n such that the CP lower bound using
    floor(expected_success_rate*n) successes clears Rmin. The expected rate must be set before
    oracle labels are inspected. Return ``None`` if no such n is found within max_n.
    """
    if not 0.0 <= expected_success_rate <= 1.0:
        raise ValueError("expected_success_rate must be in [0,1]")
    if expected_success_rate <= target_recall:
        return None
    for n in range(1, max_n + 1):
        successes = int(expected_success_rate * n)
        if simultaneous_lower_bound(
            successes,
            n,
            confidence=confidence,
            family_size=family_size,
            method="clopper_pearson",
        ) >= target_recall:
            return n
    return None


@dataclass(frozen=True)
class BlockSampleAllocation:
    block: str
    available: int
    ambiguity: float
    requested: int


def precommit_block_sample_plan(
    block_sizes: dict[str, int],
    ambiguity: dict[str, float],
    *,
    total_budget: int,
    min_per_nonempty_block: int = 1,
    ambiguity_weight: float = 2.0,
) -> tuple[BlockSampleAllocation, ...]:
    """Allocate a fixed calibration budget using only label-free block ambiguity.

    This routine deliberately does *not* inspect oracle outcomes. It is therefore suitable for
    precommitting S_b before calibration labels are observed. The global AHR-Join certificate still
    applies to the pooled sample unless the caller separately corrects for blockwise inference.
    """
    items = [(str(k), max(0, int(v))) for k, v in sorted(block_sizes.items()) if int(v) > 0]
    if not items or total_budget <= 0:
        return tuple(BlockSampleAllocation(k, n, max(0.0, min(1.0, float(ambiguity.get(k, 0.0)))), 0) for k, n in items)
    budget = min(int(total_budget), sum(n for _, n in items))
    base = min_per_nonempty_block
    alloc = {k: min(n, base) for k, n in items}
    remaining = max(0, budget - sum(alloc.values()))
    weights = {
        k: max(1e-9, (n ** 0.5) * (1.0 + ambiguity_weight * max(0.0, min(1.0, float(ambiguity.get(k, 0.0))))))
        for k, n in items
    }
    initial = dict(alloc)
    while remaining > 0:
        eligible = [k for k, n in items if alloc[k] < n]
        if not eligible:
            break
        # Weighted fair allocation with diminishing priority after each extra sample. This avoids
        # starving small/high-ambiguity blocks while still respecting block population size.
        scored = sorted(
            eligible,
            key=lambda k: (
                -(weights[k] / (1.0 + alloc[k] - initial[k])),
                -(dict(items)[k] - alloc[k]),
                k,
            ),
        )
        k = scored[0]
        alloc[k] += 1
        remaining -= 1
    return tuple(
        BlockSampleAllocation(
            k,
            n,
            max(0.0, min(1.0, float(ambiguity.get(k, 0.0)))),
            alloc[k],
        )
        for k, n in items
    )


def beta_mixture_anytime_lower_bound(
    successes: int,
    n: int,
    *,
    confidence: float = 0.95,
    family_size: int = 1,
    prior_mean: float = 0.99,
    prior_strength: float = 100.0,
) -> float:
    """Anytime-valid Bernoulli lower confidence bound from a beta-mixture e-process.

    For each candidate proportion ``p`` we form the beta-binomial mixture likelihood ratio
    against Bernoulli(p). Ville's inequality makes the inverted set valid at arbitrary stopping
    times. A Bonferroni split across the predeclared threshold family gives family-wise validity.

    The beta mixing distribution is a *betting strategy*, not a Bayesian claim about the true
    coverage. ``prior_mean`` and ``prior_strength`` must be fixed before observing outcomes.
    This routine assumes an i.i.d. Bernoulli stream (a stronger condition than finite-sample
    exchangeability) and is provided as an optional sequential mode, not as a replacement for the
    default fixed-n Clopper-Pearson certificate.
    """
    if n <= 0 or successes <= 0:
        return 0.0
    if successes > n:
        raise ValueError("successes cannot exceed n")
    if not 0.0 < prior_mean < 1.0 or prior_strength <= 0:
        raise ValueError("invalid beta-mixture betting parameters")
    confidence = _clip_confidence(confidence)
    alpha = (1.0 - confidence) / max(1, int(family_size))
    threshold = -log(alpha)
    a = float(prior_mean) * float(prior_strength)
    b = (1.0 - float(prior_mean)) * float(prior_strength)
    failures = n - successes
    try:
        from scipy.optimize import brentq
        from scipy.special import betaln
    except Exception:  # pragma: no cover - SciPy is required for the sequential artifact path
        return 0.0

    const = float(betaln(a + successes, b + failures) - betaln(a, b))

    def log_e(p: float) -> float:
        p = min(max(float(p), 1e-15), 1.0 - 1e-15)
        return const - successes * log(p) - failures * log(1.0 - p)

    phat = successes / n
    hi = min(max(phat, 1e-12), 1.0 - 1e-12)
    # If even the MLE is outside the CS, the lower endpoint is vacuous for this sample.
    if log_e(hi) >= threshold:
        return 0.0
    lo = 1e-12
    try:
        return float(brentq(lambda p: log_e(p) - threshold, lo, hi, maxiter=200))
    except ValueError:
        return 0.0


def anytime_stopping_time(
    outcomes: list[int] | tuple[int, ...],
    target_recall: float,
    *,
    confidence: float = 0.95,
    family_size: int = 1,
    prior_mean: float = 0.99,
    prior_strength: float = 100.0,
) -> tuple[int | None, list[float]]:
    """Return the first prefix whose anytime-valid lower bound clears ``target_recall``."""
    s = 0
    path: list[float] = []
    stop: int | None = None
    for t, x in enumerate(outcomes, start=1):
        if x not in (0, 1, False, True):
            raise ValueError("outcomes must be Bernoulli 0/1 values")
        s += int(x)
        lb = beta_mixture_anytime_lower_bound(
            s,
            t,
            confidence=confidence,
            family_size=family_size,
            prior_mean=prior_mean,
            prior_strength=prior_strength,
        )
        path.append(lb)
        if stop is None and lb >= target_recall:
            stop = t
    return stop, path
