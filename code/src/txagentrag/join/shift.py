from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import sqrt
from statistics import median

from .canonicalize import MoleculeCanonicalizer
from .models import JoinContract, JoinRecord
from .qualifier import (
    hard_qualifier_compatible,
    reliability_aware_compatible,
)


@dataclass(frozen=True)
class ShiftDiagnostic:
    calibration_n: int
    execution_n: int
    ks_stat: float
    pvalue: float
    calibration_mean_top_score: float
    execution_mean_top_score: float
    warning: bool
    threshold: float
    pvalue_threshold: float

    @property
    def recommended_action(self) -> str:
        return "RECALIBRATE_SHIFT" if self.warning else "PROCEED"


@dataclass(frozen=True)
class ProxyFeatureRow:
    top_score: float
    top_margin: float
    candidate_count: int
    block_size: int


def _block_key(r: JoinRecord, contract: JoinContract):
    if not contract.use_qualifier_blocking:
        return ("*",)
    vals = []
    for k in contract.qualifier_keys:
        v = r.qualifiers.get(k)
        if v not in (None, ""):
            vals.append((k, str(v).casefold()))
    target = tuple(x for x in vals if x[0] == "target")
    return target or ("*",)


def _compatible(l: JoinRecord, r: JoinRecord, contract: JoinContract) -> bool:
    if contract.soft_qualifier_blocking:
        reliability = {str(k): float(v) for k, v in contract.qualifier_reliability}
        return reliability_aware_compatible(
            l.qualifiers,
            r.qualifiers,
            contract.qualifier_keys,
            reliability,
            min_hard_reliability=contract.min_hard_reliability,
        )
    return hard_qualifier_compatible(l.qualifiers, r.qualifiers, contract.qualifier_keys)


def proxy_feature_rows(
    left: list[JoinRecord],
    right: list[JoinRecord],
    *,
    contract: JoinContract | None = None,
    canonicalizer: MoleculeCanonicalizer | None = None,
) -> list[ProxyFeatureRow]:
    """Observable features used by v7 shift diagnostics; no truth labels or oracle calls."""
    contract = contract or JoinContract()
    canonicalizer = canonicalizer or MoleculeCanonicalizer()
    left_canon = {r.key: canonicalizer.canonicalize(r.representation) for r in left}
    blocks: dict[tuple, list[JoinRecord]] = defaultdict(list)
    for l in left:
        blocks[_block_key(l, contract)].append(l)
    out: list[ProxyFeatureRow] = []
    for r in right:
        rc = canonicalizer.canonicalize(r.representation)
        block = blocks.get(_block_key(r, contract), blocks.get(("*",), []))
        compatible = [l for l in block if _compatible(l, r, contract)]
        if not compatible:
            out.append(ProxyFeatureRow(0.0, 0.0, 0, len(block)))
            continue
        fps = canonicalizer.bulk_tanimoto([left_canon[l.key] for l in compatible], rc)
        scores = sorted((float(x) for x in fps), reverse=True)
        top = scores[0] if scores else 0.0
        margin = top - scores[1] if len(scores) > 1 else 1.0
        out.append(ProxyFeatureRow(top, margin, len(compatible), len(block)))
    return out


def top_proxy_scores(
    left: list[JoinRecord],
    right: list[JoinRecord],
    *,
    contract: JoinContract | None = None,
    canonicalizer: MoleculeCanonicalizer | None = None,
) -> list[float]:
    """Observable, label-free top molecular-proxy scores for shift diagnostics."""
    return [
        row.top_score
        for row in proxy_feature_rows(
            left, right, contract=contract, canonicalizer=canonicalizer
        )
    ]


def _ks(a: list[float], b: list[float]) -> tuple[float, float]:
    if not a or not b:
        return 0.0, 1.0
    try:
        from scipy.stats import ks_2samp

        res = ks_2samp(a, b, alternative="two-sided", method="auto")
        return float(res.statistic), float(res.pvalue)
    except Exception:  # pragma: no cover
        support = sorted(set(a + b))
        stat = max(
            abs(
                sum(x <= z for x in a) / len(a)
                - sum(x <= z for x in b) / len(b)
            )
            for z in support
        )
        return stat, 1.0


def diagnose_proxy_shift(
    left: list[JoinRecord],
    calibration_right: list[JoinRecord],
    execution_right: list[JoinRecord],
    *,
    contract: JoinContract | None = None,
    canonicalizer: MoleculeCanonicalizer | None = None,
    ks_threshold: float = 0.20,
    pvalue_threshold: float = 0.01,
) -> ShiftDiagnostic:
    """Warn when the observable top-proxy distribution changes materially.

    This is a diagnostic, not a replacement for the exchangeability assumption. A warning means
    the calibration contract should be treated as non-transportable until recalibration or exact
    verification. Absence of a warning never upgrades the statistical certificate.
    """
    contract = contract or JoinContract()
    canonicalizer = canonicalizer or MoleculeCanonicalizer()
    cal = top_proxy_scores(left, calibration_right, contract=contract, canonicalizer=canonicalizer)
    exe = top_proxy_scores(left, execution_right, contract=contract, canonicalizer=canonicalizer)
    stat, pvalue = _ks(cal, exe)
    warning = stat >= ks_threshold and pvalue <= pvalue_threshold
    return ShiftDiagnostic(
        len(cal),
        len(exe),
        stat,
        pvalue,
        sum(cal) / len(cal) if cal else 0.0,
        sum(exe) / len(exe) if exe else 0.0,
        warning,
        ks_threshold,
        pvalue_threshold,
    )


@dataclass(frozen=True)
class ConditionalShiftDiagnostic:
    blocks_compared: int
    max_ks_stat: float
    min_pvalue: float
    warning_blocks: tuple[str, ...]
    warning: bool


def diagnose_conditional_proxy_shift(
    left: list[JoinRecord],
    calibration_right: list[JoinRecord],
    execution_right: list[JoinRecord],
    *,
    contract: JoinContract | None = None,
    canonicalizer: MoleculeCanonicalizer | None = None,
    block_key: str = "target",
    min_block_n: int = 5,
    ks_threshold: float = 0.25,
    pvalue_threshold: float = 0.01,
) -> ConditionalShiftDiagnostic:
    """Block-conditional top-score KS diagnostic; conservative monitoring, not a theorem."""
    contract = contract or JoinContract()
    canonicalizer = canonicalizer or MoleculeCanonicalizer()
    cg: dict[str, list[JoinRecord]] = defaultdict(list)
    eg: dict[str, list[JoinRecord]] = defaultdict(list)
    for r in calibration_right:
        cg[str(r.qualifiers.get(block_key, "<missing>"))].append(r)
    for r in execution_right:
        eg[str(r.qualifiers.get(block_key, "<missing>"))].append(r)
    stats = []
    bad = []
    for k in sorted(set(cg) & set(eg)):
        if len(cg[k]) < min_block_n or len(eg[k]) < min_block_n:
            continue
        a = top_proxy_scores(left, cg[k], contract=contract, canonicalizer=canonicalizer)
        b = top_proxy_scores(left, eg[k], contract=contract, canonicalizer=canonicalizer)
        s, p = _ks(a, b)
        stats.append((s, p, k))
        if s >= ks_threshold and p <= pvalue_threshold:
            bad.append(k)
    return ConditionalShiftDiagnostic(
        len(stats),
        max((s for s, _, _ in stats), default=0.0),
        min((p for _, p, _ in stats), default=1.0),
        tuple(bad),
        bool(bad),
    )


@dataclass(frozen=True)
class FeatureShiftStat:
    feature: str
    ks_stat: float
    pvalue: float
    calibration_mean: float
    execution_mean: float
    warning: bool


@dataclass(frozen=True)
class FeatureShiftDiagnostic:
    calibration_n: int
    execution_n: int
    stats: tuple[FeatureShiftStat, ...]
    familywise_alpha: float
    warning: bool

    @property
    def recommended_action(self) -> str:
        return "RECALIBRATE_FEATURE_SHIFT" if self.warning else "PROCEED"


def diagnose_feature_shift(
    left: list[JoinRecord],
    calibration_right: list[JoinRecord],
    execution_right: list[JoinRecord],
    *,
    contract: JoinContract | None = None,
    canonicalizer: MoleculeCanonicalizer | None = None,
    alpha: float = 0.05,
    min_ks: float = 0.10,
) -> FeatureShiftDiagnostic:
    """Bonferroni-controlled label-free monitor over top score, margin, and candidate count.

    The multiple-test correction controls false warnings over these *observable diagnostics* only;
    it does not create an anytime-valid coverage guarantee. This broadens sensitivity beyond a
    single max-score projection while preserving the paper's strict certificate boundary.
    """
    contract = contract or JoinContract()
    canonicalizer = canonicalizer or MoleculeCanonicalizer()
    cal = proxy_feature_rows(left, calibration_right, contract=contract, canonicalizer=canonicalizer)
    exe = proxy_feature_rows(left, execution_right, contract=contract, canonicalizer=canonicalizer)
    extractors = (
        ("top_score", lambda x: float(x.top_score)),
        ("top_margin", lambda x: float(x.top_margin)),
        ("candidate_count", lambda x: float(x.candidate_count)),
        ("block_size", lambda x: float(x.block_size)),
    )
    per_alpha = float(alpha) / len(extractors)
    stats = []
    for name, fn in extractors:
        a = [fn(x) for x in cal]
        b = [fn(x) for x in exe]
        s, p = _ks(a, b)
        warning = s >= min_ks and p <= per_alpha
        stats.append(
            FeatureShiftStat(
                name,
                s,
                p,
                sum(a) / len(a) if a else 0.0,
                sum(b) / len(b) if b else 0.0,
                warning,
            )
        )
    return FeatureShiftDiagnostic(len(cal), len(exe), tuple(stats), float(alpha), any(x.warning for x in stats))


@dataclass(frozen=True)
class ConformalShiftDiagnostic:
    reference_n: int
    monitor_n: int
    execution_n: int
    ks_stat: float
    pvalue: float
    monitor_mean_nonconformity: float
    execution_mean_nonconformity: float
    warning: bool

    @property
    def recommended_action(self) -> str:
        return "RECALIBRATE_CONFORMAL_SHIFT" if self.warning else "PROCEED"


def _median_abs_dev(values: list[float], center: float) -> float:
    if not values:
        return 1.0
    mad = median([abs(x - center) for x in values])
    return max(float(mad), 1e-6)


def diagnose_split_conformal_shift(
    left: list[JoinRecord],
    calibration_right: list[JoinRecord],
    execution_right: list[JoinRecord],
    *,
    contract: JoinContract | None = None,
    canonicalizer: MoleculeCanonicalizer | None = None,
    pvalue_threshold: float = 0.01,
    min_ks: float = 0.10,
) -> ConformalShiftDiagnostic:
    """Split-reference nonconformity-score shift monitor.

    Half of the calibration observations define a label-free reference center/scale over top score,
    margin, and candidate count; the other half forms an exchangeable monitor sample. A KS test
    compares monitor vs execution nonconformity. Calling this a *conformal-style diagnostic* is
    intentional: it can detect multivariate proxy drift, but a non-warning is not a coverage proof.
    """
    contract = contract or JoinContract()
    canonicalizer = canonicalizer or MoleculeCanonicalizer()
    rows = proxy_feature_rows(left, calibration_right, contract=contract, canonicalizer=canonicalizer)
    exe = proxy_feature_rows(left, execution_right, contract=contract, canonicalizer=canonicalizer)
    if len(rows) < 4 or not exe:
        return ConformalShiftDiagnostic(len(rows), 0, len(exe), 0.0, 1.0, 0.0, 0.0, False)
    cut = max(2, len(rows) // 2)
    ref, mon = rows[:cut], rows[cut:]
    getters = (
        lambda x: float(x.top_score),
        lambda x: float(x.top_margin),
        lambda x: float(x.candidate_count),
    )
    centers = [median([g(x) for x in ref]) for g in getters]
    scales = [_median_abs_dev([g(x) for x in ref], c) for g, c in zip(getters, centers)]

    def nonconformity(row: ProxyFeatureRow) -> float:
        z = [(g(row) - c) / s for g, c, s in zip(getters, centers, scales)]
        return sqrt(sum(v * v for v in z))

    a = [nonconformity(x) for x in mon]
    b = [nonconformity(x) for x in exe]
    stat, p = _ks(a, b)
    warning = stat >= min_ks and p <= pvalue_threshold
    return ConformalShiftDiagnostic(
        len(ref),
        len(mon),
        len(exe),
        stat,
        p,
        sum(a) / len(a) if a else 0.0,
        sum(b) / len(b) if b else 0.0,
        warning,
    )

@dataclass(frozen=True)
class ShiftMitigation:
    action: str
    reason: str
    tighten_qualifiers: bool
    force_verify_all: bool
    require_local_recalibration: bool


def recommend_shift_mitigation(diag: FeatureShiftDiagnostic) -> ShiftMitigation:
    """Map observed proxy-feature drift to a conservative operator action.

    This is an operational policy, not an inferential guarantee.  Qualifier tightening is only
    recommended when candidate-count/block-size geometry shifts; callers must still require
    reliability-certified qualifier keys before turning a soft field into a hard predicate.
    """
    flagged = {x.feature for x in diag.stats if x.warning}
    if not flagged:
        return ShiftMitigation("PROCEED", "no monitored feature crossed the predeclared alarm rule", False, False, False)
    geometry = bool(flagged & {"candidate_count", "block_size"})
    ambiguity = bool(flagged & {"top_score", "top_margin"})
    if geometry and ambiguity:
        return ShiftMitigation(
            "TIGHTEN-VERIFY-RECALIBRATE",
            "both candidate geometry and proxy ambiguity changed",
            True, True, True,
        )
    if geometry:
        return ShiftMitigation(
            "TIGHTEN-QUALIFIERS-RECALIBRATE",
            "candidate geometry changed",
            True, False, True,
        )
    return ShiftMitigation(
        "VERIFY-ALL-RECALIBRATE",
        "proxy score or ambiguity changed",
        False, True, True,
    )
