from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any
import hashlib
import json


@dataclass(frozen=True)
class JoinRecord:
    """One record participating in AHR-Join.

    ``key`` is source-local identity; ``representation`` is normally a SMILES string.
    Qualifiers carry scientific context such as target, assay, organism, endpoint, and source.
    ``truth_key`` is benchmark-only metadata and is never used by the scoring function.
    """

    key: str
    representation: str
    qualifiers: dict[str, str] = field(default_factory=dict)
    payload: dict[str, Any] = field(default_factory=dict)
    truth_key: str | None = None


@dataclass(frozen=True)
class JoinContract:
    """Quality/cost contract for adaptive approximate joining."""

    target_recall: float = 0.95
    confidence: float = 0.95
    sample_size: int = 160
    thresholds: tuple[float, ...] = (0.98, 0.95, 0.92, 0.90, 0.87, 0.84, 0.80, 0.75)
    uncertain_margin: float = 0.035
    max_oracle_candidates: int = 4
    fingerprint_weight: float = 0.88
    qualifier_weight: float = 0.12
    use_bulk_similarity: bool = True
    use_qualifier_blocking: bool = True
    qualifier_keys: tuple[str, ...] = ("target", "measurement", "organism", "assay")
    random_seed: int = 17
    simultaneous_bounds: bool = True
    # v2 calibration semantics (see paper Sec. III/IV):
    #  calibration_scope="residual": the coverage guarantee is over queries that the label-free exact
    #    preflight cannot resolve; exact-resolved calibration queries are excluded, not counted as successes.
    #    "mixture" reproduces v20 (exact-resolved queries counted as successes in the same binomial).
    #  bound_procedure="fixed_sequence": thresholds are nested and coverage is monotone, so testing from the
    #    most permissive threshold toward stricter ones at level alpha controls the family-wise error;
    #    "bonferroni" splits alpha over the family (v20 behaviour, kept as a comparator).
    #  max_sample_rounds>0 enables the SAMPLE action: up to that many extra residual batches of
    #    sample_batch queries; alpha is spent evenly over the precommitted 1+max_sample_rounds looks.
    # v2 (D3): stereo-insensitive connectivity tier inside the exact-first chain (InChIKey first block +
    # qualifier block).  "verify_collisions" accepts a unique connectivity match and oracle-verifies collisions
    # (stereoisomers / unspecified-stereo siblings); "verify_all" verifies every connectivity match; "off" = v20.
    connectivity_tier: str = "verify_collisions"
    # INS-v2: tautomer-canonical identity key, tried after the connectivity key and under the same verification rule.
    # "off" | "verify_collisions" | "verify_all".
    tautomer_tier: str = "off"
    calibration_scope: str = "residual"
    # v16: optional rank cap on the calibration oracle scan (None = scan down to min(Theta)).  With a cap, a query
    # whose top-R candidates contain no oracle-true partner is either excluded as "no retained truth" ("exclude",
    # optimistic: a partner ranked below R is lost silently) or counted as a coverage failure ("fail", conservative).
    calibration_scan_cap: int | None = None
    calibration_cap_policy: str = "exclude"
    # INS-v1 (REQ-7): score floor z0 of the guarantee, separate from the threshold family.  Coverage is defined over
    # queries whose best true partner scores at least z0.  When z0 equals min(Theta) every such query survives at
    # min(Theta) by construction, so selecting that threshold certifies nothing.  None keeps the earlier behaviour
    # (z0 = min(Theta)); the engine then reports a selection at the floor as "vacuous_floor", not as certified.
    coverage_floor: float | None = None
    # INS-v1: how mixture scope treats calibration queries without a true partner.  "fail" counts them as coverage
    # failures (earlier behaviour); "exclude" conditions on a true partner existing, as residual scope does.
    mixture_no_truth: str = "fail"
    # INS-v1 (REQ-10): what calibration counts as a success.
    #  "survival": the true partner scores at or above the threshold (earlier behaviour).  Execution verifies only the
    #    top-K candidates, so a surviving partner ranked below K is still lost.
    #  "topk": the partner also ranks within the K candidates that execution verifies.
    # approx_verify_limit is that K for approximate candidates only (None = max_oracle_candidates, 0 = no limit); exact
    # and connectivity collisions keep max_oracle_candidates.  verify_limit_ladder fixes, before calibration, the order
    # in which K is tested at the most permissive threshold: success is monotone in K, so testing from the largest K
    # down at level alpha and stopping at the first failure keeps the probability of certifying a bad K below alpha.
    calibration_success: str = "survival"
    approx_verify_limit: int | None = None
    verify_limit_ladder: tuple[int, ...] = ()
    # INS-v2: a calibration size that follows the batch.  0 keeps sample_size.  With a divisor d the engine uses
    # n = max(sample_size, ceil(residual / d)), where residual counts the queries that the exact stage leaves open.  The
    # exact stage, with its confirmations of loose keys, runs first, so n is fixed before the first draw as the guarantee
    # requires.  The rule applies when the sample comes from the batch; a separate sample keeps sample_size.
    sample_divisor: int = 0
    # What the divisor is applied to.  "queries": all residual queries, so n is fixed before the draw.  "partners": the number
    # of residual partners, estimated once sample_size partners have been found from how many queries were visited for them.
    # The second n depends only on which visited queries have a partner, never on ranks or scores, so the guarantee holds as
    # it is (Supplement, Section S8).
    sample_basis: str = "queries"
    bound_procedure: str = "fixed_sequence"
    # INS-v2: what happens to unresolved queries when no certificate holds.  "refuse" (default) withholds every approximate
    # match that calibration did not confirm; "flag" keeps the pre-INS-v2 behaviour (emit and mark the contract unmet).
    on_unmet: str = "refuse"
    max_sample_rounds: int = 0
    sample_batch: int = 25
    enable_execution_oracle: bool = True
    # Safety mode: verify every approximate emission when an oracle is available.
    # Default preserves the original ambiguity-triggered policy.
    verify_all_approximate: bool = False
    max_matches_per_query: int = 1
    normalize_qualifiers: bool = False
    soft_qualifier_blocking: bool = False
    qualifier_reliability: tuple[tuple[str, float], ...] = ()
    min_hard_reliability: float = 0.8
    # Statistical operating knobs must be committed before calibration.  The immutable dataclass
    # already prevents in-place tuning; this flag makes the policy explicit in traces/artifacts.
    require_precommitted_operating_plan: bool = True
    # Many-to-many safety: approximate fan-out is allowed only after oracle verification.
    # Deterministic exact-identity fan-out remains permitted because it does not rely on proxy rank.
    require_verified_approximate_many_to_many: bool = True
    # Oracle robustness/cost policy. Repeated votes are precommitted and every atomic call is
    # charged to the trace. A finite execution cap fails closed rather than silently accepting
    # an unverified proxy match.
    oracle_repeats: int = 1
    oracle_accept_fraction: float = 0.51
    max_execution_oracle_calls: int | None = None

    def __post_init__(self) -> None:
        if self.coverage_floor is not None and self.thresholds and self.coverage_floor > min(self.thresholds):
            raise ValueError("coverage_floor must not exceed the most permissive threshold")
        if self.tautomer_tier not in ("off", "verify_collisions", "verify_all"):
            raise ValueError("tautomer_tier must be 'off', 'verify_collisions' or 'verify_all'")
        if self.tautomer_tier != "off" and self.connectivity_tier == "off":
            raise ValueError("tautomer_tier extends the connectivity tier and needs it enabled")
        if self.on_unmet not in ("refuse", "flag"):
            raise ValueError("on_unmet must be 'refuse' or 'flag'")
        if self.sample_divisor < 0 or (self.sample_divisor and (self.calibration_scope != "residual" or self.max_sample_rounds
                                                               or self.max_execution_oracle_calls is not None)):
            raise ValueError("sample_divisor must be 0 or positive, and needs residual scope, one look and no oracle budget")
        if self.sample_basis not in ("queries", "partners") or (self.sample_basis == "partners" and not self.sample_divisor):
            raise ValueError("sample_basis must be 'queries' or 'partners'; 'partners' needs a sample_divisor")
        if self.mixture_no_truth not in ("fail", "exclude"):
            raise ValueError("mixture_no_truth must be 'fail' or 'exclude'")
        if self.calibration_success not in ("survival", "topk"):
            raise ValueError("calibration_success must be 'survival' or 'topk'")
        if self.approx_verify_limit is not None and self.approx_verify_limit < 0:
            raise ValueError("approx_verify_limit must be None, 0 (no limit) or positive")
        if self.calibration_success == "topk":
            # Settings under which a partner inside the top K could still be lost, or its rank stays unknown.
            if not (self.verify_all_approximate and self.enable_execution_oracle):
                raise ValueError("calibration_success='topk' needs verify_all_approximate and the execution oracle")
            if self.max_execution_oracle_calls is not None:
                raise ValueError("calibration_success='topk' cannot be combined with an execution oracle budget")
            if self.calibration_scope != "residual" or self.calibration_scan_cap is not None:
                raise ValueError("calibration_success='topk' needs residual scope and an uncapped calibration scan")
        if self.verify_limit_ladder:
            order = [float("inf") if k == 0 else k for k in self.verify_limit_ladder]
            if any(k < 0 for k in order) or any(a <= b for a, b in zip(order, order[1:])):
                raise ValueError("verify_limit_ladder must be strictly decreasing (0 = no limit, only first)")
            if (self.calibration_success != "topk" or self.approx_verify_limit is not None
                    or self.max_sample_rounds or self.bound_procedure != "fixed_sequence"):
                raise ValueError("verify_limit_ladder needs calibration_success='topk', fixed_sequence, one look, "
                                 "and no approx_verify_limit")

    @property
    def effective_floor(self) -> float:
        if self.coverage_floor is not None:
            return self.coverage_floor
        return min(self.thresholds) if self.thresholds else 0.0

    @property
    def effective_verify_limit(self) -> int:
        """K for approximate candidates before calibration; 0 means no limit."""
        if self.verify_limit_ladder:
            return self.verify_limit_ladder[0]
        return self.max_oracle_candidates if self.approx_verify_limit is None else self.approx_verify_limit

    def commitment_hash(self, *, fingerprint_family: str = "morgan", canonicalization_policy: str = "",
                        chemistry_config: str = "") -> str:
        payload = asdict(self)
        # Contracts that do not use the INS-v1 fields keep their earlier commitment hash.
        for name, default in (("coverage_floor", None), ("mixture_no_truth", "fail"),
                              ("calibration_success", "survival"), ("approx_verify_limit", None),
                              ("verify_limit_ladder", ()), ("on_unmet", "flag"), ("tautomer_tier", "off"), ("sample_divisor", 0), ("sample_basis", "queries")):
            if payload[name] == default:
                del payload[name]
        payload["fingerprint_family"] = str(fingerprint_family)
        payload["canonicalization_policy"] = str(canonicalization_policy)
        if chemistry_config:  # INS-v2: fingerprint radius, length and toolkit version
            payload["chemistry_config"] = chemistry_config
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class PolicyStep:
    threshold: float
    sampled_queries: int
    successes: int
    estimated_recall: float
    recall_lower_bound: float
    mean_candidates: float
    action: str


@dataclass
class JoinTrace:
    selected_threshold: float = 0.0
    calibration_queries: int = 0
    contract_met: bool = False
    bound_method: str = "clopper_pearson"
    familywise_confidence: float = 0.95
    policy_steps: list[PolicyStep] = field(default_factory=list)
    total_queries: int = 0
    total_possible_pairs: int = 0
    blocked_pairs: int = 0
    candidate_pairs: int = 0
    scored_pairs: int = 0
    oracle_calls: int = 0
    calibration_oracle_calls: int = 0
    execution_oracle_calls: int = 0
    calibration_scored_pairs: int = 0
    execution_scored_pairs: int = 0
    exact_raw_matches: int = 0
    exact_canonical_matches: int = 0
    approximate_matches: int = 0
    unmatched: int = 0
    elapsed_s: float = 0.0
    canonicalization_policy: str = ""
    shift_ks_stat: float | None = None
    shift_ks_pvalue: float | None = None
    shift_warning: bool = False
    contract_commitment: str = ""
    operating_plan_precommitted: bool = True
    block_sizes: dict[str, int] = field(default_factory=dict)
    block_query_counts: dict[str, int] = field(default_factory=dict)
    block_candidate_counts: dict[str, int] = field(default_factory=dict)
    # v2: residual-scope calibration accounting and the label-free mixture bound
    calibration_scope: str = "mixture"
    exact_connectivity_matches: int = 0
    calibration_no_truth: int = 0
    contract_vacuous: bool = False
    calibration_residual_queries: int = 0
    calibration_excluded_exact: int = 0
    sample_rounds: int = 0
    execution_exact_fraction: float = 0.0
    # pi + (1 - pi) * LB.  Valid only if every execution query has a true partner at or above the score floor in its
    # block; otherwise it overstates overall recall.  Report the three shares below instead.
    mixture_lower_bound: float | None = None
    # INS-v1 (REQ-7): what the certificate means, and the three shares of the execution queries.
    coverage_floor: float = 0.0
    floor_selected: bool = False
    # "none" | "certified" | "refused" | "vacuous_floor" | "vacuous_no_residual" | "deterministic_exact" |
    # "exhaustive" (calibration scanned every unresolved query of the batch, so nothing is left to certify)
    certificate_status: str = "none"
    calibration_target: int = 0      # the n of the rule; differs from sample_size when sample_divisor is set
    certificate_scope: str = "none"  # "batch" (sampled from this batch), "separate_sample" or "none"
    # INS-v1 (REQ-10): the certified event, the K used for approximate candidates (0 = no limit), and the ladder tests.
    calibration_success: str = "survival"
    selected_verify_limit: int = 0
    verify_limit_steps: list[dict[str, float]] = field(default_factory=list)
    share_exact: float = 0.0
    share_residual_estimate: float | None = None
    share_outside_estimate: float | None = None
    block_ambiguous_counts: dict[str, int] = field(default_factory=dict)
    block_oracle_calls: dict[str, int] = field(default_factory=dict)
    block_candidate_count_samples: dict[str, list[int]] = field(default_factory=dict)
    block_top_margin_samples: dict[str, list[float]] = field(default_factory=dict)
    oracle_rejected_queries: int = 0
    unverified_approximate_matches: int = 0
    approximate_queries: int = 0
    singleton_approximate_queries: int = 0
    verified_approximate_queries: int = 0
    verify_all_trigger_queries: int = 0
    many_to_many_queries: int = 0
    oracle_consensus_checks: int = 0
    oracle_vote_disagreements: int = 0
    oracle_budget_exhausted_queries: int = 0
    # INS-v2: refusal and reuse of calibration labels.
    refused_queries: int = 0                 # unresolved queries for which the operator withheld approximate matches
    refused_exhaustive_call_bound: int = 0   # label-free upper bound on the calls that verifying them all would need
    calibration_answered_queries: int = 0    # batch mode: queries whose answer calibration already bought
    calibration_confirmed_matches: int = 0

    @property
    def candidate_reduction_ratio(self) -> float:
        if self.total_possible_pairs <= 0:
            return 0.0
        return 1.0 - self.candidate_pairs / self.total_possible_pairs

    @property
    def pair_evaluation_reduction_ratio(self) -> float:
        if self.total_possible_pairs <= 0:
            return 0.0
        return 1.0 - self.scored_pairs / self.total_possible_pairs

    @property
    def oracle_call_ratio(self) -> float:
        if self.total_possible_pairs <= 0:
            return 0.0
        return self.oracle_calls / self.total_possible_pairs

    @property
    def oracle_reduction_vs_scored_pairs(self) -> float:
        """Execution-only fraction of scored pairs that avoid an expensive oracle call."""
        denom = self.execution_scored_pairs or self.scored_pairs
        calls = self.execution_oracle_calls or self.oracle_calls
        if denom <= 0:
            return 1.0 if calls == 0 else 0.0
        return 1.0 - calls / denom

    @property
    def total_oracle_calls(self) -> int:
        """Calibration plus execution oracle calls after de-duplication within calibration."""
        return self.calibration_oracle_calls + self.execution_oracle_calls

    @property
    def end_to_end_scored_pairs(self) -> int:
        return self.calibration_scored_pairs + self.execution_scored_pairs

    @property
    def end_to_end_oracle_reduction_vs_scored_pairs(self) -> float:
        """End-to-end oracle reduction including calibration cost."""
        denom = self.end_to_end_scored_pairs
        if denom <= 0:
            return 1.0 if self.total_oracle_calls == 0 else 0.0
        return 1.0 - self.total_oracle_calls / denom


@dataclass(frozen=True)
class JoinMatch:
    left_key: str
    right_key: str
    score: float
    method: str
    qualifiers_score: float
    fingerprint_score: float
    verified: bool = False


@dataclass
class JoinResult:
    matches: list[JoinMatch]
    trace: JoinTrace

    def mapping(self) -> dict[str, str]:
        """Backward-compatible best single match per right key."""
        out = {}
        for m in sorted(self.matches, key=lambda x: (x.right_key, -x.score, x.left_key)):
            out.setdefault(m.right_key, m.left_key)
        return out

    def multimap(self) -> dict[str, list[str]]:
        """All materialized matches, preserving many-to-many correspondences."""
        out: dict[str, list[str]] = {}
        for m in sorted(self.matches, key=lambda x: (x.right_key, -x.score, x.left_key)):
            out.setdefault(m.right_key, []).append(m.left_key)
        return out
