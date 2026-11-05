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
    calibration_scope: str = "residual"
    # v16: optional rank cap on the calibration oracle scan (None = scan down to min(Theta)).  With a cap, a query
    # whose top-R candidates contain no oracle-true partner is either excluded as "no retained truth" ("exclude",
    # optimistic: a partner ranked below R is lost silently) or counted as a coverage failure ("fail", conservative).
    calibration_scan_cap: int | None = None
    calibration_cap_policy: str = "exclude"
    bound_procedure: str = "fixed_sequence"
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

    def commitment_hash(self, *, fingerprint_family: str = "morgan", canonicalization_policy: str = "") -> str:
        payload = asdict(self)
        payload["fingerprint_family"] = str(fingerprint_family)
        payload["canonicalization_policy"] = str(canonicalization_policy)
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
    mixture_lower_bound: float | None = None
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
