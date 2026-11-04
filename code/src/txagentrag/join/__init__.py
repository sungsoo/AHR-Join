"""AHR-Join: agentic approximate hyper-relational semantic join."""

from .engine import AHRJoinEngine
from .models import JoinContract, JoinRecord, JoinResult, JoinTrace
from .canonicalize import CanonicalizationPolicy, MoleculeCanonicalizer

__all__ = [
    "AHRJoinEngine",
    "JoinContract",
    "JoinRecord",
    "JoinResult",
    "JoinTrace",
    "MoleculeCanonicalizer",
    "CanonicalizationPolicy",
    "ShiftDiagnostic",
    "diagnose_proxy_shift",
    "top_proxy_scores",
    "NormalizationPolicy",
    "normalize_qualifiers",
    "OptimizerStats",
    "optimizer_stats",
    "optimizer_stats_detailed",
    "DecisionBound",
    "expected_recall_at_k_bound",
    "ConditionalShiftDiagnostic",
    "diagnose_conditional_proxy_shift",
    "FeatureShiftDiagnostic",
    "diagnose_feature_shift",
    "ConformalShiftDiagnostic",
    "diagnose_split_conformal_shift",
    "ShiftMitigation",
    "recommend_shift_mitigation",
    "USRCATProxy",
    "SQLiteBlockIndex",
    "SupervisedERLinker",
    "TfidfSemanticJoin",
    "beta_mixture_anytime_lower_bound",
    "anytime_stopping_time",
]

from .policy import AdaptiveJoinPolicy, JoinPolicyDecision, JoinPolicyState

from .shift import (
    ShiftDiagnostic, diagnose_proxy_shift, top_proxy_scores, proxy_feature_rows,
    FeatureShiftDiagnostic, diagnose_feature_shift,
    ConformalShiftDiagnostic, diagnose_split_conformal_shift,
    ShiftMitigation, recommend_shift_mitigation,
)

from .normalization import NormalizationPolicy, normalize_qualifiers
from .optimizer import OptimizerStats, optimizer_stats, optimizer_stats_detailed
from .decision import DecisionBound, expected_recall_at_k_bound
from .shift import diagnose_conditional_proxy_shift, ConditionalShiftDiagnostic

from .blocking import SparseSignatureBlocker, DenseDescriptorBlocker, DenseNgramBlocker, BlockingMetrics, evaluate_blocker
from .qualifier import (
    reliability_aware_compatible, reliability_weighted_compatibility,
    QualifierReliabilityEstimate, estimate_qualifier_reliability,
)

from .metrics import MatchSafetyMetrics, evaluate_match_safety
from .similarity_baselines import (PPJoinStyleBlocker, MinHashLSHBlocker, FellegiSunterLinker, SimilarityJoinMetrics, evaluate_candidate_blocker)

from .stats import (simultaneous_lower_bound, required_all_success_sample_size, required_sample_size_for_expected_rate, precommit_block_sample_plan, beta_mixture_anytime_lower_bound, anytime_stopping_time)
from .cost_model import PlanObservation, CostPrediction, LinearPhysicalCostModel
from .portability import portability_report, compare_rdkit_openbabel
from .external_baselines import semantic_join_baseline_registry

from .proxy3d import USRCATProxy, Proxy3DResult

from .dbms_operator import SQLiteBlockIndex

from .learned_er import SupervisedERLinker, TfidfSemanticJoin, RankingMetrics, evaluate_ranker
