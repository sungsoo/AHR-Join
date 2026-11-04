from __future__ import annotations
from dataclasses import dataclass, asdict
from statistics import mean, median
from .models import JoinTrace


@dataclass(frozen=True)
class OptimizerStats:
    logical_pairs: int
    blocked_selectivity: float
    scored_selectivity: float
    ambiguity_rate: float
    oracle_escalation_rate: float
    selected_threshold: float
    contract_met: bool
    calibration_queries: int
    lower_bound: float | None
    block_size_mean: float = 0.0
    block_size_p50: float = 0.0
    block_size_p95: float = 0.0
    block_size_max: int = 0
    contract_commitment: str = ""

    def as_dict(self):
        return asdict(self)


def _p95(xs: list[int]) -> float:
    if not xs:
        return 0.0
    ys=sorted(xs); idx=min(len(ys)-1, max(0, int(round(.95*(len(ys)-1)))))
    return float(ys[idx])


def optimizer_stats(trace: JoinTrace) -> OptimizerStats:
    total = max(1, trace.total_possible_pairs)
    scored = trace.execution_scored_pairs or trace.scored_pairs
    amb_denom = max(1, trace.candidate_pairs)
    lb = trace.policy_steps[-1].recall_lower_bound if trace.policy_steps else None
    bs=list(trace.block_sizes.values())
    return OptimizerStats(
        logical_pairs=trace.total_possible_pairs,
        blocked_selectivity=(trace.total_possible_pairs - trace.blocked_pairs) / total,
        scored_selectivity=scored / total,
        ambiguity_rate=trace.execution_oracle_calls / amb_denom,
        oracle_escalation_rate=trace.total_oracle_calls / max(1, trace.end_to_end_scored_pairs),
        selected_threshold=trace.selected_threshold,
        contract_met=trace.contract_met,
        calibration_queries=trace.calibration_queries,
        lower_bound=lb,
        block_size_mean=mean(bs) if bs else 0.0,
        block_size_p50=median(bs) if bs else 0.0,
        block_size_p95=_p95(bs),
        block_size_max=max(bs) if bs else 0,
        contract_commitment=trace.contract_commitment,
    )


def optimizer_stats_detailed(trace: JoinTrace) -> dict:
    """Plan-facing statistics, including per-block selectivity/ambiguity/oracle observations."""
    global_stats=optimizer_stats(trace).as_dict()
    blocks={}
    keys=set(trace.block_sizes)|set(trace.block_query_counts)|set(trace.block_candidate_counts)|set(trace.block_ambiguous_counts)|set(trace.block_oracle_calls)
    for k in sorted(keys):
        q=max(1,trace.block_query_counts.get(k,0))
        size=trace.block_sizes.get(k,0)
        cand=trace.block_candidate_counts.get(k,0)
        amb=trace.block_ambiguous_counts.get(k,0)
        oc=trace.block_oracle_calls.get(k,0)
        cs=list(trace.block_candidate_count_samples.get(k, []))
        ms=list(trace.block_top_margin_samples.get(k, []))
        blocks[k]={
            'left_block_size':size,
            'queries':trace.block_query_counts.get(k,0),
            'mean_candidates_per_query':cand/q,
            'candidate_count_p50':median(cs) if cs else 0.0,
            'candidate_count_p95':_p95(cs),
            'top_margin_mean':mean(ms) if ms else 0.0,
            'top_margin_p10':(sorted(ms)[max(0, int(.10*(len(ms)-1))) ] if ms else 0.0),
            'ambiguity_rate_per_query':amb/q,
            'oracle_calls_per_query':oc/q,
        }
    global_stats.update({
        'approximate_queries': trace.approximate_queries,
        'singleton_approximate_queries': trace.singleton_approximate_queries,
        'verified_approximate_queries': trace.verified_approximate_queries,
        'verify_all_trigger_queries': trace.verify_all_trigger_queries,
        'many_to_many_queries': trace.many_to_many_queries,
        'verify_all_trigger_rate': trace.verify_all_trigger_queries / max(1, trace.approximate_queries),
        'singleton_approximate_rate': trace.singleton_approximate_queries / max(1, trace.approximate_queries),
    })
    return {'global':global_stats,'blocks':blocks}
