from __future__ import annotations

from txagentrag.join import (
    AHRJoinEngine,
    JoinContract,
    JoinRecord,
    LinearPhysicalCostModel,
    PlanObservation,
    estimate_qualifier_reliability,
    precommit_block_sample_plan,
    required_all_success_sample_size,
    simultaneous_lower_bound,
)
from txagentrag.join.shift import diagnose_feature_shift, diagnose_split_conformal_shift
from txagentrag.join.portability import portability_report


def test_v8_sample_size_floor_clears_target_only_at_or_after_n():
    target = 0.95
    n = required_all_success_sample_size(target, confidence=0.95, family_size=8)
    assert n > 1
    assert simultaneous_lower_bound(n, n, confidence=.95, family_size=8) >= target
    assert simultaneous_lower_bound(n - 1, n - 1, confidence=.95, family_size=8) < target


def test_v8_ambiguity_weighted_plan_is_precommitted_and_budgeted():
    plan = precommit_block_sample_plan(
        {'easy': 100, 'hard': 100},
        {'easy': .05, 'hard': .85},
        total_budget=30,
        min_per_nonempty_block=2,
    )
    d = {x.block: x.requested for x in plan}
    assert sum(d.values()) == 30
    assert d['hard'] > d['easy']


def test_v8_qualifier_reliability_uses_lower_bound_not_raw_rate():
    pairs=[]
    for i in range(30):
        left={'assay':'binding'}
        right={'assay':'functional' if i < 3 else 'binding'}
        pairs.append((left,right))
    est=estimate_qualifier_reliability(pairs,('assay',),confidence=.95,min_hard_reliability=.8)['assay']
    assert est.empirical_agreement == .9
    assert est.lower_bound is not None and est.lower_bound < est.empirical_agreement
    assert est.hard_eligible is False


def test_v8_feature_and_conformal_shift_api_runs_without_labels():
    left=[
        JoinRecord('L1','CCO',{'target':'T'}),
        JoinRecord('L2','CCN',{'target':'T'}),
        JoinRecord('L3','c1ccccc1',{'target':'T'}),
    ]
    cal=[JoinRecord(f'C{i}','CCO' if i%2==0 else 'CCN',{'target':'T'}) for i in range(20)]
    exe=[JoinRecord(f'E{i}','CCCCCCCC' if i%2==0 else 'C1CCCCC1',{'target':'T'}) for i in range(20)]
    f=diagnose_feature_shift(left,cal,exe,alpha=.10,min_ks=.05)
    c=diagnose_split_conformal_shift(left,cal,exe,pvalue_threshold=.10,min_ks=.05)
    assert f.calibration_n == 20 and f.execution_n == 20
    assert len(f.stats) == 4
    assert c.reference_n + c.monitor_n == 20


def test_v8_verify_all_query_budget_is_exposed():
    left=[JoinRecord('L1','CCO',{'target':'T'},truth_key='A')]
    right=[JoinRecord('R1','CCCO',{'target':'T'},truth_key='A')]
    res=AHRJoinEngine(JoinContract(thresholds=(0.0,),sample_size=0,verify_all_approximate=True)).join(
        left,right,oracle=lambda l,r:True,calibrate=False
    )
    assert res.trace.approximate_queries == 1
    assert res.trace.singleton_approximate_queries == 1
    assert res.trace.verify_all_trigger_queries == 1
    assert res.trace.verified_approximate_queries == 1


def test_v8_approximate_many_to_many_never_fans_out_unverified():
    left=[
        JoinRecord('L1','CCO',{'target':'T'},truth_key='A'),
        JoinRecord('L2','CCN',{'target':'T'},truth_key='A'),
    ]
    right=[JoinRecord('R','CCC',{'target':'T'},truth_key='A')]
    c=JoinContract(thresholds=(0.0,),sample_size=0,max_matches_per_query=2,require_verified_approximate_many_to_many=True)
    res=AHRJoinEngine(c).join(left,right,oracle=None,calibrate=False)
    assert len(res.multimap().get('R',[])) <= 1


def test_v8_retriever_caps_sameas_fanout_per_source_record():
    from txagentrag.kg.hxbiokg import HxBioKG, HyperRelFact
    from txagentrag.rag.hyperrel_retriever import HyperRelationalContextRetriever
    kg=HxBioKG()
    for i in range(5):
        kg.add_fact(HyperRelFact(f'L{i}','sameAs','TDC:R',{
            'source':'AHR-Join','join_right_record':'R','join_confidence':str(.99-i*.01)
        }))
    ctx=HyperRelationalContextRetriever(kg).retrieve(['TDC:R'],top_n=10,max_sameas_per_source_record=2)
    assert len([f for f in ctx.facts if f.relation=='sameAs']) == 2


def test_v8_cost_model_fit_predict_interface():
    obs=[
        PlanObservation(100,0,10,.01),
        PlanObservation(500,0,20,.03),
        PlanObservation(1000,0,40,.06),
        PlanObservation(1500,10,50,.11),
        PlanObservation(2000,20,60,.16),
    ]
    m=LinearPhysicalCostModel().fit(obs)
    p=m.predict(scored_pairs=1200,oracle_calls=5,queries=40)
    assert p.elapsed_s >= 0
    assert len(p.coefficients) == 4


def test_v8_openbabel_missing_is_explicit_not_fabricated():
    r=portability_report(['CCO'])
    assert r['n'] == 1
    if not r['openbabel_available']:
        assert r['exact_canonical_string_agreement'] is None
        assert 'No cross-toolkit parity number' in r['claim_boundary']
