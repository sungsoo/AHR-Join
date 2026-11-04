from dataclasses import FrozenInstanceError
import pytest

from txagentrag.join import (
    AHRJoinEngine, JoinContract, JoinRecord,
    PPJoinStyleBlocker, MinHashLSHBlocker, FellegiSunterLinker,
    evaluate_candidate_blocker, evaluate_match_safety, optimizer_stats_detailed,
)


def test_oracle_rejection_is_fail_closed_not_false_fallback():
    left=[JoinRecord('L1','CCO',{'target':'T'},truth_key='A'), JoinRecord('L2','CCN',{'target':'T'},truth_key='B')]
    right=[JoinRecord('R','CCOCC',{'target':'T'},truth_key='NONE')]
    c=JoinContract(thresholds=(0.0,),sample_size=0,verify_all_approximate=True,max_oracle_candidates=2)
    res=AHRJoinEngine(c).join(left,right,oracle=lambda l,r:False,calibrate=False)
    assert not res.matches
    assert res.trace.oracle_rejected_queries == 1


def test_verify_all_approximate_removes_known_false_match():
    left=[JoinRecord('L1','CCO',{'target':'T'},truth_key='A')]
    right=[JoinRecord('R','CCCO',{'target':'T'},truth_key='B')]
    unsafe=AHRJoinEngine(JoinContract(thresholds=(0.0,),sample_size=0)).join(left,right,oracle=lambda l,r:False,calibrate=False)
    safe=AHRJoinEngine(JoinContract(thresholds=(0.0,),sample_size=0,verify_all_approximate=True)).join(left,right,oracle=lambda l,r:False,calibrate=False)
    assert unsafe.matches and not safe.matches


def test_contract_commitment_changes_with_epsilon_and_k_and_is_traced():
    a=JoinContract(uncertain_margin=.02,max_oracle_candidates=2)
    b=JoinContract(uncertain_margin=.05,max_oracle_candidates=2)
    c=JoinContract(uncertain_margin=.02,max_oracle_candidates=4)
    assert len({a.commitment_hash(),b.commitment_hash(),c.commitment_hash()}) == 3
    res=AHRJoinEngine(a).join([JoinRecord('L','CCO',{'target':'T'})],[JoinRecord('R','OCC',{'target':'T'})],calibrate=False)
    assert res.trace.contract_commitment == a.commitment_hash(fingerprint_family='morgan',canonicalization_policy='largest+stereo')
    with pytest.raises(FrozenInstanceError):
        a.uncertain_margin=.9


def test_detailed_optimizer_surface_has_per_block_stats():
    left=[JoinRecord('L1','CCO',{'target':'T1'},truth_key='A'),JoinRecord('L2','CCN',{'target':'T2'},truth_key='B')]
    right=[JoinRecord('R1','CCCO',{'target':'T1'},truth_key='A')]
    res=AHRJoinEngine(JoinContract(thresholds=(0.0,),sample_size=0)).join(left,right,calibrate=False)
    d=optimizer_stats_detailed(res.trace)
    assert d['global']['contract_commitment']
    assert d['blocks']
    one=next(iter(d['blocks'].values()))
    assert 'candidate_count_p95' in one and 'top_margin_mean' in one


def test_ppjoin_and_minhash_recover_simple_truth():
    left=[JoinRecord('L1','CCO',{'target':'T'},truth_key='A'), JoinRecord('L2','c1ccccc1',{'target':'T'},truth_key='B')]
    right=[JoinRecord('R1','OCC',{'target':'T'},truth_key='A'), JoinRecord('R2','c1ccccc1',{'target':'T'},truth_key='B')]
    assert evaluate_candidate_blocker(PPJoinStyleBlocker(threshold=.4),left,right,top_k=2).candidate_recall == 1.0
    assert evaluate_candidate_blocker(MinHashLSHBlocker(num_perm=32,bands=8),left,right,top_k=2).candidate_recall >= .5


def test_fellegi_sunter_separates_easy_pairs():
    l1=JoinRecord('L1','CCO',{'target':'T','assay':'binding'},truth_key='A')
    l2=JoinRecord('L2','c1ccccc1',{'target':'T','assay':'binding'},truth_key='B')
    r1=JoinRecord('R1','OCC',{'target':'T','assay':'binding'},truth_key='A')
    r2=JoinRecord('R2','c1ccccc1',{'target':'T','assay':'binding'},truth_key='B')
    fs=FellegiSunterLinker().fit([(l1,r1,True),(l2,r2,True),(l1,r2,False),(l2,r1,False)])
    assert fs.score(l1,r1) > fs.score(l1,r2)
