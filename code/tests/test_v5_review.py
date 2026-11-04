from txagentrag.join import (
    AHRJoinEngine, JoinContract, JoinRecord,
    SparseSignatureBlocker, DenseDescriptorBlocker, evaluate_blocker,
    reliability_aware_compatible,
)


def _toy():
    left=[
        JoinRecord('L1','CCO',{'target':'T1','assay':'binding'},truth_key='A'),
        JoinRecord('L2','CCN',{'target':'T1','assay':'binding'},truth_key='B'),
        JoinRecord('L3','c1ccccc1',{'target':'T2','assay':'functional'},truth_key='C'),
    ]
    right=[
        JoinRecord('R1','OCC',{'target':'T1','assay':'binding'},truth_key='A'),
        JoinRecord('R2','NCC',{'target':'T1','assay':'binding'},truth_key='B'),
        JoinRecord('R3','c1ccccc1',{'target':'T2','assay':'functional'},truth_key='C'),
    ]
    return left,right


def test_sparse_signature_blocker_recovers_truth():
    left,right=_toy(); m=evaluate_blocker(SparseSignatureBlocker(min_shared=1),left,right,top_k=3)
    assert m.recall == 1.0 and m.reduction_ratio >= 0.0


def test_dense_descriptor_blocker_recovers_truth():
    left,right=_toy(); m=evaluate_blocker(DenseDescriptorBlocker(),left,right,top_k=2)
    assert m.recall >= 2/3


def test_soft_qualifier_gate_allows_low_reliability_conflict():
    a={'target':'T','assay':'binding'}; b={'target':'T','assay':'functional'}
    assert reliability_aware_compatible(a,b,('target','assay'),{'assay':0.4},min_hard_reliability=.8)
    assert not reliability_aware_compatible(a,b,('target','assay'),{'assay':.95},min_hard_reliability=.8)


def test_engine_soft_qualifier_blocking_preserves_candidate():
    left=[JoinRecord('L','CCO',{'target':'T','assay':'binding'},truth_key='A')]
    right=[JoinRecord('R','CCN',{'target':'T','assay':'functional'},truth_key='A')]
    hard=AHRJoinEngine(JoinContract(thresholds=(0.0,),sample_size=0,enable_execution_oracle=True)).join(left,right,oracle=lambda l,r: True,calibrate=False)
    soft=AHRJoinEngine(JoinContract(thresholds=(0.0,),sample_size=0,enable_execution_oracle=True,soft_qualifier_blocking=True,qualifier_reliability=(('assay',.4),),uncertain_margin=2.0)).join(left,right,oracle=lambda l,r: True,calibrate=False)
    assert hard.trace.unmatched == 1
    assert soft.matches

def test_many_to_many_exact_does_not_collapse_raw_fast_path():
    from txagentrag.join import AHRJoinEngine, JoinContract, JoinRecord
    left = [
        JoinRecord('L1', 'CCO', {'target':'T'}, truth_key='A'),
        JoinRecord('L2', 'OCC', {'target':'T'}, truth_key='A'),
        JoinRecord('L3', 'C(C)O', {'target':'T'}, truth_key='A'),
    ]
    right = [JoinRecord('R', 'CCO', {'target':'T'}, truth_key='A')]
    c = JoinContract(thresholds=(0.0,), sample_size=0, max_matches_per_query=3, max_oracle_candidates=8)
    res = AHRJoinEngine(c).join(left, right, oracle=lambda l, r: l.truth_key == r.truth_key, calibrate=False)
    assert set(res.multimap()['R']) == {'L1','L2','L3'}
