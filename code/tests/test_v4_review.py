from txagentrag.join import (
    AHRJoinEngine, JoinContract, JoinRecord, MoleculeCanonicalizer,
    expected_recall_at_k_bound, normalize_qualifiers, optimizer_stats,
)
from txagentrag.join.canonicalize import CanonicalizationPolicy
from txagentrag.join.shift import diagnose_conditional_proxy_shift


def test_decision_bound_restricted_bridge():
    b=expected_recall_at_k_bound(.95)
    assert b.expected_recall_at_k_lower_bound == .95
    assert len(b.assumptions)==3


def test_qualifier_normalization_units_assay_species():
    q=normalize_qualifiers({'value':'0.05','unit':'uM','assay':'Binding Assay','organism':'human'})
    assert q['unit']=='nm' and q['value_nm']=='50'
    assert q['assay']=='binding' and q['organism']=='homo sapiens'


def test_many_to_many_multimap_with_oracle():
    left=[
        JoinRecord('L1','CCO',{'target':'T'},truth_key='A'),
        JoinRecord('L2','CCO',{'target':'T'},truth_key='A'),
        JoinRecord('L3','CCN',{'target':'T'},truth_key='B'),
    ]
    right=[JoinRecord('R','OCC',{'target':'T'},truth_key='A')]
    c=JoinContract(thresholds=(.5,),sample_size=0,max_matches_per_query=2,max_oracle_candidates=3,uncertain_margin=1.0)
    res=AHRJoinEngine(c).join(left,right,oracle=lambda l,r:l.truth_key==r.truth_key,calibrate=False)
    assert set(res.multimap()['R']) == {'L1','L2'}


def test_proxy_families_construct():
    for fam in ('morgan','maccs','rdkit'):
        c=MoleculeCanonicalizer(fingerprint_family=fam)
        a=c.canonicalize('CCO'); b=c.canonicalize('OCC')
        assert c.tanimoto(a,b) > .99


def test_optimizer_stats_surface():
    left=[JoinRecord('L','CCO',{'target':'T'})]
    right=[JoinRecord('R','OCC',{'target':'T'})]
    res=AHRJoinEngine().join(left,right,calibrate=False)
    st=optimizer_stats(res.trace)
    assert st.logical_pairs==1 and st.contract_met


def test_tautomer_policy_is_explicit():
    a='Oc1ccccn1'; b='O=c1cccc[nH]1'
    base=MoleculeCanonicalizer(policy=CanonicalizationPolicy(canonicalize_tautomer=False))
    taut=MoleculeCanonicalizer(policy=CanonicalizationPolicy(canonicalize_tautomer=True))
    assert base.canonicalize(a).canonical_smiles != base.canonicalize(b).canonical_smiles
    assert taut.canonicalize(a).canonical_smiles == taut.canonicalize(b).canonical_smiles
