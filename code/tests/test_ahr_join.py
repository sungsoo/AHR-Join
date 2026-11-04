from __future__ import annotations

from rdkit import Chem

from txagentrag.join import AHRJoinEngine, JoinContract, JoinRecord, MoleculeCanonicalizer


def _strip_stereo(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)




def test_canonicalizer_exact_equivalent_smiles():
    c = MoleculeCanonicalizer()
    a = c.canonicalize("C(C)O")
    b = c.canonicalize("CCO")
    assert a.inchikey == b.inchikey
    assert a.canonical_smiles == b.canonical_smiles


def test_ahr_join_recovers_stereo_stripped_alias_with_qualifier_block():
    left = [
        JoinRecord("d1", "N[C@@H](C)C(=O)O", {"target": "P1"}, truth_key="x1"),
        JoinRecord("d2", "CCCO", {"target": "P1"}, truth_key="x2"),
        JoinRecord("d3", "c1ccccc1", {"target": "P2"}, truth_key="x3"),
    ]
    right = [
        JoinRecord("r1", _strip_stereo("N[C@@H](C)C(=O)O"), {"target": "P1"}, truth_key="x1"),
        JoinRecord("r2", "OCCC", {"target": "P1"}, truth_key="x2"),
    ]
    oracle = lambda l, r: l.truth_key == r.truth_key
    contract = JoinContract(
        target_recall=0.5,
        confidence=0.8,
        sample_size=2,
        thresholds=(0.99, 0.90, 0.70),
        random_seed=1,
    )
    res = AHRJoinEngine(contract).join(left, right, oracle=oracle)
    mapping = res.mapping()
    assert mapping["r1"] == "d1"
    assert mapping["r2"] == "d2"
    assert res.trace.total_possible_pairs == 6
    assert res.trace.selected_threshold in contract.thresholds


def test_raw_identifier_fixture_path():
    left = [JoinRecord("CHEMBL1", "CHEMBL1")]
    right = [JoinRecord("CHEMBL1", "CHEMBL1")]
    res = AHRJoinEngine(JoinContract(thresholds=(0.9,), sample_size=0)).join(
        left, right, calibrate=False
    )
    assert res.mapping() == {"CHEMBL1": "CHEMBL1"}
    assert res.trace.exact_raw_matches == 1


def test_hyperrel_retriever_preserves_join_qualifiers():
    from txagentrag.kg.hxbiokg import HxBioKG, HyperRelFact
    from txagentrag.rag.hyperrel_retriever import HyperRelationalContextRetriever
    kg = HxBioKG()
    kg.add_fact(HyperRelFact("CHEMBL1", "sameAs", "TDC:CCO", {
        "join_confidence": "0.97", "source": "AHR-Join", "assay": "Kd"}))
    ctx = HyperRelationalContextRetriever(kg).retrieve(["CHEMBL1"])
    assert "join_confidence=0.97" in ctx.serialized
    assert "source=AHR-Join" in ctx.serialized




def test_disjoint_calibration_queries_supported():
    from txagentrag.join import AHRJoinEngine, JoinContract, JoinRecord
    # Deliberately ambiguous after stereochemistry removal so the exact fast path cannot bypass
    # the disjoint calibration set.
    left = [
        JoinRecord("L1", "N[C@@H](C)C(=O)O", {"target":"T"}, truth_key="1"),
        JoinRecord("L2", "N[C@H](C)C(=O)O", {"target":"T"}, truth_key="2"),
    ]
    alias = _strip_stereo("N[C@@H](C)C(=O)O")
    cal = [JoinRecord("C1", alias, {"target":"T"}, truth_key="1")]
    test = [JoinRecord("R2", alias, {"target":"T"}, truth_key="1")]
    eng = AHRJoinEngine(JoinContract(target_recall=.1, confidence=.5, sample_size=1, thresholds=(.9,.5), uncertain_margin=1.0))
    res = eng.join(left, test, oracle=lambda l,r:l.truth_key==r.truth_key, calibration_right=cal)
    assert res.trace.calibration_queries == 1
    assert "R2" in res.mapping()


def test_simultaneous_bound_is_no_larger_than_pointwise_bound():
    from txagentrag.join.stats import clopper_pearson_lower_bound
    point = clopper_pearson_lower_bound(197, 200, .95)
    simultaneous = clopper_pearson_lower_bound(197, 200, 1-(.05/11))
    assert simultaneous <= point


def test_execution_oracle_can_be_disabled_after_calibration():
    left = [
        JoinRecord("L1", "N[C@@H](C)C(=O)O", {"target":"T"}, truth_key="1"),
        JoinRecord("L2", "N[C@H](C)C(=O)O", {"target":"T"}, truth_key="2"),
    ]
    right = [JoinRecord("R1", _strip_stereo("N[C@@H](C)C(=O)O"), {"target":"T"}, truth_key="1")]
    oracle = lambda l,r: l.truth_key == r.truth_key
    c = JoinContract(target_recall=.1, confidence=.5, sample_size=1, thresholds=(.1,),
                     uncertain_margin=1.0, enable_execution_oracle=False)
    res = AHRJoinEngine(c).join(left, right, oracle=oracle, calibration_right=right)
    assert res.trace.oracle_calls == 0


def test_unique_deterministic_identity_does_not_spend_calibration_oracle():
    calls = {"n": 0}
    def oracle(l, r):
        calls["n"] += 1
        return l.truth_key == r.truth_key
    left = [JoinRecord("L1", "CCO", {"target":"T"}, truth_key="1")]
    cal = [JoinRecord("C1", "OCC", {"target":"T"}, truth_key="1")]
    ev = [JoinRecord("R1", "CCO", {"target":"T"}, truth_key="1")]
    c = JoinContract(target_recall=.5, confidence=.5, sample_size=1, thresholds=(.9,))
    res = AHRJoinEngine(c).join(left, ev, oracle=oracle, calibration_right=cal)
    assert res.trace.calibration_oracle_calls == 0
    assert res.trace.execution_oracle_calls == 0
    assert calls["n"] == 0


def test_end_to_end_oracle_accounting_includes_calibration_and_execution():
    left = [
        JoinRecord("L1", "N[C@@H](C)C(=O)O", {"target":"T"}, truth_key="1"),
        JoinRecord("L2", "N[C@H](C)C(=O)O", {"target":"T"}, truth_key="2"),
    ]
    cal = [JoinRecord("C1", _strip_stereo("N[C@@H](C)C(=O)O"), {"target":"T"}, truth_key="1")]
    ev = [JoinRecord("R1", _strip_stereo("N[C@@H](C)C(=O)O"), {"target":"T"}, truth_key="1")]
    c = JoinContract(target_recall=.1, confidence=.5, sample_size=1, thresholds=(.1,), uncertain_margin=1.0)
    res = AHRJoinEngine(c).join(left, ev, oracle=lambda l,r:l.truth_key==r.truth_key, calibration_right=cal)
    assert res.trace.total_oracle_calls == res.trace.calibration_oracle_calls + res.trace.execution_oracle_calls
    assert res.trace.end_to_end_scored_pairs == res.trace.calibration_scored_pairs + res.trace.execution_scored_pairs


def test_deterministic_exact_fast_path_skips_statistical_calibration():
    from txagentrag.join import AHRJoinEngine, JoinContract, JoinRecord

    left = [
        JoinRecord("l1", "CCO", {"target": "T1", "measurement": "Kd"}),
        JoinRecord("l2", "CCN", {"target": "T2", "measurement": "Kd"}),
    ]
    right = [
        JoinRecord("r1", "OCC", {"target": "T1", "measurement": "Kd"}),
        JoinRecord("r2", "NCC", {"target": "T2", "measurement": "Kd"}),
    ]
    result = AHRJoinEngine(JoinContract(target_recall=.99, sample_size=2)).join(
        left, right, oracle=lambda l, r: False, calibration_right=right
    )
    assert result.trace.contract_met is True
    assert result.trace.bound_method == "deterministic_exact_identity"
    assert result.trace.total_oracle_calls == 0
    assert result.trace.policy_steps[-1].action == "STOP_DETERMINISTIC_EXACT"
    assert len(result.matches) == 2


def test_v3_neutralization_can_reconcile_simple_salt_without_default_collapse():
    from txagentrag.join import CanonicalizationPolicy, MoleculeCanonicalizer
    acid = "CC(=O)O"
    sodium = "CC(=O)[O-].[Na+]"
    conservative = MoleculeCanonicalizer()
    assert conservative.canonicalize(acid).inchikey != conservative.canonicalize(sodium).inchikey
    normalized = MoleculeCanonicalizer(policy=CanonicalizationPolicy(neutralize=True))
    assert normalized.canonicalize(acid).inchikey == normalized.canonicalize(sodium).inchikey


def test_v3_tautomer_mode_does_not_silently_collapse_assigned_stereo():
    from txagentrag.join import CanonicalizationPolicy, MoleculeCanonicalizer
    c = MoleculeCanonicalizer(policy=CanonicalizationPolicy(canonicalize_tautomer=True))
    a = c.canonicalize("C[C@H](N)C(=O)O")
    b = c.canonicalize("C[C@@H](N)C(=O)O")
    assert a.inchikey != b.inchikey
    assert "preserve_stereo" in (a.warning or "")


def test_v3_multifragment_reject_policy_fails_closed():
    from txagentrag.join import CanonicalizationPolicy, MoleculeCanonicalizer
    c = MoleculeCanonicalizer(policy=CanonicalizationPolicy(fragment_policy="reject_multifragment"))
    out = c.canonicalize("CCO.O")
    assert out.canonical_smiles is None
    assert out.warning == "multifragment_rejected"


def test_v3_bulk_similarity_matches_scalar():
    from txagentrag.join import MoleculeCanonicalizer
    c = MoleculeCanonicalizer()
    q = c.canonicalize("CCO")
    xs = [c.canonicalize(x) for x in ["OCC", "CCN", "c1ccccc1"]]
    bulk = c.bulk_tanimoto(xs, q)
    scalar = [c.tanimoto(x, q) for x in xs]
    assert bulk == scalar


def test_v3_score_weights_are_configurable():
    left = [
        JoinRecord("a", "CCO", {"target":"T", "assay":"A"}, truth_key="a"),
        JoinRecord("b", "CCO", {"target":"T"}, truth_key="b"),
    ]
    right = [JoinRecord("r", "CCO", {"target":"T", "assay":"A"}, truth_key="a")]
    # Duplicate exact identities force the approximate ranking path; qualifier weight breaks the tie.
    c = JoinContract(target_recall=.1, confidence=.5, sample_size=0, thresholds=(.1,),
                     fingerprint_weight=.5, qualifier_weight=.5, qualifier_keys=("target","assay"))
    res = AHRJoinEngine(c).join(left, right, oracle=None, calibrate=False)
    assert res.mapping()["r"] == "a"


def test_v3_shift_diagnostic_detects_obvious_proxy_distribution_change():
    from txagentrag.join import diagnose_proxy_shift
    left = [
        JoinRecord("l1", "CCO", {"target":"T1"}),
        JoinRecord("l2", "c1ccccc1", {"target":"T2"}),
    ]
    cal = [JoinRecord(f"c{i}", "OCC", {"target":"T1"}) for i in range(20)]
    exe = [JoinRecord(f"e{i}", "CCCCCCCC", {"target":"T1"}) for i in range(20)]
    d = diagnose_proxy_shift(left, cal, exe, ks_threshold=.5, pvalue_threshold=.05)
    assert d.ks_stat >= .5
    assert d.warning is True

def test_engine_exposes_label_free_shift_diagnostic():
    left = [
        JoinRecord("L1", "CCO", {"target": "T"}, truth_key="1"),
        JoinRecord("L2", "c1ccccc1", {"target": "T"}, truth_key="2"),
    ]
    cal = [JoinRecord("C1", "CCO", {"target": "T"}, truth_key="1") for _ in range(12)]
    exe = [JoinRecord(f"E{i}", "[Na+].[Cl-]", {"target": "T"}, truth_key=None) for i in range(12)]
    engine = AHRJoinEngine(JoinContract())
    d = engine.diagnose_shift(left, cal, exe, ks_threshold=0.2, pvalue_threshold=0.1)
    assert d.calibration_n == 12 and d.execution_n == 12
    assert d.ks_stat >= 0.2
