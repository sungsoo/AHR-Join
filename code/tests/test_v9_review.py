from __future__ import annotations

from pathlib import Path

from txagentrag.join import (
    AHRJoinEngine,
    JoinContract,
    JoinRecord,
    SQLiteBlockIndex,
    SupervisedERLinker,
    TfidfSemanticJoin,
    USRCATProxy,
    anytime_stopping_time,
    beta_mixture_anytime_lower_bound,
    semantic_join_baseline_registry,
)
from txagentrag.join.shift import FeatureShiftDiagnostic, FeatureShiftStat, recommend_shift_mitigation


def test_anytime_beta_mixture_precommitted_all_success_stop():
    stop, path = anytime_stopping_time([1] * 185, .95, confidence=.95, family_size=11)
    assert stop == 121
    assert path[119] < .95 <= path[120]
    assert beta_mixture_anytime_lower_bound(121, 121, confidence=.95, family_size=11) >= .95


def test_sqlite_block_index_uses_explicit_btree(tmp_path: Path):
    records = [JoinRecord(f"k{i}", "CCO", {"target": f"T{i%3}"}) for i in range(90)]
    idx = SQLiteBlockIndex(tmp_path / "idx.sqlite")
    idx.build(records)
    plan = " ".join(idx.explain_block_query("T1"))
    assert "idx_ahr_block" in plan
    con = idx.connect()
    try:
        assert len(idx.query_block(con, "T1")) == 30
    finally:
        con.close()


def test_local_learned_er_and_tfidf_controls_rank_true_pair_first():
    left = [
        JoinRecord("a", "CCO", {"target":"T", "measurement":"Kd"}, truth_key="A"),
        JoinRecord("b", "CCN", {"target":"T", "measurement":"Kd"}, truth_key="B"),
        JoinRecord("c", "CCC", {"target":"T", "measurement":"Kd"}, truth_key="C"),
    ]
    q = JoinRecord("q", "OCC", {"target":"T", "measurement":"Kd"}, truth_key="A")
    er = SupervisedERLinker().fit([(left[0],q,True),(left[1],q,False),(left[2],q,False)])
    assert max(left, key=lambda x: er.score(x,q)).key == "a"
    tf = TfidfSemanticJoin().fit(left)
    assert tf.rank(q, top_k=3)[0][1].key == "a"


def test_oracle_budget_fails_closed_for_unverified_stereo_match():
    left = [JoinRecord("l", "C[C@H](O)C(=O)O", {"target":"T"}, truth_key="X")]
    right = [JoinRecord("r", "CC(O)C(=O)O", {"target":"T"}, truth_key="X")]
    oracle = lambda l,r: l.truth_key == r.truth_key
    blocked = JoinContract(
        thresholds=(.5,), sample_size=0, verify_all_approximate=True,
        qualifier_keys=("target",), fingerprint_weight=1.0, qualifier_weight=0.0,
        oracle_repeats=3, max_execution_oracle_calls=2,
    )
    res = AHRJoinEngine(blocked).join(left,right,oracle=oracle,calibrate=False)
    assert res.mapping() == {}
    assert res.trace.oracle_budget_exhausted_queries == 1
    allowed = JoinContract(
        thresholds=(.5,), sample_size=0, verify_all_approximate=True,
        qualifier_keys=("target",), fingerprint_weight=1.0, qualifier_weight=0.0,
        oracle_repeats=3, max_execution_oracle_calls=3,
    )
    res2 = AHRJoinEngine(allowed).join(left,right,oracle=oracle,calibrate=False)
    assert res2.mapping() == {"r":"l"}
    assert res2.trace.execution_oracle_calls == 3


def test_usr_cat_proxy_is_deterministic_for_equivalent_small_molecule():
    p = USRCATProxy(n_conformers=1, optimize=False, seed=17)
    a = p.similarity("CCO", "OCC")
    b = p.similarity("CCO", "OCC")
    assert abs(a-b) < 1e-12
    assert 0.99 <= a <= 1.0


def test_shift_mitigation_is_conservative_for_geometry_and_ambiguity():
    d = FeatureShiftDiagnostic(
        20,20,
        (
            FeatureShiftStat("top_score",.3,.001,.9,.7,True),
            FeatureShiftStat("candidate_count",.4,.001,10,30,True),
        ),
        .05,True,
    )
    m = recommend_shift_mitigation(d)
    assert m.force_verify_all and m.tighten_qualifiers and m.require_local_recalibration
    assert m.action == "TIGHTEN-VERIFY-RECALIBRATE"


def test_external_registry_does_not_claim_unexecuted_systems():
    rows = {x["name"]: x for x in semantic_join_baseline_registry()}
    for name in ("Splink","Dedupe","LOTUS","SemBench"):
        assert name in rows
        assert rows[name]["executed_in_frozen_artifact"] is False
