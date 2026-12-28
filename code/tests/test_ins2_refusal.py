"""INS-v2: refusal withholds output, one residual rule for both phases, label reuse, tautomer key."""
import pytest

from .test_ins1_floor import ORACLE, FakeCanon, workload
from .test_ins1_topk import contract, ranked, PairCanon
from txagentrag.join.canonicalize import MoleculeCanonicalizer
from txagentrag.join.engine import AHRJoinEngine
from txagentrag.join.models import JoinContract, JoinRecord


def join(data, *, oracle=ORACLE, separate=True, calibrate=True, **kw):
    left, right, table = data
    kw = {"sample_size": 10_000, "qualifier_keys": ("target",), "thresholds": (.8, .5, .2), "random_seed": 1,
          "coverage_floor": .1, "verify_all_approximate": True, **kw}
    return AHRJoinEngine(JoinContract(**kw), canonicalizer=FakeCanon(table)).join(
        left, right, oracle=oracle, calibrate=calibrate, calibration_right=list(right) if separate else None)


def test_unmet_contract_emits_exact_matches_only():
    data = workload([.9] * 40, n_exact=25)                      # 40 residual queries cannot support .95
    res = join(data)
    assert res.trace.certificate_status == "refused" and res.trace.refused_queries == 40
    assert {m.method for m in res.matches} == {"raw_exact"} and len(res.matches) == 25
    assert res.trace.refused_exhaustive_call_bound == 40        # one candidate above the floor per query
    flagged = join(data, on_unmet="flag")
    assert not flagged.trace.contract_met and len(flagged.matches) == 65


def test_vacuous_floor_is_refused_too():
    res = join(workload([.3] * 100), coverage_floor=None)
    assert res.trace.certificate_status == "vacuous_floor" and res.matches == []


def test_verify_all_without_an_oracle_emits_nothing_unverified():
    for kw in ({"oracle": None}, {"enable_execution_oracle": False}):
        for calibrate in (True, False):
            res = join(workload([.9] * 100, n_exact=5), calibrate=calibrate, **kw)
            assert len(res.matches) == 5 and res.trace.unverified_approximate_matches == 0


def test_certified_contract_still_emits():
    res = join(workload([.9] * 100))
    assert res.trace.certificate_status == "certified" and res.trace.refused_queries == 0 and len(res.matches) == 100


def test_batch_mode_reuses_calibration_answers():
    data = workload([.9] * 200, n_unmatched=10)
    part = join(data, separate=False, sample_size=80)
    tr = part.trace
    assert tr.certificate_status == "certified" and len(part.matches) == 200
    assert tr.calibration_confirmed_matches == 80
    assert tr.execution_oracle_calls == 120                      # nothing is asked twice
    small = join(workload([.9] * 40), separate=False)            # the scan answered the whole batch
    assert small.trace.certificate_status == "exhaustive" and len(small.matches) == 40


def test_refused_batch_keeps_confirmed_answers():
    data = workload([.9] * 60 + [.15] * 60)
    res = join(data, separate=False, sample_size=100)
    assert res.trace.certificate_status == "refused" and res.trace.refused_queries == 20
    assert len(res.matches) == 100 and all(m.verified for m in res.matches)


def test_ambiguous_identity_is_residual_in_both_phases():
    left, right, table = workload([.9] * 100)
    for i in range(100):                                         # a second record with the query's own identity
        left += [JoinRecord(f"A{i}", f"R{i}", {"target": f"T{i}"}, truth_key=f"p{i}"),
                 JoinRecord(f"B{i}", f"R{i}", {"target": f"T{i}"}, truth_key="none")]
    res = join((left, right, table))
    assert res.trace.calibration_excluded_exact == 0 and res.trace.exact_raw_matches == 0
    assert res.trace.calibration_residual_queries == 100


def test_topk_refusal_withholds():
    left, right, table = ranked([0] * 40)
    res = AHRJoinEngine(contract(), canonicalizer=PairCanon(table)).join(left, right, oracle=ORACLE,
                                                                        calibration_right=list(right))
    assert res.trace.certificate_status == "refused" and res.matches == []


def test_tautomer_key_links_what_inchikey_misses():
    pytest.importorskip("rdkit")
    a, b = "CC(=O)CC(C)=O", "CC(O)=CC(C)=O"                      # acetylacetone, keto and enol
    can = MoleculeCanonicalizer()
    assert can.canonicalize(a).inchikey != can.canonicalize(b).inchikey
    assert can.tautomer_key(a) == can.tautomer_key(b)
    q = {"target": "T"}
    left, right = [JoinRecord("L", a, q, truth_key="p")], [JoinRecord("R", b, q, truth_key="p")]
    for tier, n in (("off", 0), ("verify_collisions", 1)):
        c = JoinContract(thresholds=(.99,), tautomer_tier=tier)
        assert len(AHRJoinEngine(c).join(left, right, oracle=ORACLE, calibrate=False).matches) == n


def test_contract_hash_covers_chemistry():
    h = {JoinContract().commitment_hash(chemistry_config=MoleculeCanonicalizer(radius=r).config_label) for r in (2, 3)}
    assert len(h) == 2
