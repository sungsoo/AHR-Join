"""INS-v2, second review round: the contract of the paper as a preset, its precondition, and two status fixes."""
import pytest

from .test_ins1_floor import ORACLE, FakeCanon, workload
from txagentrag.join.engine import AHRJoinEngine
from txagentrag.join.presets import calibration_size, proposition_condition, residual_contract


def run(data, separate=False, **kw):
    left, right, table = data
    return AHRJoinEngine(residual_contract(connectivity_tier="off", **kw), canonicalizer=FakeCanon(table)).join(
        left, right, oracle=ORACLE, calibration_right=list(right) if separate else None)


def test_preset_is_the_contract_of_the_paper():
    c = residual_contract()
    assert (c.target_recall, c.confidence, c.sample_size, c.thresholds, c.coverage_floor) == (.95, .95, 100, (.11,), .10)
    assert c.verify_limit_ladder == (0, 50, 20, 10, 5, 3, 2, 1) and c.calibration_success == "topk"
    assert c.verify_all_approximate and c.on_unmet == "refuse" and c.tautomer_tier == "off"
    assert residual_contract(max_limit=10).verify_limit_ladder == (10, 5, 3, 2, 1)
    assert residual_contract(max_limit=7).verify_limit_ladder == (7, 5, 3, 2, 1)
    assert calibration_size(900) == 100 and calibration_size(20741) == 519


def test_preset_rejects_what_the_proposition_does_not_cover():
    assert proposition_condition(.95, .05, 100) and not all(proposition_condition(.95, .45, n) for n in range(20, 400))
    bad = next(n for n in range(20, 400) if not proposition_condition(.95, .45, n))
    with pytest.raises(ValueError):
        residual_contract(alpha=.45, sample_size=bad)
    with pytest.raises(ValueError):
        residual_contract(threshold=.10)


def test_complete_scan_without_any_partner_is_exhaustive():
    tr = run(workload([], n_exact=20, n_unmatched=30)).trace
    assert tr.certificate_status == "exhaustive" and tr.contract_met


def test_trace_names_the_source_of_the_sample():
    data = workload([.9] * 200)
    assert run(data).trace.certificate_scope == "batch"
    assert run(data, separate=True).trace.certificate_scope == "separate_sample"


def test_engine_applies_the_size_rule_after_the_exact_stage():
    data = workload([.9] * 500, n_exact=300, n_unmatched=40)
    small, ruled = run(data, sample_divisor=0).trace, run(data, sample_divisor=4, sample_basis="queries").trace
    assert small.calibration_target == small.calibration_residual_queries == 100
    assert ruled.calibration_target == calibration_size(540, divisor=4) == 135 == ruled.calibration_residual_queries
    assert run(data).trace.calibration_target == 100            # one per 40 of 540 is below the minimum
    assert run(data, sample_divisor=4, sample_size=200, sample_basis="queries").trace.calibration_target == 200


def test_size_rule_and_older_contracts():
    from txagentrag.join.models import JoinContract
    assert residual_contract().sample_divisor == 40 and JoinContract().sample_divisor == 0
    assert residual_contract().commitment_hash() != residual_contract(sample_divisor=0).commitment_hash()
    with pytest.raises(ValueError):
        JoinContract(sample_divisor=40, max_sample_rounds=1)
    assert all(proposition_condition(.95, .05, calibration_size(m)) for m in range(1, 60000, 97))
    assert calibration_size(37, minimum=37, target=.95, alpha=.45) > 37


def test_sample_too_small_to_certify_is_rejected():
    residual_contract(sample_size=59)
    with pytest.raises(ValueError, match="at least 59"):
        residual_contract(sample_size=58)


def test_similarity_switch_changes_the_contract_hash():
    from txagentrag.join.statements import StatementCanonicalizer
    a, b = (residual_contract().commitment_hash(chemistry_config=StatementCanonicalizer(x).config_label) for x in (True, False))
    assert a != b
