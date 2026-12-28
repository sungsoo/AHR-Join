"""INS-v1 (REQ-10): calibration success that includes the execution verification limit, and the K ladder."""
import random

import pytest

from .test_ins1_floor import FakeCanon, ORACLE
from txagentrag.join.engine import AHRJoinEngine
from txagentrag.join.models import JoinContract, JoinRecord

LADDER = (0, 10, 5, 3, 1)


def ranked(ranks):
    """One block per query; the partner scores .30 and sits at the given 0-based rank below distinct decoys."""
    left, right, table = [], [], {}
    for i, k in enumerate(ranks):
        q = {"target": f"T{i}"}
        right.append(JoinRecord(f"R{i}", f"R{i}", q, truth_key=f"p{i}"))
        left.append(JoinRecord(f"L{i}", f"L{i}", q, truth_key=f"p{i}"))
        table[(f"L{i}", f"R{i}")] = .30
        for j in range(k):
            left.append(JoinRecord(f"D{i}_{j}", f"D{i}_{j}", q, truth_key="none"))
            table[(f"D{i}_{j}", f"R{i}")] = .80 - .01 * j
    return left, right, table


class PairCanon(FakeCanon):
    def tanimoto(self, a, b):
        return self.truth_score.get((a.raw, b.raw), 0.05)


def contract(**kw):
    return JoinContract(**{"sample_size": 10_000, "qualifier_keys": ("target",), "thresholds": (.8, .5, .2),
                           "random_seed": 1, "coverage_floor": .1, "max_oracle_candidates": 3,
                           "verify_all_approximate": True, "calibration_success": "topk", **kw})


def run(data, **kw):
    left, right, table = data
    res = AHRJoinEngine(contract(**kw), canonicalizer=PairCanon(table)).join(
        left, right, oracle=ORACLE, calibration_right=list(right))
    truth = {r.key: r.truth_key for r in right}
    hit = sum(m.left_key[1:] == m.right_key[1:] for m in res.matches)
    assert len(truth) == len(right)
    return res.trace, hit


def test_rank_boundary_matches_execution():
    for rank, found in ((2, True), (3, False)):
        tr, hit = run(ranked([rank] * 80))
        assert (tr.certificate_status == "certified") is found
        assert hit == (80 if found else 0)


def test_survival_certifies_what_execution_loses():
    data = ranked([5] * 80)
    old, hit = run(data, calibration_success="survival")
    assert old.contract_met and hit == 0                      # the gap that REQ-10 closes
    assert not run(data)[0].contract_met
    new, hit = run(data, approx_verify_limit=6)
    assert new.contract_met and hit == 80 and new.selected_verify_limit == 6


def test_calibration_needs_no_extra_oracle_calls():
    data = ranked([i % 6 for i in range(90)])
    a, b = run(data)[0], run(data, calibration_success="survival")[0]
    assert a.calibration_oracle_calls == b.calibration_oracle_calls


def test_ladder_picks_smallest_certified_limit_and_execution_uses_it():
    data = ranked([4] * 100)
    tr, hit = run(data, verify_limit_ladder=LADDER)
    assert tr.contract_met and tr.selected_verify_limit == 5 and hit == 100
    assert [s["limit"] for s in tr.verify_limit_steps] == [0, 10, 5, 3]    # stops at the first failure
    assert tr.policy_steps[-1].successes == 100 and tr.selected_threshold == .2


def test_ladder_refuses_when_even_no_limit_fails():
    tr, _ = run(ranked([0] * 40), verify_limit_ladder=LADDER)              # 40/40 cannot support .95
    assert not tr.contract_met and tr.certificate_status == "refused"
    assert [s["limit"] for s in tr.verify_limit_steps] == [0] and tr.selected_verify_limit == 0


def test_no_limit_equals_survival():
    data = ranked([i % 9 for i in range(100)])
    a, _ = run(data, approx_verify_limit=0); b, _ = run(data, calibration_success="survival")
    assert a.selected_threshold == b.selected_threshold and a.contract_met == b.contract_met


def test_rank_follows_execution_order_not_fingerprint_order():
    """A decoy with a lower fingerprint but a better qualifier score is verified first in execution."""
    left, right, table = [], [], {}
    for i in range(80):
        q = {"target": f"T{i}", "assay": "a"}
        right.append(JoinRecord(f"R{i}", f"R{i}", q, truth_key=f"p{i}"))
        left.append(JoinRecord(f"L{i}", f"L{i}", {"target": f"T{i}", "assay": "b"}, truth_key=f"p{i}"))
        left.append(JoinRecord(f"D{i}", f"D{i}", q, truth_key="none"))
        table[(f"L{i}", f"R{i}")], table[(f"D{i}", f"R{i}")] = .30, .29
    tr, hit = run((left, right, table), qualifier_keys=("target", "assay"), approx_verify_limit=1,
                  soft_qualifier_blocking=True, qualifier_reliability=(("target", 1.0), ("assay", .5)))
    assert hit == 0 and not tr.contract_met


def test_exact_and_connectivity_limits_are_untouched():
    c = contract(approx_verify_limit=20)
    assert c.max_oracle_candidates == 3 and c.effective_verify_limit == 20
    assert contract().effective_verify_limit == 3


def test_new_fields_keep_old_hash_and_change_it_when_used():
    assert JoinContract(on_unmet="flag").commitment_hash() == "02b723945b287951"
    base = dict(verify_all_approximate=True)
    hashes = {JoinContract(**base).commitment_hash(),
              JoinContract(**base, calibration_success="topk").commitment_hash(),
              JoinContract(**base, approx_verify_limit=5).commitment_hash(),
              JoinContract(**base, calibration_success="topk", verify_limit_ladder=(0, 5)).commitment_hash()}
    assert len(hashes) == 4


@pytest.mark.parametrize("kw", [
    {"verify_all_approximate": False}, {"enable_execution_oracle": False}, {"max_execution_oracle_calls": 5},
    {"calibration_scan_cap": 10}, {"calibration_scope": "mixture"}, {"verify_limit_ladder": (5, 0)},
    {"verify_limit_ladder": (5, 5)}, {"verify_limit_ladder": (0, 5), "approx_verify_limit": 5},
    {"verify_limit_ladder": (0, 5), "max_sample_rounds": 1}, {"approx_verify_limit": -1},
    {"verify_limit_ladder": (0, 5), "bound_procedure": "bonferroni"}, {"calibration_success": "other"}])
def test_settings_that_break_the_guarantee_are_rejected(kw):
    with pytest.raises(ValueError):
        contract(**kw)


def test_false_certification_rate_of_the_ladder():
    """A partner is within the top 3 with probability .94 and within the top 5 always: choosing 3 must be rare."""
    rng = random.Random(5); bad = 0; reps = 300
    for _ in range(reps):
        tr, _ = run(ranked([0 if rng.random() < .94 else 4 for _ in range(80)]), verify_limit_ladder=(0, 5, 3))
        bad += tr.contract_met and tr.selected_verify_limit == 3
    assert bad / reps <= .05 + 3 * (.05 * .95 / reps) ** .5
