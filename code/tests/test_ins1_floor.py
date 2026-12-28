"""INS-v1 (REQ-7): score floor separate from the threshold family, certificate status, three shares."""
import random

import pytest

from txagentrag.join.engine import AHRJoinEngine
from txagentrag.join.models import JoinContract, JoinRecord

ORACLE = lambda l, r: l.truth_key == r.truth_key


class FakeCanon:
    """Scores come from a table, so every case below is checkable by hand."""

    policy = None

    def __init__(self, truth_score):
        self.truth_score = truth_score

    def canonicalize(self, rep):
        from types import SimpleNamespace
        return SimpleNamespace(raw=rep, inchikey=None, canonical_smiles=None, fingerprint=None)

    def tanimoto(self, a, b):
        return self.truth_score.get(b.raw, 0.0) if a.raw[1:] == b.raw[1:] else 0.05

    def bulk_tanimoto(self, items, q):
        return [self.tanimoto(x, q) for x in items]


def workload(scores, n_exact=0, n_unmatched=0):
    """Each right query R<i> has its own left partner L<i> at the given score, in its own qualifier block."""
    left, right, table = [], [], {}
    for i, s in enumerate(scores):
        q = {"target": f"T{i}"}
        left.append(JoinRecord(f"L{i}", f"L{i}", q, truth_key=f"p{i}"))
        right.append(JoinRecord(f"R{i}", f"R{i}", q, truth_key=f"p{i}"))
        table[f"R{i}"] = s
    for i in range(n_exact):
        q = {"target": f"E{i}"}
        left.append(JoinRecord(f"LE{i}", f"X{i}", q, truth_key=f"e{i}"))
        right.append(JoinRecord(f"RE{i}", f"X{i}", q, truth_key=f"e{i}"))
    for i in range(n_unmatched):
        right.append(JoinRecord(f"N{i}", f"N{i}", {"target": f"none{i}"}, truth_key=f"n{i}"))
    return left, right, table


def run(left, right, table, **kw):
    kw = {"sample_size": 10_000, "qualifier_keys": ("target",), "thresholds": (.8, .5, .2), "random_seed": 1, **kw}
    e = AHRJoinEngine(JoinContract(**kw), canonicalizer=FakeCanon(table))
    return e.join(left, right, oracle=ORACLE, calibration_right=list(right)).trace


def test_selection_at_the_floor_is_not_a_certificate():
    data = workload([.3] * 100)
    tr = run(*data)                                   # floor defaults to min(Theta) = .2
    assert tr.selected_threshold == .2 and tr.floor_selected
    assert not tr.contract_met and tr.certificate_status == "vacuous_floor"
    ok = run(*data, coverage_floor=.1)                # same threshold, but the floor lies below it
    assert ok.selected_threshold == .2 and not ok.floor_selected
    assert ok.contract_met and ok.certificate_status == "certified"


def test_partner_between_floor_and_threshold_counts_as_failure():
    data = workload([.3] * 90 + [.15] * 10)
    assert run(*data).certificate_status == "vacuous_floor"      # the ten losses are invisible
    tr = run(*data, coverage_floor=.1)                            # the same losses now cause a refusal
    assert tr.calibration_residual_queries == 100 and tr.calibration_no_truth == 0
    assert not tr.contract_met and tr.certificate_status == "refused"


def test_partner_below_the_floor_is_reported_outside():
    tr = run(*workload([.3] * 80 + [.06] * 20), coverage_floor=.1)
    assert tr.calibration_residual_queries == 80 and tr.calibration_no_truth == 20
    assert tr.certificate_status == "certified"


def test_three_shares_sum_to_one():
    tr = run(*workload([.3] * 60 + [.06] * 10, n_exact=100, n_unmatched=30), coverage_floor=.1)
    assert abs(tr.share_exact - .5) < 1e-12
    assert abs(tr.share_outside_estimate - .5 * 40 / 100) < 1e-12
    assert abs(tr.share_exact + tr.share_residual_estimate + tr.share_outside_estimate - 1) < 1e-12


def test_sample_too_small_is_refused_not_vacuous():
    assert run(*workload([.9] * 40), coverage_floor=.1).certificate_status == "refused"


def test_mixture_scope_denominator():
    data = workload([.9] * 60, n_exact=100, n_unmatched=40)
    old = run(*data, calibration_scope="mixture")
    assert old.policy_steps[-1].sampled_queries == 200 and not old.contract_met    # 160/200 can never reach .95
    new = run(*data, calibration_scope="mixture", mixture_no_truth="exclude")
    assert new.policy_steps[-1].sampled_queries == 160 and new.contract_met and new.calibration_no_truth == 40


def test_defaults_keep_the_commitment_hash_and_new_fields_change_it():
    # Hash recorded from the POLICY-v0 implementation for the default contract.
    assert JoinContract(on_unmet="flag").commitment_hash() == "02b723945b287951"
    assert len({JoinContract().commitment_hash(), JoinContract(coverage_floor=.1).commitment_hash(),
                JoinContract(mixture_no_truth="exclude").commitment_hash()}) == 3


def test_invalid_contracts_are_rejected():
    with pytest.raises(ValueError):
        JoinContract(thresholds=(.5, .2), coverage_floor=.3)
    with pytest.raises(ValueError):
        JoinContract(mixture_no_truth="ignore")


def test_false_certification_rate_stays_below_alpha():
    """True survival at .2 is .94 < .95.  Refusals are fine; certifying .2 must be rare."""
    rng = random.Random(3); bad = 0; reps = 400
    for _ in range(reps):
        tr = run(*workload([.3 if rng.random() < .94 else .15 for _ in range(80)]), coverage_floor=.1)
        bad += tr.contract_met
    assert bad / reps <= .05 + 3 * (.05 * .95 / reps) ** .5
