"""INS-v2, third review loop: status after a complete scan, no question asked twice, and n from the number of partners."""
import random
from collections import Counter

import pytest

from .test_ins1_floor import ORACLE, FakeCanon, workload
from txagentrag.join.canonicalize import MoleculeCanonicalizer
from txagentrag.join.engine import AHRJoinEngine
from txagentrag.join.models import JoinContract, JoinRecord
from txagentrag.join.presets import residual_contract


def run(data, oracle=ORACLE, **kw):
    left, right, table = data
    return AHRJoinEngine(residual_contract(connectivity_tier="off", **kw), canonicalizer=FakeCanon(table)).join(left, right, oracle=oracle)


@pytest.mark.parametrize("seed", range(5))
def test_a_complete_scan_is_exhaustive_even_if_exact_queries_follow(seed):
    data = workload([.9] * 100, n_exact=300)
    t = run(data, max_limit=3, random_seed=seed).trace
    assert t.certificate_status == "exhaustive" and t.contract_met and t.calibration_residual_queries == 100


def chemistry(n=130):
    """every query loses its stereochemistry, so that only the connectivity key proposes its partner"""
    left, right = [], []
    for i in range(n):
        s = "C" * (i % 12 + 1) + "[C@H](N)" + "O" * (i // 60) + "C" * (i % 11 + 2) + "F"; q = {"target": f"T{i // 10}"}
        left.append(JoinRecord(f"L{i}", s, q, truth_key=str(i))); right.append(JoinRecord(f"R{i}", s.replace("@", "").replace("[CH]", "C"), q, truth_key=str(i if i % 3 else -i - 1)))
    return left, right


@pytest.mark.parametrize("divisor", (0, 40))
def test_loose_keys_are_confirmed_once(divisor):
    left, right = chemistry(); asked = Counter()

    def oracle(a, b):
        asked[a.key, b.key] += 1; return a.truth_key == b.truth_key
    t = AHRJoinEngine(residual_contract(sample_divisor=divisor, sample_size=59), canonicalizer=MoleculeCanonicalizer()).join(left, right, oracle=oracle).trace
    assert asked and t.calibration_oracle_calls + t.execution_oracle_calls == sum(asked.values())
    if divisor == 0:
        both = AHRJoinEngine(residual_contract(sample_divisor=40, sample_size=59), canonicalizer=MoleculeCanonicalizer()).join(left, right, oracle=ORACLE).trace
        assert both.calibration_oracle_calls + both.execution_oracle_calls == sum(asked.values())


def test_n_follows_the_estimated_number_of_partners():
    few, many = workload([.9] * 400, n_unmatched=3600), workload([.9] * 4000)
    kw = dict(sample_divisor=10)
    assert run(few, sample_basis="queries", **kw).trace.calibration_target == 400
    a, b = run(few, **kw).trace, run(many, **kw).trace
    assert a.calibration_target == a.calibration_residual_queries == 100 and b.calibration_target == b.calibration_residual_queries == 400


def test_n_does_not_depend_on_the_ranks():
    """same found/not-found pattern, other scores: the same n"""
    rng = random.Random(3); good = workload([.9] * 1500, n_unmatched=500); bad = workload([rng.choice((.9, .105)) for _ in range(1500)], n_unmatched=500)
    a, b = (run(d, sample_divisor=10).trace for d in (good, bad))
    assert a.calibration_target == b.calibration_target > 100 and a.contract_met and not b.contract_met


def test_preset_and_older_hashes():
    c = residual_contract(); assert c.sample_basis == "partners" and residual_contract(sample_divisor=0).sample_basis == "queries"
    assert c.commitment_hash() != residual_contract(sample_basis="queries").commitment_hash()
    with pytest.raises(ValueError):
        JoinContract(sample_basis="partners")


def test_bad_input_is_reported():
    left, right, table = workload([.9] * 120)
    from dataclasses import replace
    with pytest.raises(ValueError, match="unique"):
        run((left, [*right, replace(right[1], key="R0")], table))
    with pytest.warns(UserWarning, match="no block value"):
        run((left, [replace(right[0], qualifiers={}), *right[1:]], table))


def test_incomplete_statements_are_never_identical():
    from txagentrag.join.statements import StatementCanonicalizer
    c = StatementCanonicalizer(); text = "s:Q1\tp=v"
    assert c.canonicalize(text).raw != c.canonicalize(text).raw and c.canonicalize("s:Q1\to:Q2").raw == c.canonicalize("s:Q1\to:Q2").raw
