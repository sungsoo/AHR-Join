"""v2 calibration semantics: residual scope, fixed-sequence bound, SAMPLE alpha spending, mixture bound."""
from txagentrag.join.engine import AHRJoinEngine
from txagentrag.join.models import JoinContract, JoinRecord
from txagentrag.join.stats import clopper_pearson_lower_bound

SMILES = ["CCO", "CCN", "CCC", "c1ccccc1O", "CC(=O)O", "CCCl", "CCBr", "c1ccncc1", "CC(C)O", "OCCO"]


def _workload(n_exact=5, n_resid=5):
    left, right = [], []
    for i, s in enumerate(SMILES[: n_exact + n_resid]):
        q = {"target": "T"}
        left.append(JoinRecord(key=f"L{i}", representation=s, qualifiers=q, truth_key=f"p{i}"))
        alias = s if i < n_exact else s + "C"  # residual queries are not exact-identical
        right.append(JoinRecord(key=f"R{i}", representation=alias, qualifiers=q, truth_key=f"p{i}"))
    return left, right


def test_residual_scope_excludes_exact_queries():
    left, right = _workload()
    oracle = lambda l, r: l.truth_key == r.truth_key
    c = JoinContract(sample_size=100, thresholds=(.9, .5, .0), target_recall=.5, qualifier_keys=("target",))
    res = AHRJoinEngine(c).join(left, right[:1] + right, oracle=oracle, calibration_right=right)
    tr = res.trace
    assert tr.calibration_scope == "residual"
    assert tr.calibration_excluded_exact == 5 and tr.calibration_residual_queries == 5
    assert all(st.sampled_queries == 5 for st in tr.policy_steps if st.action != "SAMPLE")


def test_mixture_scope_reproduces_v20_counting():
    left, right = _workload()
    oracle = lambda l, r: l.truth_key == r.truth_key
    c = JoinContract(sample_size=100, thresholds=(.9, .5, .0), target_recall=.5, qualifier_keys=("target",),
                     calibration_scope="mixture", bound_procedure="bonferroni")
    tr = AHRJoinEngine(c).join(left, right[:1] + right, oracle=oracle, calibration_right=right).trace
    assert tr.calibration_excluded_exact == 0 and all(st.sampled_queries == 10 for st in tr.policy_steps)


def test_fixed_sequence_bound_is_tighter_than_bonferroni():
    assert clopper_pearson_lower_bound(149, 150, .95) > clopper_pearson_lower_bound(149, 150, 1 - .05 / 11)


def test_mixture_bound_uses_execution_exact_fraction():
    left, right = _workload()
    oracle = lambda l, r: l.truth_key == r.truth_key
    c = JoinContract(sample_size=100, thresholds=(.9, .5, .0), target_recall=.3, qualifier_keys=("target",))
    tr = AHRJoinEngine(c).join(left, right, oracle=oracle, calibration_right=right).trace
    lb = [st for st in tr.policy_steps if st.action != "SAMPLE"][-1].recall_lower_bound
    assert abs(tr.execution_exact_fraction - .5) < 1e-12
    assert abs(tr.mixture_lower_bound - (.5 + .5 * lb)) < 1e-12


def test_rank_capped_calibration_scan_policies():
    """v16: a cap of 0 confirms nothing; 'exclude' drops every residual query, 'fail' counts each as a failure."""
    left, right = _workload()
    oracle = lambda l, r: l.truth_key == r.truth_key
    base = dict(sample_size=100, thresholds=(.9, .5, .0), target_recall=.5, qualifier_keys=("target",))
    tr_full = AHRJoinEngine(JoinContract(**base)).join(left, right, oracle=oracle, calibration_right=right).trace
    tr_exc = AHRJoinEngine(JoinContract(**base, calibration_scan_cap=0)).join(left, right, oracle=oracle, calibration_right=right).trace
    tr_fail = AHRJoinEngine(JoinContract(**base, calibration_scan_cap=0, calibration_cap_policy="fail")).join(
        left, right, oracle=oracle, calibration_right=right).trace
    assert tr_full.calibration_no_truth == 0 and tr_full.calibration_residual_queries == 5
    assert tr_exc.calibration_no_truth == 5 and tr_exc.calibration_residual_queries == 0
    assert tr_fail.calibration_residual_queries == 5 and not tr_fail.contract_met
    assert tr_exc.calibration_oracle_calls < tr_full.calibration_oracle_calls
