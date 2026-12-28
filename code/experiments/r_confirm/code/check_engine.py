#!/usr/bin/env python3
"""Complete runs of the released engine with ``residual_contract``, compared with the counts of the experiment runner.

    python check_engine.py --data DIR --output engine_check.json

Cases: chemistry A and B without and with a cap, with n = 100 and with a rule that gives n > 100, and all statements, each with
the rule of experiments 6 to 9 (one partner per 40 residual queries) and with the rule that follows the number of partners. The engine draws its sample from the batch; the runner then receives the same sample.
"""
from __future__ import annotations

import argparse, json, math, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import run_r_confirm as rc  # noqa: E402
from source_hash import source_hash  # noqa: E402
from txagentrag.join.engine import AHRJoinEngine  # noqa: E402
from txagentrag.join.models import JoinRecord  # noqa: E402
from txagentrag.join.presets import residual_contract  # noqa: E402
from txagentrag.join.statements import StatementCanonicalizer, encode  # noqa: E402


def job(x):
    data, which, seed, cap, divisor, basis = x
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*"); t0 = time.time()
    if which == "statements":
        a, b = rc.rw.perturb(rc.rw.load_statements(data), seed); p = rc.rw.profile(a, b)
        rec = lambda k, i, s, r, o, q: JoinRecord(f"{k}{i:06d}", encode(s, o, q), {"target": r}, truth_key=str(i))
        left, right = [rec("L", *z) for z in a], [rec("R", *z[:5]) for z in b]
        engine, extra = {"canonicalizer": StatementCanonicalizer()}, {"qualifier_weight": 0.0, "connectivity_tier": "off"}
    else:
        p, left, right = rc.c1.profile(str(Path(data) / "BindingDB_Kd.csv"), which, seed); engine, extra = {}, {}
        extra = {k: getattr(rc.c1.make_contract(seed, (rc.T0,)), k) for k in ("qualifier_keys", "uncertain_margin")}
    w = rc.KWorkload(p); contract = residual_contract(max_limit=cap, sample_divisor=divisor, sample_basis=basis, random_seed=seed, **extra)
    truth = lambda l, r: l.truth_key == r.truth_key
    res = AHRJoinEngine(contract, **engine).join(left, right, oracle=truth); tr = res.trace
    n, pool, where, drawn, got = max(100, math.ceil(w.n_res / divisor)) if basis == "queries" else 10**9, list(range(len(right))), {int(q): i for i, q in enumerate(w.res)}, [], 0
    random.Random(seed).shuffle(pool)
    for i in pool:
        if i in where:
            drawn.append(where[i]); got += bool(w.has[where[i]])
            if basis == "partners" and got == 100 and w.has[where[i]]:
                n = max(100, math.ceil(w.n_res * 99 / (len(drawn) - 1) / divisor))
            if got == n:
                break
    d = np.array(drawn); q = d[w.has[d]]; k = rc.select(w.truth[q], w.rank[q], rc.GOAL, cap)
    rest = np.ones(w.n_res, bool); rest[d] = False
    hit, calls = w.at_k(rc.T0, k or 0)
    if k is None:                                       # refusal: the loose keys were still tried, nothing else is emitted
        hit, calls = np.zeros(w.n_res, bool), w.conn
    mine = dict(met=k is not None, n=n, limit=k or 0, calls=int(w.scan[d].sum()) + int(calls[rest].sum()) + w.ex_calls,
                correct=w.ex_ok + int(hit[rest].sum()) + int(w.has[d].sum()))
    lt, rt = {l.key: l.truth_key for l in left}, {r.key: r.truth_key for r in right}
    eng = dict(met=tr.contract_met, n=tr.calibration_target, limit=tr.selected_verify_limit if tr.contract_met else 0,
               calls=tr.calibration_oracle_calls + tr.execution_oracle_calls, correct=sum(lt[a] == rt[b] for b, a in res.mapping().items()))
    return dict(workload=which, seed=seed, cap=cap, divisor=divisor, basis=basis, queries=len(right), match=mine == eng, runner=mine, engine=eng, seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--jobs", type=int, default=6); a = ap.parse_args()
    cases = [("statements", 701, 0, 40, "queries"), ("statements", 701, 0, 40, "partners")]
    cases += [(w, s, c, d, "queries") for w in "AB" for s in (701, 702) for c, d in ((0, 40), (0, 4), (10, 40), (5, 4))] + [(w, s, 0, 3, "partners") for w in "AB" for s in (701, 702)]
    with ProcessPoolExecutor(a.jobs) as ex:
        out = list(ex.map(job, [(a.data, *c) for c in cases]))
    a.output.write_text(json.dumps(source_hash(__file__, rc.__file__) | {"all_match": all(r["match"] for r in out), "runs": out}, indent=1))
    for r in out:
        print(r["workload"], r["seed"], r["cap"], "agrees" if r["match"] else "DIFFERS", r["runner"], "" if r["match"] else r["engine"], r["seconds"])
