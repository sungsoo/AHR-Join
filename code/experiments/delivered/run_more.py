#!/usr/bin/env python3
"""Descriptive checks asked for in review: SUPG with a rank proxy beyond workloads A and B, and the year as part of similarity.

SUPG uses the functions of b_confirm: the formulas of the paper and, on the same sample, the conventions of the public code. As there, it samples as many pair labels as calibration
of AHR-Join costs on the same sample, and both methods are described by the recall that the user receives.

    python run_more.py --part natural|statements|full --data DIR --output FILE
"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "b_confirm/code")]
import run_delivered as d  # noqa: E402
from b_policies import COEF, NEVER, supg_count, supg_sample, verify_selected  # noqa: E402

rr, rn = d.rr, d.rn


def supg(w, rng, n, reps, share=1.0):
    """share: label budget of SUPG as a part of the calls that calibration of AHR-Join costs on the same sample"""
    size = np.array([len(s) for s in w.scores]); q = np.repeat(np.arange(w.n_res), size)
    j = np.arange(len(q)) - np.repeat(np.cumsum(size) - size, size); first = np.where(w.has, w.rank, NEVER); lab = j == first[q]
    o = np.argsort(j, kind="stable"); a, rows, own, labelled = 1 / (1.0 + j[o]), {v: [] for v in COEF}, [], []
    goal = d.slack_target(w.n_exact, w.n_res); slack = []
    for _ in range(reps):
        drawn = w.draw(rng, n); seen = np.zeros(w.n_res, bool); seen[drawn] = True; m = drawn[w.has[drawn]]; s = int(w.scan[drawn].sum()); budget = max(1, round(share * s))
        for target, out in ((d.GOAL, own), (goal, slack)):
            k = d.select(w.truth[m], w.rank[m], target)
            if k is not None:
                hit, calls = w.at_k(d.T0, k); got = w.has & (hit | seen); out.append((got[w.has].mean(), s + int(calls[~seen].sum()) + w.ex_calls))
        S, mass = supg_sample(a, budget, rng); pick = o[S]; known = np.zeros(len(q), bool); known[pick] = True
        labelled.append(int(lab[known].sum()))
        for v, coef in COEF.items():      # both variants see the same sample of pairs
            c = supg_count(a, lab[pick], S, mass, coef, d.GOAL, public=v == "official"); sel = np.zeros(len(q), bool); sel[o[:c]] = True
            got, ask, done = verify_selected(q, j, lab, first, w.n_res, sel, known)
            rows[v].append((got[w.has].mean(), int(known.sum()) + ask + int(w.conn[~done].sum()) + w.ex_calls))
    f = lambda v: {"recall": float(np.mean([x for x, _ in v])), "calls": float(np.mean([y for _, y in v])), "below": sum(x < d.GOAL for x, _ in v) / reps, "returned": len(v) / reps}
    return {"partners": int(w.has.sum()), "n": n, "ahr": f(own), "slack": f(slack), "supg_rank": f(rows["paper"]), "supg_rank_public": f(rows["official"]),
            "supg_partners": float(np.mean(labelled)), "scan": float(w.scan.sum() + w.ex_calls)}


def sweep(w, seed, n, reps):
    """SUPG with other label budgets; own random numbers, so that the main rows stay as they are"""
    keep = ("supg_rank", "supg_rank_public", "supg_partners")
    return {str(b): {k: v for k, v in supg(w, np.random.default_rng([*seed, 9, i]), n, reps, b).items() if k in keep} for i, b in enumerate((.25, .5, 2.0, 4.0, 1 / 16, 1 / 8))}


def natural(job):
    root, name = job; left, right, partners = rn.load(root, name); w = d.KWorkload(rn.profile(left, right, partners))
    out = {"pair": name, "supg": supg(w, np.random.default_rng([901, 4]), 100, 200)}
    out["budgets"] = sweep(w, (901,), 100, 200)
    if name == "DBLP-ACM":
        out["small"] = {str(k): d.evaluate(w, None, np.random.default_rng([901, 6, k]), k, 2000) for k in (30, 60)}
        tok = lambda rows: [(i, k, s | ({f"year{k[1]}"} if k else set())) for i, k, s in rows]
        v = d.KWorkload(rn.profile(tok(left), tok(right), partners)); rk = v.rank[v.has]
        out["year"] = {"partners": int(v.has.sum()), "not_first": int((rk > 0).sum()), **d.evaluate(v, None, np.random.default_rng([901, 5]), 100, 2000)}
    return out


def report(w, dec, seed, *_):
    return supg(w, np.random.default_rng([seed, 4]), rr.rule(w.n_res), 50) | {"budgets": sweep(w, (seed,), rr.rule(w.n_res), 50)}


rr.report = report          # at import, so that worker processes use it as well


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("natural", "statements", "full"), required=True); ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True); ap.add_argument("--jobs", type=int, default=4); a = ap.parse_args(); t0, keys = time.time(), {}
    src = str(a.data / "BindingDB_Kd.csv")
    if a.part == "natural":
        fn, jobs = natural, [(a.data, n) for n in rn.PAIRS]
    elif a.part == "statements":
        fn, jobs = rr.statements, [(str(a.data), s, 50) for s in range(701, 709)]
    else:
        fn, jobs = rr.chemistry, [(src, s, "all", 50) for s in range(701, 709)]
        import pandas as pd
        u = sorted(set(pd.read_csv(src, usecols=["Drug"])["Drug"].astype(str)))
        with ProcessPoolExecutor(a.jobs) as ex:
            for part in ex.map(d.rw.key_chunk, [u[i::200] for i in range(200)]):
                keys |= part
    with ProcessPoolExecutor(a.jobs, initializer=d.rw.share_keys, initargs=(keys,)) as ex:
        rows = list(ex.map(fn, jobs))
    a.output.write_text(json.dumps({"part": a.part, "status": "descriptive, asked for in review", "per_seed": rows}, indent=1)); print("saved", a.output, round(time.time() - t0), "s")
