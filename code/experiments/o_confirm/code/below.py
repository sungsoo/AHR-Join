#!/usr/bin/env python3
"""After the verdict of experiment 19 (descriptive): what one cut with two scores delivers if ALL residual partners count, also those below the floor, how much its cost varies, how many partners the sample holds, and how many residual queries it opens (at least one question).

    python below.py DIR RESIDUAL_COSTS OUTPUT      DIR: the pairs_*.npz of run_o_confirm.py; RESIDUAL_COSTS: results/h_confirm/residual_costs.json (number of partners below the floor)

The samples are those of run_o_confirm.py (same seeds), so the questions and the shares above the floor must equal orders.json.
"""
from __future__ import annotations

import json, sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import beta, hypergeom

import run_o_confirm as o

lm, q = o.lm, o.q


def one(folder, tag, below):
    Q = dict(np.load(folder / f"pairs_{tag}.npz")); i = list(o.CASES).index(tag); Q["easy"] = np.zeros(len(Q["similarity"]), bool); base = Q["similarity"]
    c0 = lm.Residual(Q, base); rng = np.random.default_rng([o.SEED, i, 0]); D = [c0.draw(rng) for _ in range(o.REPS)]; every = c0.N + below; out = {}
    for name, score in (("two scores", Q["trigram"]), ("learned score alone", base)):
        c = lm.Residual(Q, score); O = lm.Cut(c, lm.spread(c, base)); r, opened = [], []; best = np.full(c.W, -np.inf); np.maximum.at(best, O.q, O.sel["mixed"])      # best pair of a query that a scan would ask
        for n, drawn in D:
            vis = np.zeros(c.W, bool); vis[drawn] = True; level = q.cut(O.partner["mixed"][drawn[c.has[drawn]]], n); r.append(O.deliver("mixed", level, vis)); opened.append(int(((vis & (c.n0 > 0)) | (best >= level)).sum()))
        found = np.array([round(t[0] * c.N) for t in r]); calls = np.array([t[1] for t in r]) + 0.
        out[name] = {"low": float(np.mean(found < q.GOAL * c.N - 1e-9)), "low_all": float(np.mean(found < q.GOAL * every - 1e-9)), "recall_all": float(np.mean(found / every)), "calls": float(calls.mean()), "calls_p05": float(np.quantile(calls, .05)), "calls_p95": float(np.quantile(calls, .95)), "records": float(np.mean(opened)), "scan_records": int((c.n0 > 0).sum())}
    def exact(all_partners):                                                                # delivered recall in closed form (Section 3.7), average over the sample sizes that occurred; no ties
        miss = c0.N - int(np.ceil(q.GOAL * all_partners - 1e-9)) + 1; f = lru_cache(None)(lambda n: next(k for k in range(n, -1, -1) if beta.ppf(q.ALPHA, n - k, k + 1) >= q.GOAL))
        return float(np.mean([hypergeom.cdf(f(n), c0.N, min(miss + f(n), c0.N), n) for n, _ in D]))
    out["formula"] = {"low": exact(c0.N), "low_all": exact(every)}
    return {"case": tag, "workload": o.CASES[tag][0], "key": o.CASES[tag][1], "partners": c0.N, "below": below, "runs": o.REPS, "sampled": float(np.mean([n for n, _ in D]))} | out


if __name__ == "__main__":
    folder, costs, target = map(Path, sys.argv[1:4]); B = {(z["workload"], z["key"]): z["below_z0"] for z in json.loads(costs.read_text())["rows"] if z["score"] == "learned"}
    stored = {z["case"]: z for z in json.loads((folder / "orders.json").read_text())["rows"]}; rows = []
    for tag, (case, key) in o.CASES.items():
        r = one(folder, tag, B[case, key]); s = stored[tag]["one cut"]; assert abs(r["two scores"]["calls"] - s["trigram"]["calls"]) < 1e-6 and abs(r["learned score alone"]["calls"] - s["learned"]["calls"]) < 1e-6, (tag, r, s["trigram"])
        assert r["two scores"]["low"] == s["trigram"]["low"]; rows.append(r); print(tag, r)
    target.write_text(json.dumps({"seed": o.SEED, "rows": rows}, indent=1) + "\n")
