#!/usr/bin/env python3
"""After the verdict of experiment 19 (descriptive): what it costs to cover ALL residual partners, also those below the floor. If a share d of them lies below it, the target g/(1-d) above it covers all.

    python raised.py DIR RESIDUAL_COSTS OUTPUT      arguments as in below.py

One cut with two scores, 2,000 samples; d is the true share, which a user can only bound with a check of its own. The sample grows to the smallest size that can certify the raised target, if 100 partners are too few.
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np

import run_o_confirm as o

lm, q, z = o.lm, o.q, o.z; SEED = 2305


def smallest(goal):
    """smallest sample in which no failure certifies the goal"""
    return next(n for n in range(1, 10 ** 6) if z.tolerated(n, goal, q.ALPHA) >= 0)


def one(folder, tag, below):
    Q = dict(np.load(folder / f"pairs_{tag}.npz")); Q["easy"] = np.zeros(len(Q["similarity"]), bool); base = Q["similarity"]; c = lm.Residual(Q, Q["trigram"]); O = lm.Cut(c, lm.spread(c, base)); every = c.N + below; share = below / every; goal = q.GOAL / (1 - share); need = smallest(goal)
    rng = np.random.default_rng([SEED, list(o.CASES).index(tag)]); plain, up, sizes = [], [], []
    for _ in range(o.REPS):
        order = rng.permutation(c.W); seen = np.cumsum(c.has[order])
        for size, target, r in ((100, q.GOAL, plain), (max(100, need), goal, up)):
            drawn = order[:int(np.searchsorted(seen, size)) + 1]; vis = np.zeros(c.W, bool); vis[drawn] = True; r.append(O.deliver("mixed", q.cut(O.partner["mixed"][drawn[c.has[drawn]]], size, target), vis)[:2])
    f = lambda r: {"calls": float(np.mean([t[1] for t in r])), "low_all": float(np.mean([round(t[0] * c.N) < q.GOAL * every - 1e-9 for t in r])), "low_target": float(np.mean([t[0] < (q.GOAL if r is plain else goal) - 1e-9 for t in r]))}
    return {"case": tag, "partners": c.N, "below": below, "share": share, "target": goal, "sample": max(100, need), "tolerated": int(z.tolerated(max(100, need), goal, q.ALPHA)), "scan": int(c.scan.sum()) + c.key_calls, "runs": o.REPS, "target .95": f(plain), "raised target": f(up)}


if __name__ == "__main__":
    folder, costs, target = map(Path, sys.argv[1:4]); B = {(r["workload"], r["key"]): r["below_z0"] for r in json.loads(costs.read_text())["rows"] if r["score"] == "learned"}; rows = []
    for tag, (case, key) in o.CASES.items():
        rows.append(one(folder, tag, B[case, key])); print(rows[-1])
    target.write_text(json.dumps({"seed": SEED, "rows": rows}, indent=1) + "\n")
