#!/usr/bin/env python3
"""Descriptive: an oracle that errs, with the behaviour of the operator (answers bought in calibration are kept).

Each question is answered wrongly with probability e, independently. A query is closed by the first "yes". Unlike the
simulation of experiment 5, execution asks only about queries that calibration has not visited, and chemistry is covered.
The answers of the exact stage (confirmation of loose keys) are assumed to be right.

    python run_errors.py --data DIR --output FILE
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import run_delivered as d  # noqa: E402

rr, NEVER, RATES = d.rr, 10**9, (0.0, .001, .01, .05)


def errors(w, rng, e, n, reps):
    size = np.array([len(s) for s in w.scores]); rank = np.where(w.has, w.rank, NEVER)

    def ask():
        """rank of the first candidate that gets a "yes" (-1: none), and whether it is the partner"""
        wrong = rng.geometric(e, w.n_res) - 1 if e else np.full(w.n_res, NEVER)
        true = np.where(rng.random(w.n_res) >= e, rank, NEVER)
        first = np.minimum(np.where(wrong >= rank, wrong + 1, wrong), true)
        return np.where(first < size, first, -1), first == true
    rows = []
    for _ in range(reps):
        first, right = ask(); order = rng.permutation(w.n_res); yes = np.flatnonzero(first[order] >= 0)
        if len(yes) < n:
            rows.append(None); continue
        seen = order[:yes[n - 1] + 1]; s = seen[first[seen] >= 0]
        k = d.select(np.ones(n), first[s], d.GOAL)
        if k is None:
            rows.append(None); continue
        got, ok = ask(); out = (got >= 0) & ((got < k) if k else True)
        out[seen], ok[seen] = first[seen] >= 0, right[seen]           # calibration answers stay
        depth = np.where(first >= 0, first + 1, size); later = np.where(got >= 0, got + 1, size); later = np.minimum(later, k) if k else later
        calls = np.where(np.isin(np.arange(w.n_res), seen), depth, later).sum() + w.ex_calls
        hit = out & ok; rows.append((hit[w.has].mean(), (out & ~hit).sum() / out.sum(), k == 0, calls, k))
    v = [r for r in rows if r]
    return {"error": e, "certified_rate": len(v) / reps, "recall": float(np.mean([r[0] for r in v])) if v else None,
            "below": sum(r[0] < d.GOAL for r in v) / reps, "wrong_links": float(np.mean([r[1] for r in v])) if v else None,
            "no_limit": float(np.mean([r[2] for r in v])) if v else None, "calls": float(np.mean([r[3] for r in v])) if v else None,
            "limits": {str(k): sum(r[4] == k for r in v) for k in sorted({int(r[4]) for r in v})}}


def report(w, dec, seed, sweep, caps, reps):
    return {"mean_block": float(np.mean([len(s) for s in w.scores])), "rows": [errors(w, np.random.default_rng([seed, 8, i]), e, 100, reps) for i, e in enumerate(RATES)]}


rr.report = report          # at import, so that worker processes use it as well


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    src = str(a.data / "BindingDB_Kd.csv"); seeds = range(701, 709)
    with ProcessPoolExecutor(6) as ex:
        st = list(ex.map(rr.statements, [(str(a.data), s, 200) for s in seeds])); ch = list(ex.map(rr.chemistry, [(src, s, x, 200) for s in seeds for x in "AB"]))
    out = {"statements": [x["natural"] for x in st], **{x: [c[x] for c in ch if x in c] for x in "AB"}}
    a.output.write_text(json.dumps({"status": "descriptive, asked for in review", "n": 100, "reps": 200, "per_seed": out}, indent=1))
    for k, v in out.items():
        for i, e in enumerate(RATES):
            m = lambda q: float(np.mean([s["rows"][i][q] for s in v if s["rows"][i][q] is not None] or [np.nan])); print(k, e, round(v[0]["mean_block"], 1), *(round(m(q), 4) for q in ("certified_rate", "recall", "below", "wrong_links", "no_limit", "calls")))
