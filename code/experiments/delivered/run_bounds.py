#!/usr/bin/env python3
"""Why SUPG with the formulas of its paper falls short on the small residuals of Table S10 (descriptive).

Repeats the samples of run_more.py (three natural pairs; the statements, 8 seeds with 50 samples) and records the sign of the lower
bound on the remaining matches. The public code selects everything if this bound is zero or negative; our implementation of the
formulas sets a negative bound to zero, so shortfalls with a negative bound depend on that choice.

    python run_bounds.py --data PAIRS --statements DATA --output FILE
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import run_more as m  # noqa: E402

SIGNS = ("negative", "zero", "positive")
bounds, recalls, count, verify = [], [], m.supg_count, m.verify_selected


def spy_count(a, labels, S, mass, coef, target=0.95, public=False):
    if not public:
        order = np.argsort(S, kind="stable"); r, o = S[order], (labels * mass)[order]; cum = np.cumsum(o); s = len(S)
        i = min(int(np.searchsorted(cum, target * cum[-1] - 1e-12)), s - 1)
        rest = o * (r >= int(np.searchsorted(-a, -a[r[i]], side="right")))
        lb = rest.mean() - coef / np.sqrt(s) * rest.std(); bounds.append("negative" if lb < 0 else "zero" if lb == 0 else "positive")
    return count(a, labels, S, mass, coef, target, public)


def spy_verify(q, j, lab, first, n, sel, known):
    out = verify(q, j, lab, first, n, sel, known); recalls.append(out[0][first < m.NEVER].mean()); return out


m.supg_count, m.verify_selected = spy_count, spy_verify      # at import, so that worker processes use them as well


def signs(w, rng, n, reps):
    bounds.clear(); recalls.clear(); out = m.supg(w, rng, n, reps)
    low = [x < m.d.GOAL for x in recalls[list(m.COEF).index("paper")::len(m.COEF)]]
    assert len(low) == len(bounds) == reps and abs(sum(low) / reps - out["supg_rank"]["below"]) < 1e-12
    return {"samples": {k: bounds.count(k) for k in SIGNS}, "low": {k: int(sum(x and b == k for x, b in zip(low, bounds))) for k in SIGNS}}


m.rr.report = lambda w, dec, seed, *_: signs(w, np.random.default_rng([seed, 4]), m.rr.rule(w.n_res), 50)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--statements", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True); ap.add_argument("--jobs", type=int, default=4); a = ap.parse_args(); rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        runs = ex.map(m.rr.statements, [(str(a.statements), s, 50) for s in range(701, 709)])
        for name in ("DBLP-ACM", "Amazon-Google", "Abt-Buy"):
            left, right, partners = m.rn.load(a.data, name)
            rows.append({"pair": name, **signs(m.d.KWorkload(m.rn.profile(left, right, partners)), np.random.default_rng([901, 4]), 100, 200)})
        runs = list(runs)
    for part, name in (("natural", "Statements, all"), ("pi80", "1,000 statements")):
        rows.append({"pair": name, **{q: {k: sum(x[part][q][k] for x in runs) for k in SIGNS} for q in ("samples", "low")}})
    a.output.write_text(json.dumps({"per_seed": rows}, indent=1) + "\n"); print("\n".join(map(str, rows)))
