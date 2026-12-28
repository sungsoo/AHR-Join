#!/usr/bin/env python3
"""Descriptive, after the verdicts of all plans: SUPG on the residual with the formulas of its paper. If the lower bound on the matches that remain is negative, the paper does not say what to do.
We set the bound to zero. The public code selects every pair, and it does so too if the bound is exactly zero, where the formulas are well defined. How many failures come from our choice, how many from the formulas? The three rules see the same samples; everything else follows the formulas.

    python negative_bounds.py --profiles PROFILES --work WORK --output FILE
"""
from __future__ import annotations

import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_z_confirm as z  # noqa: E402

SEED = 1906


def count(a, labels, S, m, coef, target=z.GOAL):
    """(pairs with a negative bound set to zero, with every pair selected if the bound is negative, with every pair selected if it is negative or zero, was it negative?, was it zero?)"""
    n, s = len(a), len(S); order = np.argsort(S, kind="stable"); r, o = S[order], (labels * m)[order]; cum = np.cumsum(o)
    if cum[-1] == 0:
        return n, n, n, False, False
    cut = lambda g: int(np.searchsorted(-a, -a[r[min(int(np.searchsorted(cum, g * cum[-1] - 1e-12)), s - 1)]], side="right"))
    left = r < cut(target); z1, z2 = o * left, o * ~left; ub = z1.mean() + coef / np.sqrt(s) * z1.std(); lb = z2.mean() - coef / np.sqrt(s) * z2.std(); k = cut(ub / (ub + max(lb, 0.)))
    return k, n if lb < 0 else k, n if lb <= 0 else k, bool(lb < 0), bool(lb == 0)


def block(job):
    p, case, key, score, i, folder = job; rng = np.random.default_rng([SEED, i]); c, sim, s = z.load(p, case, key, score, folder, rng); out = {"workload": case, "key": key, "score": score}
    if sim is None:
        return out | {"status": "exhaustive"}
    u = z.y.Whole(c.n0, c.rank, sim, 0, 0); L = len(u.a); reps = z.REPS if len(sim) <= z.LARGE else z.REPS // 5; rows = []
    for _ in range(reps):
        S = u.cdf.searchsorted(np.sort(rng.random(s)), side="right"); mass = (1 / L) / u.w[S]; pick = u.o[S]; lab = u.full[pick]; a, b, d, neg, nil = count(u.a, lab, S, mass, z.COEF["paper"]); assert a == z.supg_count(u.a, lab, S, mass, z.COEF["paper"], z.GOAL)
        rec = [float(u.verify(m, pick)[0][c.has].sum()) / c.N for m in (a, b, d)]; rows.append((*rec, neg, nil, a == L, b == L, d == L))
    r = np.array(rows, float); return out | {"status": "sampled", "runs": reps, "budget": s, "low_zero": float((r[:, 0] < z.GOAL).mean()), "low_all": float((r[:, 1] < z.GOAL).mean()), "low_all_or_zero": float((r[:, 2] < z.GOAL).mean()), "negative": r[:, 3].mean(), "exactly_zero": r[:, 4].mean(), "all_pairs_zero": r[:, 5].mean(), "all_pairs_all": r[:, 6].mean(), "all_pairs_all_or_zero": r[:, 7].mean()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--profiles", type=Path, required=True); ap.add_argument("--work", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--processes", type=int, default=4); a = ap.parse_args(); t = time.time()
    if a.output.exists():
        sys.exit("--output must not exist yet")
    p = dict(np.load(a.profiles)); jobs = [(c, k, s) for c in z.CASES for k in z.v.KEYS for s in z.SCORES if s != "perfect"]; jobs = [({n: q for n, q in p.items() if n.startswith(f"{c}|")}, c, k, s, i, a.work) for i, (c, k, s) in enumerate(jobs)]
    with ProcessPoolExecutor(a.processes) as ex:
        rows = list(ex.map(block, jobs))
    a.output.parent.mkdir(parents=True, exist_ok=True); a.output.write_text(json.dumps({"kind": "descriptive, after all plans", "seed": SEED, "rows": rows}, indent=1)); v = [r for r in rows if r["status"] == "sampled"]
    for r in v:
        print(r["workload"], r["key"], r["score"], r["runs"], *(round(r[k], 3) for k in ("low_zero", "low_all", "low_all_or_zero", "negative", "exactly_zero", "all_pairs_all_or_zero")))
    print("combinations", len(v), "unsafe with zero", sum(r["low_zero"] > .05 for r in v), "with every pair", sum(r["low_all"] > .05 for r in v), "also at zero", sum(r["low_all_or_zero"] > .05 for r in v), round(time.time() - t), "s")
