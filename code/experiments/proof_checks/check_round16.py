#!/usr/bin/env python3
"""Three checks behind Section 3.4 (Supplement S8), asked for in review.

    python check_round16.py --output results/proof_checks/round16.json

1. condition    c <= n(1-gamma) - 1 for every gamma > 1/n and alpha <= 1/4 (proved in S8 from Greenberg and Mohri, 2014); searched here
2. bound        how often the printed lower bound exceeds the true recall of the selected limit: it is a test statistic, not a second guarantee
3. pattern      wrong certificates if n follows from the found/not-found pattern (the default rule), and if it wrongly looks at ranks
"""
import argparse, json, math
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom, hypergeom


def allowed(n, g, alpha=.05):
    """largest c with P[Bin(n, 1-g) <= c] <= alpha, or -1"""
    c = int(binom.ppf(alpha, n, 1 - g)) + 1
    while c >= 0 and binom.cdf(c, n, 1 - g) > alpha:
        c -= 1
    return c


def condition():
    bad = checked = 0
    for g in np.linspace(.5, .999, 100):
        for alpha in (.01, .05, .10, .20, .25):
            n = np.arange(2, 5001); n = n[g * n > 1]; c = binom.ppf(alpha, n, 1 - g); c -= binom.cdf(c, n, 1 - g) > alpha
            checked += len(n); bad += int((c > n * (1 - g) - 1 + 1e-9)[c >= 0].sum())
    return {"combinations": checked, "violations": bad}


def bound(rng, reps=400_000):
    """eight nested limits; the smallest limit that passes is selected and its bound is compared with its true recall"""
    rho, N, n, g = np.array([.9922, .9914, .9886, .9867, .9783, .9723, .9514, .9463]), 200_000, 520, .95; steps = np.round(np.r_[rho[-1], np.diff(rho[::-1]), 1 - rho[0]] * N).astype(int)
    x = rng.multivariate_hypergeometric(steps, n, size=reps); s = np.cumsum(x, 1)[:, :8][:, ::-1]; low = beta.ppf(.05, s, n - s + 1)
    k = np.minimum.accumulate(low >= g, 1).sum(1) - 1; ok = k >= 0; r = np.arange(reps)[ok]; true = (np.cumsum(steps)[:8][::-1] / N)[k[ok]]
    return {"n": n, "partners": N, "recalls": rho.tolist(), "samples": reps, "bound_above_recall": float((low[r, k[ok]] > true).sum() / reps), "wrong_certificate": float((true < g).sum() / reps)}


def pattern(rng, reps=20_000):
    """W residual queries, U with a partner; the only limit misses just over 5% of U"""
    out = []
    for W, U in ((5_000, 4_600), (40_000, 1_200), (9_000, 8_500)):
        miss = math.floor(.05 * U) + 1; label = np.r_[np.full(miss, 2), np.ones(U - miss, int), np.zeros(W - U, int)]; wrong = {"n = 100": 0, "pattern": 0, "looks at ranks": 0}; ns = []
        table = {}
        c = lambda n: table.setdefault(n, allowed(n, .95))
        for _ in range(reps):
            x = rng.permutation(label); pos = np.flatnonzero(x); m = pos[99] + 1; f = np.cumsum(x[pos] == 2); n = max(100, math.ceil(W * 99 / (m - 1) / 40)); ns.append(n)
            wrong["n = 100"] += f[99] <= c(100); wrong["pattern"] += f[n - 1] <= c(n)
            wrong["looks at ranks"] += any(f[k - 1] <= c(k) for k in range(100, 301, 20))        # stops as soon as the result pleases
        out.append({"residual": W, "partners": U, "recall": 1 - miss / U, "mean_n": float(np.mean(ns)), "samples": reps, **{k: v / reps for k, v in wrong.items()}, "exact_n100": float(hypergeom.cdf(c(100), U, miss, 100))})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    if a.output.exists():
        raise SystemExit("--output must not exist yet")
    rng = np.random.default_rng(16); out = {"condition": condition(), "bound": bound(rng), "pattern": pattern(rng)}
    a.output.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
