#!/usr/bin/env python3
"""Numerical checks behind Proposition 1 (sampling without replacement).

    python check_hypergeometric.py --output results/proof_checks/result.json

1. c <= n(1-gamma) - 1 for every n for which a certificate is possible.
2. Exact probability of a wrong certificate at the least favourable residual, for many population sizes.
3. Hypergeometric tail <= binomial tail for c <= n*bad/N - 1, on a grid.
"""
import argparse, json
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom, hypergeom

ALPHA = .05


def allowed(n, g):
    """largest number of failures whose Clopper-Pearson bound reaches g, or -1"""
    f = np.arange(0, n)
    ok = beta.ppf(ALPHA, n - f, f + 1) >= g
    return int(np.flatnonzero(ok).max()) if ok.any() else -1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    out = {"alpha": ALPHA, "condition": {}, "worst": {}, "tail": {}}
    for g in (.80, .90, .95, .99):
        n = np.arange(3, 20001)
        # largest c with P(Bin(n, 1-g) <= c) <= alpha: the same c as the bound, without a root search
        c = binom.ppf(ALPHA, n, 1 - g).astype(int)
        c = np.where(binom.cdf(c, n, 1 - g) <= ALPHA + 1e-12, c, c - 1)
        for k in (59, 100, 500, 1500):
            assert allowed(k, g) == c[k - 3], (k, g)
        pos = c >= 0
        out["condition"][str(g)] = {"n_checked": int(pos.sum()), "violations": int((c[pos] > n[pos] * (1 - g) - 1 + 1e-9).sum())}
    big = np.unique(np.geomspace(3000, 200000, 4000).astype(int))
    for n in (60, 100, 150, 200, 400):
        c = allowed(n, .95)
        N = np.concatenate([np.arange(n, 3001), big])
        bad = np.floor(.05 * N + 1e-9).astype(int) + 1     # smallest number of misses with recall below .95
        p = hypergeom.cdf(c, N, bad, n)
        out["worst"][str(n)] = {"c": c, "max_probability": float(p.max()), "at_population": int(N[p.argmax()])}
    rng = np.random.default_rng(0); bad_count = tested = 0
    for _ in range(4000):
        N = int(rng.integers(5, 5000)); n = int(rng.integers(1, N + 1)); b = int(rng.integers(1, N + 1))
        c = np.arange(0, int(np.floor(n * b / N - 1 + 1e-12)) + 1)
        if len(c):
            tested += len(c); bad_count += int((hypergeom.cdf(c, N, b, n) > binom.cdf(c, n, b / N) * (1 + 1e-9) + 1e-14).sum())
    out["tail"] = {"combinations": tested, "violations": bad_count}
    a.output.parent.mkdir(parents=True, exist_ok=True); a.output.write_text(json.dumps(out, indent=1)); print(json.dumps(out))


if __name__ == "__main__":
    main()
