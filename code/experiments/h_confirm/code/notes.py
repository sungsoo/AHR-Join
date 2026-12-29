#!/usr/bin/env python3
"""Description only, after the verdicts of all plans (asked for by simulated reviews of round 38): small computations behind Supplementary Section S24.
(1) the exact probability that the delivered recall falls short with one cut, against simulation; (2) what happens if the user picks the cheapest cut over several sample sizes;
(3) our version of BARGAIN's betting test (variance from the running means) against the form of the public code (all past observations around the current mean).

    python notes.py --output DIR                                                    writes DIR/notes.json (about a minute)
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np
from scipy.stats import binom, hypergeom

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "z_confirm/code"))
import run_z_confirm as z  # noqa: E402

GOAL, ALPHA, SEED = .95, .05, 2203


def tolerated(n):
    c = -1
    while binom.cdf(c + 1, n, 1 - GOAL) <= ALPHA:
        c += 1
    return c


def current(v, m, alpha):
    """as run_z_confirm.bet, but the variance after i observations takes all of them around the mean after i observations"""
    n = len(v); i = np.arange(1, n + 1); s = np.cumsum(v); mu = (.5 + s) / (i + 1); var = (.25 + s - 2 * mu * s + i * mu ** 2) / (i + 1); prev = np.r_[.25, var[:-1]]
    lam = np.minimum(np.sqrt(2 * math.log(2 / alpha) / (n * prev)), .75 / m); return bool(np.cumsum(np.log1p(lam * (v - m))).max() >= math.log(1 / alpha))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args(); rng = np.random.default_rng(SEED); out = {"seed": SEED, "delivered": [], "sizes": [], "variance": []}
    if (a.output / "notes.json").exists():
        sys.exit("notes.json exists")
    for N, n in ((214, 100), (713, 100), (1463, 100), (3239, 100), (12000, 300)):
        q, c = math.floor((1 - GOAL) * N + 1e-9) + 1, tolerated(n); sel = got = 0; runs = 40000
        for _ in range(runs):
            s = np.sort(rng.choice(N, n, replace=False)); behind = N - 1 - s[n - 1 - c]                 # places 0 .. N-1; partners behind the cut
            sel += behind >= q; got += behind - c >= q
        out["delivered"].append({"partners": N, "sample": n, "runs": runs, "selected": sel / runs, "selected, formula": float(hypergeom.cdf(c, N, q, n)), "delivered": got / runs, "delivered, formula": float(hypergeom.cdf(c, N, q + c, n))})
    N, sizes, runs = 5000, range(100, 401, 10), 20000; q = math.floor((1 - GOAL) * N + 1e-9) + 1; c = {n: tolerated(n) for n in sizes}; first = pick = 0
    for _ in range(runs):
        o = rng.choice(N, max(sizes), replace=False); cut = [np.sort(o[:n])[n - 1 - c[n]] for n in sizes]; first += N - 1 - cut[0] >= q; pick += N - 1 - min(cut) >= q
    out["sizes"] = {"partners": N, "sizes": [min(sizes), max(sizes), len(sizes)], "runs": runs, "fixed": first / runs, "cheapest": pick / runs}
    for m in (60, 100, 200, 400, 700):
        same = 0; runs = 400; diff = []
        for _ in range(runs):
            pos = rng.integers(0, 10 ** 6, m); s, t = z.threshold(pos), z.threshold(pos, test=current); same += s == t; f = lambda t: 0 if t is None else int((pos > t).sum()); diff.append(f(t) - f(s))
        out["variance"].append({"partners sampled": m, "runs": runs, "same threshold": same / runs, "mean failures tolerated, public form minus ours": float(np.mean(diff))})
    a.output.mkdir(parents=True, exist_ok=True); (a.output / "notes.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
