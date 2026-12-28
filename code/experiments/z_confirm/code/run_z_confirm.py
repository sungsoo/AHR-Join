#!/usr/bin/env python3
"""z_confirm (experiment 15): is the failure on the hard records a property of the overall target, whatever the method, the score and the label budget? Protocol and criteria: ../plan.toml (locked).

    python run_z_confirm.py --profiles PROFILES --work WORK --output DIR

PROFILES is results/y_confirm/profiles.npz and WORK the folder of similarities that run_y_confirm.py --data writes. Refuses to run if the plan differs from its lock.
"""
from __future__ import annotations

import argparse, hashlib, json, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / f"{e}_confirm/code") for e in "yxvb"]
import run_y_confirm as y  # noqa: E402
from b_policies import COEF, supg_count  # noqa: E402

x, v = y.x, y.v
GOAL, ALPHA, REPS, LARGE, SEED = .95, .05, 200, 5_000_000, 1801
CASES, SCORES = y.CONFIRM, ("jaccard", "tfidf", "trigram", "neural", "learned", "perfect")


# ---------------------------------------------------------------- Proposition 3
def tolerated(m, goal=GOAL, alpha=ALPHA):
    """largest number of failures among m sampled partners with which the exact binomial test still certifies goal (-1: none)"""
    return int(binom.ppf(alpha, m, 1 - goal)) - (binom.cdf(binom.ppf(alpha, m, 1 - goal), m, 1 - goal) > alpha)


def hidden(m, N, T, goal=GOAL, alpha=ALPHA):
    """probability that the strictest accepted threshold finds less than goal of the N residual partners, m draws from all T partners"""
    c = tolerated(m, goal, alpha); return float(binom.cdf(c, m, (math.floor((1 - goal) * N + 1e-9) + 1) / T)) if c >= 0 else 0.


# ---------------------------------------------------------------- BARGAIN, recall target (public code, beta = 0)
def bet(z, m, alpha):
    """fixed-sample betting test of the public code: is the mean of z certified to be at least m?"""
    n = len(z); i = np.arange(1, n + 1); mu = (.5 + np.cumsum(z)) / (i + 1); var = (.25 + np.cumsum((z - mu) ** 2)) / (i + 1); prev = np.r_[.25, var[:-1]]
    return bool(np.cumsum(np.log1p(np.minimum(np.sqrt(2 * math.log(2 / alpha) / (n * prev)), .75 / m) * (z - m))).max() >= math.log(1 / alpha))


def threshold(pos, goal=GOAL, alpha=ALPHA, test=bet):
    """pos: places of the sampled partners in the order of falling scores, in the order drawn. Tries them from the loosest and stops at the first that is not certified. None: select every pair."""
    best = None
    for t in np.unique(pos)[::-1]:
        z = (pos <= t).astype(float)
        if z.mean() < goal or not test(z, goal, alpha):
            break
        best = int(t)
    return best


def exact(z, m, alpha):
    return len(z) - int(z.sum()) <= tolerated(len(z), m, alpha)


# ---------------------------------------------------------------- one case
def load(p, case, key, score, folder, rng):
    """the case, the similarity of its candidates and the label budget. A perfect score puts every partner before every other pair."""
    base = "jaccard" if score == "perfect" else score; c = x.Case(p, case, key, base, y.FLOOR.get(base, (0, .11))[1])
    if c.N <= 100:
        return c, None, 0
    sim = np.load(Path(folder) / f"{case}_{key}_{base}.npy"); b = []
    while len(b) < 50:
        d = c.draw(rng); b.append(int(c.scan[d[1]].sum())) if d else None
    if score == "perfect":
        start = np.cumsum(c.n0) - c.n0; sim = .5 * sim.astype(float); at = start[c.has] + c.rank[c.has]; sim[at] = .6 + .4 * rng.random(len(at))
    return c, sim, int(np.mean(b))


def block(job):
    p, case, key, score, i, folder = job; rng = np.random.default_rng([SEED, i]); c, sim, s1 = load(p, case, key, score, folder, rng)
    out = {"workload": case, "key": key, "score": score, "partners": c.N, "right": c.right, "pi": c.pi, "scan": int(c.scan.sum()) + c.key_calls}
    if sim is None:
        return out | {"status": "exhaustive"}
    first = "name"; q = {k: z for k, z in p.items() if k.startswith(f"{case}|{first}|")}; fixed = s1 if key == first else load(q, case, first, "jaccard" if score == "perfect" else score, folder, np.random.default_rng([SEED, 99, i]))[2]
    wrong = int((p[f"{case}|{key}|exact"] & ~p[f"{case}|{key}|right"]).sum()); reps = REPS if len(sim) <= LARGE else REPS // 5; rows = {}
    j = np.arange(int(c.n0.sum())) - np.repeat(np.cumsum(c.n0) - c.n0, c.n0)
    for goal, right, extra in (("overall", c.right, wrong), ("residual", 0, 0)):
        T = right + c.N
        for proxy, a in (("similarity", sim), ("rank", 1 / (1. + j))):
            if proxy == "rank" and score == "perfect":
                continue
            u = y.Whole(c.n0, c.rank, a, right, extra); L = len(u.a); place = np.sort(u.partner[c.has])               # places of the residual partners

            def note(name, m, pick, drawn):
                got, ask, labels, done = u.verify(m, pick); g = int(got[c.has].sum()); kept = int(np.searchsorted(place, m))
                rows.setdefault(name, []).append((g / c.N, ((min(m, right) if m <= u.ne else right) + g) / T, labels + ask + int(c.asked[~done].sum()) + c.key_calls, m == L, kept / c.N, drawn, hidden(drawn, c.N, T) if drawn else 0.))

            plans = [("own", s1), ("fixed", fixed), ("half", s1 // 2)] if proxy == "similarity" else [("own", s1)]
            for tag, s in plans:
                for _ in range(reps):
                    S = u.cdf.searchsorted(np.sort(rng.random(s)), side="right"); mass = (1 / L) / u.w[S]; pick = u.o[S]
                    for z, coef in COEF.items():
                        note(f"SUPG, {proxy}, {'formulas' if z == 'paper' else 'public code'}, {goal}, {tag}", supg_count(u.a, u.full[pick], S, mass, coef, GOAL, public=z == "official"), pick, 0)
            if proxy == "similarity":
                for tag, s in (("own", s1), ("triple", 3 * s1)):
                    for _ in range(reps):
                        S = np.sort(rng.integers(0, L, s)); pick = u.o[S]; pos = rng.permutation(S[u.full[pick]])
                        for name, test in (("BARGAIN", bet), ("exact test", exact)):
                            t = threshold(pos, test=test); note(f"{name}, {goal}, {tag}", L if t is None else t + 1, pick, len(pos))
    for name, r in rows.items():
        z = np.array(r, float); rows[name] = {"runs": len(z), "recall": z[:, 0].mean(), "p05": float(np.percentile(z[:, 0], 5)), "low": float((z[:, 0] < GOAL).mean()), "overall": z[:, 1].mean(), "overall_missed": float((z[:, 1] < GOAL).mean()), "calls": z[:, 2].mean(),
                                              "all_pairs": z[:, 3].mean(), "threshold_recall": z[:, 4].mean(), "threshold_low": float((z[:, 4] < GOAL).mean()), "sampled_partners": z[:, 5].mean(), "predicted_low": z[:, 6].mean()}
    return out | {"status": "sampled", "budget": s1, "first_key_budget": fixed, "pairs": len(sim), "rows": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--profiles", type=Path, required=True); ap.add_argument("--work", type=Path, required=True); ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--processes", type=int, default=4); a = ap.parse_args(); t0 = time.time(); h = hashlib.sha256((HERE.parent / "plan.toml").read_bytes()).hexdigest()
    if a.output.exists():
        sys.exit("--output must not exist yet")
    if h != json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]:
        sys.exit("plan.toml differs from the lock")
    a.output.mkdir(parents=True); p = dict(np.load(a.profiles)); jobs = [(c, k, s) for c in CASES for k in v.KEYS for s in SCORES]; jobs = [({n: z for n, z in p.items() if n.startswith(f"{c}|")}, c, k, s, i, a.work) for i, (c, k, s) in enumerate(jobs)]; rows = {}
    with ProcessPoolExecutor(a.processes) as ex:
        for i, r in enumerate(ex.map(block, jobs)):
            rows[i] = r; print(*jobs[i][1:4], r["status"], round(time.time() - t0), "s", flush=True)
    (a.output / "methods.json").write_text(json.dumps({"plan_sha256": h, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "rows": [rows[i] for i in sorted(rows)]}, indent=1)); print("saved", a.output, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
