#!/usr/bin/env python3
"""x_confirm (experiment 13): when does an overall target put the records outside exact keys at risk? Protocol and criteria: ../plan.toml (locked).

    python run_x_confirm.py --profiles PROFILES --output DIR                          window, risk and SUPG from the stored ranks of experiment 12
    python run_x_confirm.py --profiles PROFILES --data PAIRS --work DIR --output DIR   also the two parts that need the source files (macOS for the embedding)

PROFILES is results/v_confirm/profiles.npz. Refuses to run if the plan differs from its lock.
"""
from __future__ import annotations

import argparse, hashlib, json, math, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import beta, hypergeom

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "v_confirm/code"), str(HERE.parents[1] / "b_confirm/code")]
import run_v_confirm as v  # noqa: E402
from b_policies import COEF, NEVER, supg_count, supg_sample, verify_selected  # noqa: E402

GOALS, REPS, SUPG_REPS, SEED, SUPG_GOAL = (.90, .97), 2000, 500, 1601, .95
SUPG_CASES = (("DBLP-ACM", "name", "jaccard"), ("DBLP-ACM", "name", "trigram"), ("Amazon-Google", "rare", "trigram"), ("Amazon-Google", "rare", "learned"),
              ("DBLP-Scholar, second half", "rare", "jaccard"), ("DBLP-Scholar, second half", "rare", "trigram"), ("Abt-Buy", "rare", "trigram"), ("Abt-Buy", "rare", "learned"))
LOW_FLOOR = .01, .011


class Case:
    """one source pair with one key and one score, from the stored ranks"""

    def __init__(self, p, case, key, score, theta=None):
        g = lambda f: p[f"{case}|{key}|{f}"]; q = lambda f: p[f"{case}|{key}|{score}|{f}"]
        ex = g("exact"); res = ~ex; self.asked, self.rank, self.n0, n1 = g("asked")[res], q("rank")[res], q("n0")[res], q("n1")[res]
        truth = np.nan_to_num(q("truth")[res], nan=-1.); self.has = self.rank >= 0; alive = self.has & (truth >= (v.THETA if theta is None else theta))
        self.W, self.N, self.right = int(res.sum()), int(self.has.sum()), int((ex & g("right")).sum()); self.key_calls = int(g("asked")[ex].sum())
        self.below = int((g("positive") & res).sum()) - self.N
        self.scan = self.asked + np.where(self.has, self.rank + 1, self.n0); self.hit = {k: alive & v.in_top(self.rank, k) for k in v.LADDER}
        self.calls = {k: self.asked + np.where(self.hit[k], self.rank + 1, n1 if k == 0 else np.minimum(k, n1)) for k in v.LADDER}
        self.rho = {k: float(self.hit[k].sum() / self.N) for k in v.LADDER}; self.pi = self.right / (self.right + self.N)

    def window(self, goal):
        """the residual recall that an overall target asks for, and the limits whose recall lies between it and the target"""
        slack = max(0., (goal - self.pi) / (1 - self.pi)); short = [k for k in v.LADDER if self.rho[k] < goal]
        return {"goal": goal, "slack": slack, "largest_short_limit": short[0] if short else None, "its_recall": self.rho[short[0]] if short else None, "in_window": [k for k in short if self.rho[k] >= slack]}

    def draw(self, rng):
        order = rng.permutation(self.W); seen = np.cumsum(self.has[order]); m = int(np.searchsorted(seen, 100)) + 1; n = max(100, math.ceil(self.W * 99 / (m - 1) / 40))
        return None if n >= self.N else (n, order[:int(np.searchsorted(seen, n)) + 1])


def table(cache, n, conf):
    return cache.setdefault((n, conf), v.cp_table(n, conf))


def risk(job):
    """simulated against predicted share of samples whose certified limit falls short, for both targets"""
    p, case, key, score, theta, i, goals = job; c = Case(p, case, key, score, theta); out = {"workload": case, "key": key, "score": score, "partners": c.N, "below_z0": c.below, "right": c.right, "pi": c.pi, "rho": {str(k): r for k, r in c.rho.items()},
          "scan": int(c.scan.sum()) + c.key_calls, "windows": [c.window(g) for g in goals], "status": "exhaustive" if c.N <= 100 else "sampled", "policies": []}
    if c.N <= 100:
        return out
    cache = {}
    for a, goal in enumerate(goals):
        rng = np.random.default_rng([SEED, i, a]); w = out["windows"][a]; ko = w["largest_short_limit"]; bad = c.N - int(c.hit[ko].sum()) if ko is not None else 0
        rows, skipped = {"residual": [], "overall": []}, 0; memo = {}
        for _ in range(REPS):
            d = c.draw(rng)
            if d is None:
                skipped += 1; continue
            n, drawn = d; s = drawn[c.has[drawn]]; vis = np.zeros(c.W, bool); vis[drawn] = True; ok = {k: c.hit[k][s] for k in v.LADDER}; M = len(drawn)
            up = min(c.W, c.W * beta.ppf(.975, n, M - n + 1)) if M > n else c.W
            for name, target, conf in (("residual", goal, .95), ("overall", max(0., goal - (1 - goal) * c.right / up), .975)):
                t = table(cache, n, conf); need = int(np.argmax(t >= target)) if (t >= target).any() else n + 1
                if ko is None:
                    pred = 0.
                elif (n, need) in memo:
                    pred = memo[n, need]
                else:
                    pred = memo[n, need] = float(hypergeom.cdf(n - need, c.N, bad, n)) if need <= n else 0.
                k = v.select(ok, target, t)
                rows[name].append((pred, 0., 0., np.nan, np.nan, np.nan) if k is None else
                                  (pred, float(c.rho[k] < goal), float((c.has & (c.hit[k] | vis)).sum() / c.N < goal), (c.has & (c.hit[k] | vis)).sum() / c.N, c.scan[vis].sum() + c.calls[k][~vis].sum() + c.key_calls, float((c.right + c.hit[k].sum()) / (c.right + c.N) < goal)))
        for name, r in rows.items():
            x = np.array(r, float).reshape(-1, 6); m = lambda j: float(np.nanmean(x[:, j])) if len(x) and not np.isnan(x[:, j]).all() else None
            out["policies"].append({"goal": goal, "policy": name, "samples": len(x), "exhaustive": skipped, "predicted_short": float(x[:, 0].mean()) if len(x) else None, "simulated_short": float(x[:, 1].mean()) if len(x) else None,
                                    "low": float(x[:, 2].mean()) if len(x) else None, "certified": float((~np.isnan(x[:, 3])).mean()) if len(x) else None, "recall": m(3), "calls": m(4), "overall_missed": m(5)})
    return out


def supg_whole(size, rank, right, extra, proxies, draws, rng, key_calls, asked):
    """SUPG with an overall target of .95 on all pairs: exact links (proxy 1) and candidates of the residual. Label budget: the calibration calls of AHR-Join on the same sample."""
    W = len(size); q = np.repeat(np.arange(W), size); j = np.arange(len(q)) - np.repeat(np.cumsum(size) - size, size); has = rank >= 0; first = np.where(has, rank, NEVER); lab = j == first[q]; N = int(has.sum())
    ex = np.zeros(right + extra, bool); ex[:right] = True; full = np.r_[ex, lab]; ne = len(ex); out = {}
    for name, f in proxies.items():
        a = np.r_[np.ones(ne), f(j)]; o = np.argsort(-a, kind="stable"); a = a[o]; rows = {x: [] for x in COEF}
        for s in draws:
            S, mass = supg_sample(a, s, rng); pick = o[S]; known = np.zeros(len(full), bool); known[pick] = True
            for x, coef in COEF.items():
                n = supg_count(a, full[pick], S, mass, coef, SUPG_GOAL, public=x == "official"); sel = np.zeros(len(full), bool); sel[o[:n]] = True
                got, ask, done = verify_selected(q, j, lab, first, W, sel[ne:], known[ne:]); r = got[has].mean()
                rows[x].append((r, (sel[:right].sum() + got[has].sum()) / (right + N), int(known[ne:].sum()) + ask + int(asked[~done].sum()) + key_calls, n == len(a)))
        for x, r in rows.items():
            z = np.array(r, float); out[f"{name}, {'formulas' if x == 'paper' else 'public code'}"] = {"recall": z[:, 0].mean(), "low": float((z[:, 0] < SUPG_GOAL).mean()), "overall": z[:, 1].mean(), "overall_missed": float((z[:, 1] < SUPG_GOAL).mean()), "calls": z[:, 2].mean(), "all_pairs": z[:, 3].mean()}
    return out


def supg(job):
    p, case, key, score, i = job; c = Case(p, case, key, score); rng = np.random.default_rng([SEED, 50, i]); wrong = int((p[f"{case}|{key}|exact"] & ~p[f"{case}|{key}|right"]).sum()); draws = []
    while len(draws) < SUPG_REPS:
        d = c.draw(rng)
        if d:
            draws.append(int(c.scan[d[1]].sum()))
    return {"workload": case, "key": key, "score": score, "partners": c.N, "scan": int(c.scan.sum()) + c.key_calls, **supg_whole(c.n0, c.rank, c.right, wrong, {"rank": lambda j: 1 / (1. + j)}, draws, rng, c.key_calls, c.asked)}


def low_profile(job):
    v.Z0, v.THETA = LOW_FLOOR; v.SCORES = ("learned",); return v.profile(job)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--data", type=Path); ap.add_argument("--work", type=Path)
    ap.add_argument("--explore", action="store_true", help="only the target .95, whose results are known; no lock needed"); a = ap.parse_args(); t0 = time.time()
    h = hashlib.sha256((HERE.parent / "plan.toml").read_bytes()).hexdigest() if not a.explore else None
    if a.output.exists():
        sys.exit("--output must not exist yet")
    if h and h != json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]:
        sys.exit("plan.toml differs from the lock")
    p = dict(np.load(a.profiles)); goals = (.95,) if a.explore else (*GOALS, .95); jobs = [(c, k, s) for c in v.CASES for k in v.KEYS for s in v.SCORES]; part = lambda c, k, src: {x: y for x, y in src.items() if x.startswith(f"{c}|{k}|")}
    a.output.mkdir(parents=True); meta = {"plan_sha256": h, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "samples": REPS}; save = lambda name, x: (a.output / name).write_text(json.dumps(meta | x, indent=1))
    with ProcessPoolExecutor(8) as ex:
        r = [ex.submit(risk, (part(c, k, p), c, k, s, None, i, goals)) for i, (c, k, s) in enumerate(jobs)]
        u = [] if a.explore else [ex.submit(supg, (part(c, k, p), c, k, s, i)) for i, (c, k, s) in enumerate(SUPG_CASES)]
        save("risk.json", {"rows": [x.result() for x in r]}); print("risk", round(time.time() - t0), "s", flush=True)
        if u:
            save("supg.json", {"goal": SUPG_GOAL, "samples": SUPG_REPS, "rows": [x.result() for x in u]}); print("supg", round(time.time() - t0), "s", flush=True)
    if a.data and not a.explore:
        a.work.mkdir(parents=True, exist_ok=True); program = a.work / "embed"; subprocess.run(["swiftc", "-O", str(HERE.parents[1] / "v_confirm/code/embed.swift"), "-o", str(program)], check=True, stderr=subprocess.DEVNULL); vecs = {}
        for c in (*v.CASES, "DBLP-Scholar, first half"):
            *_, tl, tr = v.load(a.data, c); tag = c.replace(" ", "").replace(",", "_"); vecs[c] = v.embed(program, tl, a.work / f"{tag}_L"), v.embed(program, tr, a.work / f"{tag}_R")
        print("embedded", round(time.time() - t0), "s", flush=True)
        with ProcessPoolExecutor(4) as ex:
            low = {k: y for z in ex.map(low_profile, [(a.data, c, {x: vecs[x] for x in (c, v.TEACHER[c])}) for c in v.CASES]) for k, y in z.items()}
            np.savez_compressed(a.output / "low_floor.npz", **low)
            save("low_floor.json", {"floor": LOW_FLOOR, "rows": list(ex.map(risk, [(part(c, k, low), c, k, "learned", LOW_FLOOR[1], 100 + i, (.95,)) for i, (c, k) in enumerate((c, k) for c in v.CASES for k in v.KEYS)]))})
    print("saved", a.output, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
