#!/usr/bin/env python3
"""g_confirm (experiment 8): is a higher overall target as good as a target on the residual?

On the same calibration samples the operator runs with the residual target .95 (AHR-Join) and with the residual recall that overall
targets of .95, .97, .98 and .99 permit (Eq. 1 of the paper, all residual queries counted, as in the earlier plans). SUPG is applied to
the whole result with the overall target that equals a residual recall of .95, computed from the true numbers of partners, which no user
knows. Recall is delivered recall. Criteria: ../plan.toml, locked before the new seeds were run.

  --mode pilot    old seeds, no verdict
  --mode confirm  new seeds; refuses to run if the plan differs from its lock
"""
from __future__ import annotations

import argparse, hashlib, json, sys, time, tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "delivered"), str(HERE.parents[1] / "b_confirm/code")]
import run_delivered as d  # noqa: E402
from b_policies import COEF, NEVER, supg_count, supg_sample, verify_selected  # noqa: E402

rr, rn, GOAL, T0 = d.rr, d.rn, d.GOAL, d.T0
OVERALL, SUPG_REPS = (.95, .97, .98, .99), 50


def policies(w, dec, rng, n, reps):
    """one calibration sample per repetition, all targets judged on it"""
    has, goals = w.has, {"residual": GOAL} | {f"overall{g}": rr.slack_target(w.n_exact, w.n_res, g) for g in OVERALL}
    if n >= has.sum():
        return {"status": "exhaustive", "n": n, "goals": goals}
    rows = {k: [] for k in goals}
    for _ in range(reps):
        drawn = w.draw(rng, n); q = drawn[has[drawn]]; seen = np.zeros(w.n_res, bool); seen[drawn] = True; s = int(w.scan[seen].sum())
        for name, goal in goals.items():
            k = d.select(w.truth[q], w.rank[q], goal)
            if k is None:
                rows[name].append(None); continue
            hit, calls = w.at_k(T0, k); got = has & (hit | seen)
            rows[name].append((float(got[has].mean()), float(got[has & dec].mean()), s + int(calls[~seen].sum()) + w.ex_calls, k))
    out = {"n": n, "goals": goals, "partners": int(has.sum()), "exact": w.n_exact, "residual": w.n_res, "scan": int(w.scan.sum()) + w.ex_calls}
    for name, v in rows.items():
        ok = [r for r in v if r]
        out[name] = {"certified_rate": len(ok) / reps, "below": sum(r[0] < GOAL for r in ok) / reps, "no_limit": sum(r[3] == 0 for r in ok) / reps}
        out[name] |= dict(zip(("recall", "decidable", "calls"), map(float, np.mean([r[:3] for r in ok], 0)))) if ok else {}
    return out


def supg_whole(w, rng, n, reps):
    """SUPG on exact links (proxy 1) and residual pairs together; the target is converted with the true numbers of partners"""
    size = np.array([len(s) for s in w.scores]); q = np.repeat(np.arange(w.n_res), size); j = np.arange(len(q)) - np.repeat(np.cumsum(size) - size, size)
    first = np.where(w.has, w.rank, NEVER); lab = j == first[q]; m = int(w.has.sum()); target = (w.ex_ok + GOAL * m) / (w.ex_ok + m)
    ex = np.zeros(w.n_exact, bool); ex[:w.ex_ok] = True; full, ne = np.r_[ex, lab], w.n_exact
    proxies = {"score": np.concatenate(w.scores), "rank": 1 / (1.0 + j)}; order = {k: np.argsort(-np.r_[np.ones(ne), v], kind="stable") for k, v in proxies.items()}
    rows, own = {(p, v): [] for p in proxies for v in COEF}, []
    for _ in range(reps):
        drawn = w.draw(rng, n); seen = np.zeros(w.n_res, bool); seen[drawn] = True; x = drawn[w.has[drawn]]; s = int(w.scan[drawn].sum())
        k = d.select(w.truth[x], w.rank[x], GOAL)
        if k is not None:
            hit, calls = w.at_k(T0, k); own.append(((w.has & (hit | seen))[w.has].mean(), s + int(calls[~seen].sum()) + w.ex_calls))
        for p, v in proxies.items():
            o = order[p]; a = np.r_[np.ones(ne), v][o]; S, mass = supg_sample(a, s, rng); pick = o[S]; known = np.zeros(len(full), bool); known[pick] = True
            for name, coef in COEF.items():
                c = supg_count(a, full[pick], S, mass, coef, target, public=name == "official"); sel = np.zeros(len(full), bool); sel[o[:c]] = True
                got, ask, done = verify_selected(q, j, lab, first, w.n_res, sel[ne:], known[ne:])
                rows[p, name].append((got[w.has].mean(), int(known.sum()) + ask + int(w.conn[~done].sum()) + w.ex_calls))
    f = lambda v: {"recall": float(np.mean([x for x, _ in v])), "calls": float(np.mean([y for _, y in v])), "below": sum(x < GOAL for x, _ in v) / reps}
    return {"target": target, "ahr": f(own), **{f"{p}_{'formulas' if v == 'paper' else 'public'}": f(r) for (p, v), r in rows.items()}}


def report(w, dec, seed, sweep=False, caps=(), reps=rr.REPS):
    out = policies(w, dec, np.random.default_rng([seed, 21]), rr.rule(w.n_res), reps)
    if sweep and SUPG:            # A, B and all statements
        out["supg_whole"] = supg_whole(w, np.random.default_rng([seed, 22]), rr.rule(w.n_res), SUPG_REPS)
    return out


def natural(job):
    root, name, seed, reps = job; w = d.KWorkload(rn.profile(*rn.load(root, name)))
    return {"pair": name, **policies(w, np.ones(w.n_res, bool), np.random.default_rng([seed, 21]), rr.rule(w.n_res), reps)}


SUPG = True
rr.report = report          # at import, so that worker processes use it as well


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("pilot", "confirm"), required=True)
    ap.add_argument("--part", choices=("statements", "chemistry", "full", "natural"), required=True)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(); t0, h, plan = time.time(), None, None
    if a.output.exists():
        sys.exit("--output must not exist yet")
    if a.mode == "confirm":
        plan = tomllib.loads((HERE.parent / "plan.toml").read_text(encoding="utf-8"))
        h = hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if h != json.loads((HERE.parent / "plan.lock.json").read_text(encoding="utf-8"))["sha256"]:
            sys.exit("plan.toml differs from the lock")
    seeds = plan["seeds"]["values"] if plan else [17, 29, 43]
    reps, src, keys = (rr.REPS if plan else 60), str(a.data / "BindingDB_Kd.csv"), {}
    if a.part == "statements":
        fn, jobs = rr.statements, [(str(a.data), s, reps) for s in seeds]
    elif a.part == "chemistry":
        fn, jobs = rr.chemistry, [(src, s, x, reps) for s in seeds for x in "AB"]
    elif a.part == "natural":     # fixed records: one seed, many samples
        fn, jobs = natural, [(a.data, n, seeds[0], 2000 if plan else 200) for n in rn.PAIRS]
    else:
        fn, jobs = rr.chemistry, [(src, s, "all", reps) for s in seeds[:plan["seeds"]["full_first"] if plan else 1]]
        import pandas as pd
        u = sorted(set(pd.read_csv(src, usecols=["Drug"])["Drug"].astype(str)))
        with ProcessPoolExecutor(a.jobs) as ex:
            for part in ex.map(d.rw.key_chunk, [u[i::200] for i in range(200)]):
                keys |= part
    with ProcessPoolExecutor(a.jobs, initializer=d.rw.share_keys, initargs=(keys,)) as ex:
        rows = list(ex.map(fn, jobs))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"mode": a.mode, "plan_sha256": h, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                    "per_seed": rows}, indent=1)); print("saved", a.output, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
