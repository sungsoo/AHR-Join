#!/usr/bin/env python3
"""Descriptive checks asked for in review: what the free choices of the alternatives change.

size    an overall target of .98 or .99 with larger calibration samples than Eq. (5) gives, relative to the calls of AHR-Join at the size of Eq. (5)
proxy   SUPG on the residual with the similarity as proxy score, for the label budgets of run_more.py (which uses the rank of a candidate)

    python run_choices.py --data DIR --pairs DIR --output FILE [--jobs 6]
    python run_choices.py --part scholar100 ...      (the comparison with SUPG on DBLP-Scholar with n = 100)
    python run_choices.py --part acm ...             (sample sizes on DBLP-ACM, the pair with a loss)
"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "b_confirm/code"), str(HERE.parent / "g_confirm/code")]
import run_delivered as d  # noqa: E402
import run_g_confirm as g  # noqa: E402
from b_policies import COEF, NEVER, supg_count, supg_sample, verify_selected  # noqa: E402

rr, rn = d.rr, d.rn
SIZES, BUDGETS = (300, 500, 800, 2000, 4000), (1 / 8, .25, .5, 1.0, 2.0, 4.0)
SEEDS = range(701, 709)


def proxy(w, seed, n, reps, only=None):
    """as run_more.supg(), but the pairs are ordered and sampled by similarity"""
    size = np.array([len(s) for s in w.scores]); q = np.repeat(np.arange(w.n_res), size); j = np.arange(len(q)) - np.repeat(np.cumsum(size) - size, size)
    first = np.where(w.has, w.rank, NEVER); lab = j == first[q]; score = np.concatenate(w.scores); o = np.argsort(-score, kind="stable"); a, out = score[o], {}
    for i, share in enumerate(BUDGETS):
        if only is not None and i != only:
            continue
        rng, rows, own = np.random.default_rng([*seed, 31, i]), {v: [] for v in COEF}, []
        for _ in range(reps):
            drawn = w.draw(rng, n); seen = np.zeros(w.n_res, bool); seen[drawn] = True; m = drawn[w.has[drawn]]; s = int(w.scan[drawn].sum())
            k = d.select(w.truth[m], w.rank[m], d.GOAL)
            if k is not None:
                hit, calls = w.at_k(d.T0, k); own.append(((w.has & (hit | seen))[w.has].mean(), s + int(calls[~seen].sum()) + w.ex_calls))
            S, mass = supg_sample(a, max(1, round(share * s)), rng); pick = o[S]; known = np.zeros(len(q), bool); known[pick] = True
            for v, coef in COEF.items():
                c = supg_count(a, lab[pick], S, mass, coef, d.GOAL, public=v == "official"); sel = np.zeros(len(q), bool); sel[o[:c]] = True
                got, ask, done = verify_selected(q, j, lab, first, w.n_res, sel, known)
                rows[v].append((got[w.has].mean(), int(known.sum()) + ask + int(w.conn[~done].sum()) + w.ex_calls))
        f = lambda v: {"recall": float(np.mean([x for x, _ in v])), "calls": float(np.mean([y for _, y in v])), "below": sum(x < d.GOAL for x, _ in v) / reps}
        out[str(share)] = {"ahr": f(own), "formulas": f(rows["paper"]), "public": f(rows["official"])}
    return out


def study(w, dec, seed, reps, supg_reps, piece=None):
    """piece: None for everything, "size", or the index of one label budget; every piece draws its own random numbers"""
    n, m = rr.rule(w.n_res), int(w.has.sum()); out = {"records": w.n_exact + w.n_res, "partners": m, "rule": n, "size": {}}
    for k in sorted({n, *(x for x in SIZES if n < x < .8 * m)}) if piece in (None, "size") else ():
        p = g.policies(w, dec, np.random.default_rng([*seed, 30, k]), k, reps); out["size"][str(k)] = {x: p[x] for x in ("residual", "overall0.95", "overall0.98", "overall0.99")}
    return out | {"proxy": {} if piece == "size" else proxy(w, seed, n, supg_reps, piece)}


def report(w, dec, seed, sweep=False, caps=(), reps=200):
    return study(w, dec, (seed,), reps, 50)


rr.report = report          # at import, so that worker processes use it as well


def run(job):
    kind, *rest = job
    if kind == "scholar100":          # as in the other SUPG tables, n = 100 on DBLP-Scholar
        root, i = rest; w = d.KWorkload(rn.profile(*rn.load(root, "DBLP-Scholar"))); return proxy(w, (901, 100), 100, 200, i)
    if kind == "acm":                 # sizes between Eq. (5) and all partners on the pair with a loss
        root, n = rest; w = d.KWorkload(rn.profile(*rn.load(root, "DBLP-ACM"))); p = g.policies(w, np.ones(w.n_res, bool), np.random.default_rng([901, 30, n]), n, 2000)
        return {str(n): {x: p[x] for x in ("residual", "overall0.95", "overall0.98", "overall0.99")}}
    if kind == "natural":
        root, name, piece = rest; w = d.KWorkload(rn.profile(*rn.load(root, name))); return {"pair": name, **study(w, np.ones(w.n_res, bool), (901,), 2000, 200, piece)}
    return rr.statements(tuple(rest)) if kind == "statements" else rr.chemistry(tuple(rest))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--pairs", type=Path, required=True); ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--part", choices=("main", "scholar100", "acm"), default="main"); ap.add_argument("--jobs", type=int, default=6); a = ap.parse_args(); t0, keys, rows = time.time(), {}, []; src = str(a.data / "BindingDB_Kd.csv")
    if a.output.exists():
        sys.exit("--output must not exist yet")
    if a.part == "scholar100":
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = {k: v for r in ex.map(run, [("scholar100", a.pairs, i) for i in range(len(BUDGETS))]) for k, v in r.items()}
        a.output.write_text(json.dumps({"status": "descriptive, asked for in review", "pair": "DBLP-Scholar", "n": 100, "proxy": rows}, indent=1)); sys.exit()
    if a.part == "acm":
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = {k: v for r in ex.map(run, [("acm", a.pairs, n) for n in (30, 60, 100, 125, 150, 175)]) for k, v in r.items()}
        a.output.write_text(json.dumps({"status": "descriptive, asked for in review", "pair": "DBLP-ACM", "size": rows}, indent=1)); sys.exit()
    import pandas as pd
    u = sorted(set(pd.read_csv(src, usecols=["Drug"])["Drug"].astype(str)))
    with ProcessPoolExecutor(a.jobs) as ex:
        for part in ex.map(d.rw.key_chunk, [u[i::200] for i in range(200)]):
            keys |= part
    # rr.chemistry replaces the loader for "all" and does not restore it: small workloads first, "all" in worker processes of its own
    small = [("natural", a.pairs, "DBLP-Scholar", i) for i in ("size", *range(len(BUDGETS)))] + [("natural", a.pairs, n, None) for n in rn.PAIRS if n != "DBLP-Scholar"] + [("statements", str(a.data), s, 200) for s in SEEDS] + [("chemistry", src, s, x, 200) for s in SEEDS for x in "AB"]
    for jobs in (small, [("chemistry", src, s, "all", 200) for s in SEEDS]):
        with ProcessPoolExecutor(a.jobs, initializer=d.rw.share_keys, initargs=(keys,)) as ex:
            rows += list(ex.map(run, jobs))
    ds = [r for r in rows if r.get("pair") == "DBLP-Scholar"]; rows = [r for r in rows if r not in ds] + [ds[0] | {"proxy": {k: v for r in ds for k, v in r["proxy"].items()}}]
    want = {"A": 3545, "B": 2400, "all": 42212}
    for r in rows:
        for x, n in want.items():
            assert x not in r or r[x]["records"] == n, (x, r[x]["records"])
    a.output.write_text(json.dumps({"status": "descriptive, asked for in review", "per_seed": rows}, indent=1)); print("saved", a.output, round(time.time() - t0), "s")
