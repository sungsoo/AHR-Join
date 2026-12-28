#!/usr/bin/env python3
"""r_confirm: second-round experiment. Criteria are in ../plan.toml (locked before the new seeds were run).

A residual query is *decidable* if the two records single out its partner.
  statements: exactly one left statement of the relation contains all remaining tokens of the query
  chemistry:  no other left record of the target has the same structure after salts, charges, tautomer form and
              stereochemistry are removed (the partner's tautomer key is unique in the block)

  --mode pilot    old seeds, prints a summary (no verdict)
  --mode confirm  new seeds; refuses to run if the plan differs from its lock
"""
from __future__ import annotations

import argparse, hashlib, json, math, sys, time, tomllib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "w_confirm/code"))
import run_w_confirm as rw  # noqa: E402  (sets the remaining paths)
from confirm_policies import cp_table, slack_target  # noqa: E402
from k_policies import LADDER, T0, in_top  # noqa: E402
from run_k_confirm import KWorkload  # noqa: E402

c1, GOAL, REPS = rw.c1, 0.95, 200
SWEEP, CAPS = (60, 100, 200, 400, 800), (20, 10, 5, 3)


def rule(n_res):
    """Calibration size: 100 sampled partners, or one per 40 residual queries if that is more. Fixed before sampling."""
    return max(100, math.ceil(n_res / 40))


def select(truth, rank, target, cap=0):
    """Largest-first test of the limits; with a cap the unlimited and larger limits are not offered."""
    ok, kept = np.asarray(truth) >= T0, None
    table = cp_table(len(ok), .95)
    for k in LADDER:
        if cap and (k == 0 or k > cap):
            continue
        if table[int((ok & in_top(rank, k)).sum())] < target:
            break
        kept = k
    return kept


def describe(rows, refused_calls):
    """rows: one dict per calibration sample, or None for a refusal."""
    ok = [r for r in rows if r]
    mean = lambda v: float(np.mean(v)) if len(v) else None
    pick = lambda rs: {f: mean([r[f] for r in rs if r[f] is not None]) for f in
                       ("all", "decidable", "undecidable", "overall", "cost", "calibration", "execution")}
    return {"certified_rate": len(ok) / len(rows), "below": sum(r["all"] < GOAL for r in ok) / len(rows),
            "limits": {str(k): v for k, v in sorted(Counter(r["k"] for r in ok).items())}, **pick(ok),
            "unlimited": pick([r for r in ok if r["k"] == 0]), "finite": pick([r for r in ok if r["k"]]),
            "refused_calls": mean(refused_calls)}


def evaluate(w, dec, rng, n, reps=REPS, caps=()):
    goal, has = slack_target(w.n_exact, w.n_res), w.has
    d_, cache, rows, ref = dec[has], {}, defaultdict(list), defaultdict(list)

    def outcome(k, drawn):
        if k not in cache:
            h = w.at_k(T0, k)[0][has]
            cache[k] = (float(h.mean()), float(h[d_].mean()), float(h[~d_].mean()) if (~d_).any() else None)
        m = w.measure_k(T0, k, drawn)
        return dict(k=k, all=cache[k][0], decidable=cache[k][1], undecidable=cache[k][2], overall=float(m["overall_final_recall"]),
                    cost=m["cost_ratio"], calibration=m["calibration_calls"], execution=m["execution_calls"])

    for _ in range(reps):
        drawn = w.draw(rng, n); q = drawn[has[drawn]]; s, r = w.truth[q], w.rank[q]
        for name, target, cap in (("ahr", GOAL, 0), ("slack", goal, 0), *((f"cap{c}", GOAL, c) for c in caps)):
            k = select(s, r, target, cap)
            rows[name].append(None if k is None else outcome(k, drawn))
            if k is None:
                ref[name].append(int(w.scan[drawn].sum()) + w.ex_calls)
    out = {k: describe(v, ref[k]) for k, v in rows.items()}
    out["_n"], out["_goal"] = n, goal
    return out


def facts(w, dec):
    has, rk = w.has, w.rank[w.has]; d_ = dec[has]
    f = lambda m, k: float((rk[m] < k).mean()) if m.any() else None
    fixed = {str(k): dict(zip(("recall", "calls"), (float(w.at_k(T0, k)[0][has].mean()), int(w.at_k(T0, k)[1].sum()) + w.ex_calls)))
             for k in LADDER}
    return dict(exact=w.n_exact, wrong_exact=w.n_exact - w.ex_ok, exact_calls=w.ex_calls, residual=w.n_res, partners=int(has.sum()),
                undecidable_share=float(1 - d_.mean()), decidable_top1=f(d_, 1), decidable_top3=f(d_, 3), undecidable_top1=f(~d_, 1),
                full_calls=w.full_calls, survival=float((w.tr >= T0)[has].mean()), fixed=fixed)


def report(w, dec, seed, sweep, caps, reps=REPS):
    m = int(w.has.sum())
    out = {"facts": facts(w, dec), "n100": evaluate(w, dec, np.random.default_rng([seed, 1]), 100, reps, caps),
           "rule": evaluate(w, dec, np.random.default_rng([seed, 2]), rule(w.n_res), reps)}
    if sweep:
        out["sweep"] = {str(n): evaluate(w, dec, np.random.default_rng([seed, 3, n]), n, reps) for n in SWEEP if n < .8 * m}
    return out


# ---------------------------------------------------------------- workloads
def statements(job):
    folder, seed, reps = job
    t0 = time.time()
    left, right = rw.perturb(rw.load_statements(folder), seed)
    p = rw.profile(left, right)
    inv, main, full = defaultdict(set), Counter(), Counter()
    for i, s, r, o, q in left:
        t = rw.tokens(s, o, q, True); main[s, r, o] += 1; full[r, frozenset(t)] += 1
        for x in t:
            inv[r, x].add(i)
    fit = np.array([1 if e else len(set.intersection(*[inv.get((x[2], y), set()) for y in rw.tokens(x[1], x[3], x[4], True)]))
                    for x, e in zip(right, p["exact"])])
    by_main = sum(bool(e) and full[x[2], frozenset(rw.tokens(x[1], x[3], x[4], True))] != 1 for x, e in zip(right, p["exact"]))
    p["dec"] = fit == 1
    w = KWorkload(p); out = {"seed": seed, "main_key_links": int(by_main)}
    out["natural"] = report(w, p["dec"][w.res], seed, True, CAPS, reps)
    for lab, n in (("pi80", 4000), ("pi90", 9000)):
        q = rw.subset(p, np.random.default_rng([seed, 9]), n, 820, 180); v = KWorkload(q)
        out[lab] = report(v, q["dec"][v.res], seed, False, (), reps)
    return out | {"seconds": round(time.time() - t0, 1)}


def chemistry(job):
    data, seed, which, reps = job
    from rdkit import RDLogger
    from run_bindingdb_ahr_join import load_benchmark
    from txagentrag.join.canonicalize import MoleculeCanonicalizer
    RDLogger.DisableLog("rdApp.*")
    if which == "all":
        c1.load_rows = lambda d, _w, s: load_benchmark(Path(d), top_targets=10**6, per_target=10**6, seed=s)
    t0 = time.time(); p, left, right = c1.profile(data, which, seed)
    can, key = MoleculeCanonicalizer(), {}

    def tk(l):
        a = l.representation
        if a not in key:
            key[a] = can.tautomer_key(a)
        return l.qualifiers["target"], key[a]
    same, own = Counter(map(tk, left)), {l.truth_key: l for l in left}
    assert [r.truth_key in own for r in right] == list(p["positive"])
    dec = np.array([r.truth_key in own and same[tk(own[r.truth_key])] == 1 for r in right])
    w = KWorkload(p); out = report(w, dec[w.res], seed, which != "all", CAPS if which != "all" else (), reps)
    fam = np.array([r.payload["family"] for r in right])[w.res]
    lim = {str(k): w.at_k(T0, k)[0] for k in (0, 10, 3)}
    out["families"] = {f: dict(partners=int((m := w.has & (fam == f)).sum()), undecidable=int((m & ~dec[w.res]).sum()),
                               **{f"top{k}": float(h[m].mean()) for k, h in lim.items()}) for f in sorted(set(fam[w.has]))}
    return {"seed": seed, which: out, "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("pilot", "confirm"), required=True)
    ap.add_argument("--part", choices=("statements", "chemistry", "full"), required=True)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    if a.output.exists():
        sys.exit("--output must not exist yet")
    plan = tomllib.loads((HERE.parent / "plan.toml").read_text(encoding="utf-8")) if a.mode == "confirm" else None
    if plan:
        h = hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if h != json.loads((HERE.parent / "plan.lock.json").read_text(encoding="utf-8"))["sha256"]:
            sys.exit("plan.toml differs from the lock")
    seeds = plan["seeds"]["values"] if plan else [17, 29, 43]
    reps, src = (REPS if plan else 60), str(a.data / "BindingDB_Kd.csv")
    if a.part == "statements":
        fn, jobs = statements, [(str(a.data), s, reps) for s in seeds]
    elif a.part == "chemistry":
        fn, jobs = chemistry, [(src, s, x, reps) for s in seeds for x in "AB"]
    else:
        fn, jobs = chemistry, [(src, s, "all", reps) for s in (seeds[:plan["seeds"]["full_first"]] if plan else [])]
    keys = {}
    if a.part == "full":
        import pandas as pd
        u = sorted(set(pd.read_csv(src, usecols=["Drug"])["Drug"].astype(str)))
        with ProcessPoolExecutor(a.jobs) as ex:
            for part in ex.map(rw.key_chunk, [u[i::200] for i in range(200)]):
                keys |= part
    with ProcessPoolExecutor(a.jobs, initializer=rw.share_keys, initargs=(keys,)) as ex:
        rows = list(ex.map(fn, jobs))
    code = hashlib.sha256((HERE / "run_r_confirm.py").read_bytes()).hexdigest()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"mode": a.mode, "runner_sha256": code, "shared_code_sha256": rw.code_hash(),
                                    "plan_sha256": h if plan else None, "per_seed": rows}, indent=1), encoding="utf-8")
    print("saved", a.output)


if __name__ == "__main__":
    main()
