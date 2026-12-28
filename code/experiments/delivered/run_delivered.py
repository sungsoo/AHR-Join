#!/usr/bin/env python3
"""Recall that the user receives, for the samples of plans 2, 5, 6 and 7 and of the tautomer split.

The runners of these experiments report rho_K, the share of residual partners that a limit K finds. The operator also
returns the partners that calibration has found (Algorithm 1). This script repeats the same seeds and the same samples
and adds delivered recall = |{found by the limit} or {found in calibration}| / |residual partners| for every policy.
It repeats rho_K as well; compare_delivered.py checks that it equals the stored results. Descriptive: the locked plans
judged rho_K, and their verdicts stay as they are.

    python run_delivered.py --part natural|k|statements|w_statements|chemistry|w_chemistry|tautomer --data DIR --output FILE
"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / f"{x}_confirm/code") for x in "rn"]
import run_r_confirm as rr  # noqa: E402
import run_n_confirm as rn  # noqa: E402
import run_k_confirm as rk  # noqa: E402
from run_r_confirm import GOAL, KWorkload, T0, rw, select, slack_target  # noqa: E402

GROUPS = ("all", "decidable", "undecidable")


def evaluate(w, dec, rng, n, reps=rr.REPS, caps=(), split=None):
    """Same draws as evaluate() of the runners; every policy is described by rho_K and by what it delivers."""
    goal, has, rows = slack_target(w.n_exact, w.n_res), w.has, {"ahr": [], "slack": []}
    split = split or ({"decidable": dec, "undecidable": ~dec} if dec is not None else {})
    masks = {"all": has} | {k: has & m for k, m in split.items()}
    if n >= has.sum():
        return {"status": "exhaustive", "_n": n, "_goal": goal}
    for _ in range(reps):
        drawn = w.draw(rng, n); q = drawn[has[drawn]]; seen = np.zeros(w.n_res, bool); seen[drawn] = True
        for name, target in (("ahr", GOAL), ("slack", goal)):
            k = select(w.truth[q], w.rank[q], target)
            if k is None:
                rows[name].append(None); continue
            hit, calls = w.at_k(T0, k); got = has & (hit | seen); r = {"calls": int(w.scan[seen].sum() + calls[~seen].sum()) + w.ex_calls}
            for g, m in masks.items():
                if m.any():
                    r |= {f"rho_{g}": float(hit[m].mean()), f"got_{g}": float(got[m].mean()), f"found_{g}": int(got[m].sum())}
            r["got_overall"] = float((w.ex_ok + got.sum()) / (w.ex_pos + w.pos)); r["rho_overall"] = float((w.ex_ok + hit.sum()) / (w.ex_pos + w.pos))
            rows[name].append(r)
    out = {"_n": n, "_goal": goal, "_partners": {g: int(m.sum()) for g, m in masks.items()}}
    for name, v in rows.items():
        ok = [r for r in v if r]
        out[name] = {"certified_rate": len(ok) / reps, "below_rho": sum(r["rho_all"] < GOAL for r in ok) / reps, "below_got": sum(r["got_all"] < GOAL for r in ok) / reps}
        out[name] |= {f: float(np.mean([r[f] for r in ok])) for f in (ok[0] if ok else ())}
    return out


rr.evaluate = evaluate
_measure = KWorkload.measure_k


def measure_k(self, t, k, drawn):
    m, seen = _measure(self, t, k, drawn), np.zeros(self.n_res, bool); seen[drawn] = True
    got = self.has & (self.at_k(t, k)[0] | seen)
    return m | dict(received_residual_recall=float(got[self.has].mean()), received_overall_recall=float((self.ex_ok + got.sum()) / (self.ex_pos + self.pos)),
                    received_below=float(got[self.has].mean() < .95), received_partners=int(got.sum()))


KWorkload.measure_k = measure_k


def natural(job):
    root, name = job; seed, reps = 901, 2000
    left, right, partners = rn.load(root, name); w = KWorkload(rn.profile(left, right, partners)); split = None
    if name == "DBLP-ACM":
        c = rn_count(left); m = np.array([c.get(right[i][1], 0) > 1 for i in w.res]); split = {"shared": m, "single": ~m}
    out = {"pair": name, "rule": evaluate(w, None, np.random.default_rng([seed, 1]), rr.rule(w.n_res), reps, split=split),
           "n100": evaluate(w, None, np.random.default_rng([seed, 2]), 100, reps, split=split)}
    if name == "DBLP-ACM":
        from describe_keys import KEYS
        out["keys"] = {}
        for i, (lab, key) in enumerate(KEYS.items()):
            L, R = ([(r[0], key(r), r[2]) for r in x] for x in (left, right)); v = KWorkload(rn.profile(L, R, partners))
            out["keys"][lab] = evaluate(v, None, np.random.default_rng([901, 3, i]), rr.rule(v.n_res), reps)
    return out


def rn_count(left):
    from collections import Counter
    return Counter(r[1] for r in left if r[1])


def tautomer(job):
    import run_w_confirm  # noqa: F401
    base = rr.c1.make_contract
    rr.c1.make_contract = lambda *a, **k: replace(base(*a, **k), tautomer_tier="verify_collisions")
    try:
        return rr.chemistry(job)
    finally:
        rr.c1.make_contract = base


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=("natural", "k", "statements", "w_statements", "chemistry", "full", "w_chemistry", "tautomer"))
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--jobs", type=int, default=6); a = ap.parse_args()
    import tomllib
    seeds = lambda x: tomllib.loads((HERE.parent / f"{x}_confirm/plan.toml").read_text(encoding="utf-8"))["seeds"]
    t0, src, keys = time.time(), str(a.data / "BindingDB_Kd.csv"), {}
    rs, ws = seeds("r"), seeds("w")
    fn, jobs = {"natural": lambda: (natural, [(a.data, n) for n in rn.PAIRS]),
                "k": lambda: (rk.run_seed, [(src, s, 200) for s in seeds("k")["values"]]),
                "statements": lambda: (rr.statements, [(str(a.data), s, 200) for s in rs["values"]]),
                "chemistry": lambda: (rr.chemistry, [(src, s, x, 200) for s in rs["values"] for x in "AB"]),
                "full": lambda: (rr.chemistry, [(src, s, "all", 200) for s in rs["values"][:rs["full_first"]]]),
                "w_statements": lambda: (rw.run_statements, [(str(a.data), s) for s in ws["values"]]),
                "w_chemistry": lambda: (rw.run_chemistry, [(src, s) for s in ws["values"][:ws["chemistry_first"]]]),
                "tautomer": lambda: (tautomer, [(src, s, "all", 200) for s in range(701, 709)])}[a.part]()
    if a.part in ("full", "w_chemistry", "tautomer"):
        import pandas as pd
        u = sorted(set(pd.read_csv(src, usecols=["Drug"])["Drug"].astype(str)))
        with ProcessPoolExecutor(a.jobs) as ex:
            for part in ex.map(rw.key_chunk, [u[i::200] for i in range(200)]):
                keys |= part
    with ProcessPoolExecutor(a.jobs, initializer=rw.share_keys, initargs=(keys,)) as ex:
        rows = list(ex.map(fn, jobs))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"part": a.part, "status": "descriptive, same seeds and samples as the locked runs", "per_seed": rows}, indent=1))
    print("saved", a.output, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
