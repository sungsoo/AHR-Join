#!/usr/bin/env python3
"""After the verdicts of experiment 22, descriptive. What does it cost in selected pairs that rankings take turns (Proposition 5)?

    python turns.py --work ../../../../results/e_confirm --output turns.json

For every task and both floors, 2,000 samples (seed 2705). With one sample of the partners that any ranking holds:
common:          pairs that one cut through the common order selects
one suffices:    share of the runs in which some ranking alone meets the contract for all these partners, that is, has a prefix that leaves out at most c of the sampled ones
ratio:           the common cut against the shortest such prefix, at most k by Proposition 5 (b); mean and largest
own cut:         pairs that one cut through a single ranking selects when the contract covers only the partners of this ranking (own samples); no factor bounds the common cut against it
whole_list.json holds an older figure ("largest ratio of selected pairs, interleaved to best list"): pairs needed for equally MANY partners at five marks. It is no ratio of cuts and the paper does not use it.
"""
import argparse, json, math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import run_e_confirm as e
import whole_list as w

SEED, REPS = 2705, 2000


def first(who, hit, place, W):
    """for every query the place of its first partner in an order, infinity if the order holds none"""
    out = np.full(W, np.inf); k = hit & (place >= 0); np.minimum.at(out, who[k], place[k].astype(float)); return out


def draw(at, W, rng):
    """visit queries at random until n partners are found, n by the rule of the engine; None if there are fewer"""
    has = np.isfinite(at); N = int(has.sum()); o = rng.permutation(W); seen = np.cumsum(has[o]); n = max(100, math.ceil(W * 99 / int(np.searchsorted(seen, 100)) / 40)) if N >= 100 else N
    if n >= N:
        return None
    s = o[:int(np.searchsorted(seen, n)) + 1]; return s[has[s]], n


def reach(at, sample, n):
    """pairs of the shortest prefix that leaves out at most c of the n sampled partners (places start at 0)"""
    return -e.q.cut(np.sort(-at[sample])[::-1], n) + 1


def job(z):
    work, i, reps = z; pair, key = list(e.TASKS)[i]; Z = np.load(work / f"{pair}_{key}.npz"); d = {k: Z[k] if Z[k].ndim else Z[k].item() for k in Z.files}; W = d["W"]; out = {}; names = [s for s in ("title", "fields") if s in d]
    for t in (.4, .5):
        ways = [("learned", None)] + [(s, t) for s in names]; rng = np.random.default_rng([SEED, i, int(10 * t)]); u = w.Together(d, ways); who = d["query"][u.inside]; order = np.argsort(u.turn); common = np.empty(len(order), int); common[order] = np.arange(len(order)); k = len(ways)
        all_, one = first(who, u.hit, common, W), [first(who, u.hit, l, W) for l in u.lists]; pairs, ratio, exhaustive = [], [], 0
        for _ in range(reps):
            x = draw(all_, W, rng)
            if x is None:
                exhaustive += 1; continue
            m = reach(all_, *x); a = min(reach(l, *x) for l in one); pairs.append(m); ratio.append(m / a if np.isfinite(a) else np.nan)
        r = np.array(ratio); ok = np.isfinite(r); assert not ok.any() or r[ok].max() <= k; own = {}
        for name, l in zip(("two scores", *names), one):
            v = [reach(l, *x) for x in (draw(l, W, rng) for _ in range(reps)) if x]; own[name] = {"partners": int(np.isfinite(l).sum()), "pairs": float(np.mean(v)) if v else None}
        out[str(t)] = {"rankings": k, "partners": int(np.isfinite(all_).sum()), "runs with a cut": len(pairs), "common": float(np.mean(pairs)) if pairs else None, "one suffices": float(ok.mean()) if len(ok) else None, "ratio, mean": float(r[ok].mean()) if ok.any() else None, "ratio, largest": float(r[ok].max()) if ok.any() else None, "own cut": own}
    return {"pair": pair, "key": key, "residual queries": W, "floors": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--work", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--reps", type=int, default=REPS); a = ap.parse_args()
    with ProcessPoolExecutor(3) as ex:
        rows = list(ex.map(job, [(a.work, i, a.reps) for i in range(len(e.TASKS))]))
    a.output.write_text(json.dumps({"note": __doc__, "runs": a.reps, "rows": rows}, indent=1) + "\n")
    for r in rows:
        for t, x in r["floors"].items():
            print(r["pair"], r["key"], t, "k", x["rankings"], "common", x["common"] and round(x["common"]), "suffices", x["one suffices"], "ratio", x["ratio, mean"], x["ratio, largest"], "| own", {n: (o["partners"], o["pairs"] and round(o["pairs"]), o["pairs"] and round(x["common"] / o["pairs"], 2)) for n, o in x["own cut"].items()}, "of", x["partners"])
