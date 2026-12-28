#!/usr/bin/env python3
"""Description only, after the verdicts of experiment 16: one cut and the list of limits with an oracle that errs, on every natural pair and key with the score "words" (tfidf).

    python errors_q_confirm.py --profiles PROFILES --work WORK --output DIR            writes DIR/errors.json

Every question gets an independent wrong answer: "yes" for a pair that does not match with probability fp, "no" for a partner with probability fn, in calibration and in execution. The first "yes" ends a query.
The questions about links of the further key are assumed to be answered correctly. Recall counts true partners that are returned; wrong links are counted among the approximate links.
"""
import argparse, json, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_q_confirm as q  # noqa: E402

SEED, REPS, SCORE = 1903, 500, "tfidf"
RATES = ((0, 0), (1e-4, 0), (1e-3, 0), (1e-2, 0), (0, .01), (0, .02), (0, .05), (1e-3, .01))


def first_yes(c, fp, fn, rng):
    """place of the first "yes" in a scan down to the floor (n0: none), and whether it is the true partner"""
    g = rng.geometric(fp, c.W) - 1 if fp else np.full(c.W, 10 ** 9); yes = c.has & (rng.random(c.W) >= fn)
    g = g + (c.has & (g >= c.rank))                                                       # wrong answers fall on the other candidates only
    true = yes & (c.rank < g); place = np.where(true, c.rank, g); return np.minimum(place, c.n0), true


def run(c, val, start, fp, fn, rng, tab):
    """one join with each rule: {rule: (recall, calls, share of wrong links, certified)}"""
    place, true = first_yes(c, fp, fn, rng); found = place < c.n0; full = np.where(found, place + 1, c.n0); order = rng.permutation(c.W); seen = np.cumsum(found[order]); out = {}
    if seen[-1] >= 100:
        M = int(np.searchsorted(seen, 100)) + 1; n = max(100, math.ceil(c.W * 99 / (M - 1) / 40))
    if seen[-1] < 100 or n >= seen[-1]:
        r = (true.sum() / c.N, full.sum() + c.asked.sum() + c.key_calls, (found & ~true).sum() / max(1, found.sum()), 1.); return {"cut": r, "list": r}
    drawn = order[:int(np.searchsorted(seen, n)) + 1]; s = drawn[found[drawn]]; vis = np.zeros(c.W, bool); vis[drawn] = True
    level = q.cut(val[start[s] + place[s]], n); chosen = np.add.reduceat(np.append(val >= level, False), np.minimum(start, len(val))) * (c.n0 > 0)      # selected pairs form a prefix of each list
    t = q.x.table(tab, n, 1 - q.ALPHA); need = int(np.argmax(t >= q.GOAL)); K = None
    for k in q.v.LADDER:                                                                  # the threshold .11 leaves out candidates between floor and threshold
        if ((place[s] < (c.top if k == 0 else np.minimum(k, c.top))[s]).sum()) < need:
            break
        K = k
    for name, size in (("cut", chosen), ("list", None if K is None else (c.top if K == 0 else np.minimum(K, c.top)))):
        if size is None:
            out[name] = (np.nan, np.nan, np.nan, 0.); continue
        get = np.where(vis, found, place < size); calls = np.where(vis, full, np.minimum(place + 1, size)).sum() + c.asked.sum() + c.key_calls
        out[name] = ((get & true).sum() / c.N, calls, (get & ~true).sum() / max(1, get.sum()), 1.)
    return out


def block(job):
    p, case, key, i, folder = job; c = q.x.Case(p, case, key, SCORE, .11); out = {"workload": case, "key": key, "score": SCORE, "partners": c.N, "queries": c.W, "scan": int(c.scan.sum()) + c.key_calls, "mean_list": float(c.n0.mean())}
    if c.N <= 100:
        return out | {"status": "exhaustive"}
    sim = np.load(Path(folder) / f"{case}_{key}_{SCORE}.npy").astype(float); start = np.cumsum(c.n0) - c.n0; val = q.order_value(sim, np.arange(len(sim)) - np.repeat(start, c.n0)); c.top = p[f"{case}|{key}|{SCORE}|n1"][~p[f"{case}|{key}|exact"]]; rows = []
    for j, (fp, fn) in enumerate(RATES):
        rng, tab = np.random.default_rng([SEED, i, j]), {}; R = [run(c, val, start, fp, fn, rng, tab) for _ in range(REPS)]
        for name in ("cut", "list"):
            a = np.array([r[name] for r in R], float); b = a[a[:, 3] > 0]; rows.append({"rule": name, "fp": fp, "fn": fn, "runs": REPS, "certified": float(a[:, 3].mean()), "recall": float(b[:, 0].mean()), "low": float((b[:, 0] < q.GOAL).sum() / REPS), "calls": float(b[:, 1].mean()), "wrong": float(b[:, 2].mean())} if len(b) else {"rule": name, "fp": fp, "fn": fn, "runs": REPS, "certified": 0.})
    return out | {"status": "sampled", "rows": rows}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--profiles", type=Path, required=True); ap.add_argument("--work", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--processes", type=int, default=4); a = ap.parse_args(); t0 = time.time()
    if (a.output / "errors.json").exists():
        sys.exit("errors.json exists")
    a.output.mkdir(parents=True, exist_ok=True); p = dict(np.load(a.profiles)); jobs = [({n: z for n, z in p.items() if n.startswith(f"{c}|{k}|")}, c, k, i, a.work) for i, (c, k) in enumerate((c, k) for c in q.y.CONFIRM for k in q.v.KEYS)]
    with ProcessPoolExecutor(a.processes) as ex:
        rows = list(ex.map(block, jobs))
    (a.output / "errors.json").write_text(json.dumps({"seed": SEED, "rows": rows}, indent=1)); print("saved", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
