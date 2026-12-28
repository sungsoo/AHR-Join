#!/usr/bin/env python3
"""q_confirm (experiment 16): one cut through a fixed order of all candidate pairs instead of a list of verification limits, against BARGAIN on the residual with several label budgets. Protocol and criteria: ../plan.toml (locked).

    python run_q_confirm.py --profiles PROFILES --work WORK --output DIR            PROFILES: results/y_confirm/profiles.npz; WORK: the similarities that run_y_confirm.py --data writes
    ... --explore                                                                  the second half of DBLP-Scholar only; no lock needed
"""
from __future__ import annotations

import argparse, hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / f"{e}_confirm/code") for e in "zyxvb"]
import run_z_confirm as z  # noqa: E402

y, x, v = z.y, z.x, z.v
GOAL, ALPHA, REPS, SEED = .95, .05, 1000, 1901
SCORES, FACTORS = ("jaccard", "tfidf", "trigram", "neural", "learned"), (.25, .5, 1, 2, 4)


def order_value(sim, j):
    """the fixed order: score divided by the square root of the place in the list of the query (j = 0 for the first)"""
    return sim / np.sqrt(1. + j)


def cut(values, n, goal=GOAL, alpha=ALPHA):
    """values: positions of the n sampled partners in the order (larger = earlier). Shortest prefix that ends at a sampled partner and leaves out no more of them than the exact test tolerates; None: n is too small for any certificate."""
    c = z.tolerated(n, goal, alpha); return float(np.sort(values)[c]) if c >= 0 else None


class Orders:
    """what does not change between runs: for each order, the pairs worth a question (up to the partner of the query) and the place of every partner"""

    def __init__(self, c, sim):
        self.c, start = c, np.cumsum(c.n0) - c.n0; q = np.repeat(np.arange(c.W), c.n0); j = np.arange(len(q)) - start[q]; use = j <= np.where(c.has, c.rank, x.NEVER)[q]; sim = np.asarray(sim, float)
        self.key = {"mixed": order_value(sim, j), "score": sim, "rank": -j.astype(float)}; at = start[c.has] + c.rank[c.has]; self.partner, self.q, self.sel = {}, q[use], {}
        for o, a in self.key.items():
            w = np.full(c.W, -np.inf); w[c.has] = a[at]; self.partner[o] = w; self.sel[o] = a[use]

    def deliver(self, o, value, vis):
        """recall that the user receives, calls, recall of the cut itself"""
        c, p = self.c, self.partner[o]; got = c.has & (p >= value); ask = int(((self.sel[o] >= value) & ~vis[self.q]).sum())
        return (got | (vis & c.has)).sum() / c.N, int(c.scan[vis].sum()) + int(c.asked[~vis].sum()) + ask + c.key_calls, got.sum() / c.N


def block(job):
    p, case, key, score, i, folder, reps = job; c = x.Case(p, case, key, score, y.FLOOR.get(score, (0, .11))[1])
    out = {"workload": case, "key": key, "score": score, "partners": c.N, "right": c.right, "pi": c.pi, "scan": int(c.scan.sum()) + c.key_calls}
    if c.N <= 100:
        return out | {"status": "exhaustive"}
    sim = np.load(Path(folder) / f"{case}_{key}_{score}.npy"); O = Orders(c, sim); rng = np.random.default_rng([SEED, i]); rows, tab, labels = {}, {}, []; reps = reps if len(sim) <= z.LARGE else reps // 10
    note = lambda name, r: rows.setdefault(name, []).append(r)
    for _ in range(reps):
        d = c.draw(rng)
        if d is None:                                                                 # the sample would hold every partner: the policy scans
            for name in ("list", "cut, mixed", "cut, score", "cut, rank"):
                note(name, (1., out["scan"], 1.))
            continue
        n, drawn = d; s = drawn[c.has[drawn]]; vis = np.zeros(c.W, bool); vis[drawn] = True; labels.append(int(c.scan[drawn].sum()))
        k = v.select({k: c.hit[k][s] for k in v.LADDER}, GOAL, x.table(tab, n, 1 - ALPHA))
        note("list", (np.nan,) * 3 if k is None else ((c.has & (c.hit[k] | vis)).sum() / c.N, int(c.scan[vis].sum() + c.calls[k][~vis].sum()) + c.key_calls, c.rho[k]))
        for o in O.key:
            note(f"cut, {o}", O.deliver(o, cut(O.partner[o][s], n), vis))
    own = int(np.mean(labels)); breps = z.REPS if len(sim) <= z.LARGE else z.REPS // 5
    for proxy, factors in (("score", FACTORS), ("mixed", (1,))):                       # BARGAIN aimed at the residual
        u = y.Whole(c.n0, c.rank, O.key[proxy], 0, 0); L = len(u.a); place = np.sort(u.partner[c.has])
        for f in factors:
            for _ in range(breps):
                S = np.sort(rng.integers(0, L, max(1, int(own * f)))); pick = u.o[S]; pos = rng.permutation(S[u.full[pick]]); t = z.threshold(pos) if len(pos) else None; m = L if t is None else t + 1
                got, ask, lab, done = u.verify(m, pick); note(f"BARGAIN, {proxy}, x{f:g}", (got[c.has].mean(), lab + ask + int(c.asked[~done].sum()) + c.key_calls, np.searchsorted(place, m) / c.N, m == L))
    for name, r in rows.items():
        a = np.array(r, float); g = ~np.isnan(a[:, 0]); b = a[g]; rows[name] = {"runs": len(a), "certified": float(g.mean()), "low": float((b[:, 0] < GOAL).sum() / len(a)), "own_low": float((b[:, 2] < GOAL).sum() / len(a))} | ({"recall": b[:, 0].mean(), "p05": float(np.percentile(b[:, 0], 5)), "calls": b[:, 1].mean()} if len(b) else {}) | ({"all_pairs": b[:, 3].mean()} if a.shape[1] > 3 else {})
    return out | {"status": "sampled", "budget": own, "pairs": len(sim), "rows": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--profiles", type=Path, required=True); ap.add_argument("--work", type=Path, required=True); ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--processes", type=int, default=4); ap.add_argument("--explore", action="store_true"); a = ap.parse_args(); t0 = time.time(); plan = HERE.parent / "plan.toml"; h = hashlib.sha256(plan.read_bytes()).hexdigest() if plan.exists() else None
    if a.output.exists():
        sys.exit("--output must not exist yet")
    if not a.explore and (h is None or h != json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]):
        sys.exit("plan.toml differs from the lock")
    a.output.mkdir(parents=True); p = dict(np.load(a.profiles)); cases = ("DBLP-Scholar, second half",) if a.explore else y.CONFIRM
    jobs = [(c, k, s) for c in cases for k in v.KEYS for s in SCORES]; jobs = [({n: q for n, q in p.items() if n.startswith(f"{c}|{k}|")}, c, k, s, i + 500 * a.explore, a.work, 200 if a.explore else REPS) for i, (c, k, s) in enumerate(jobs)]; rows = []
    with ProcessPoolExecutor(a.processes) as ex:
        for j, r in zip(jobs, ex.map(block, jobs)):
            rows.append(r); print(*j[1:4], r["status"], round(time.time() - t0), "s", flush=True)
    (a.output / "cuts.json").write_text(json.dumps({"plan_sha256": h, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "rows": rows}, indent=1)); print("saved", a.output, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
