#!/usr/bin/env python3
"""Descriptive addition to experiment 16, run after its hypotheses were judged: the cuts and the list with 2,000 new samples in every case, and the exact probability of Proposition 4.

    python more_q_confirm.py --profiles PROFILES --work WORK --output DIR            writes DIR/more.json
"""
import argparse, json, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_q_confirm as q  # noqa: E402

SEED, REPS = 1902, 2000


def exact(n, N, goal=q.GOAL):
    """probability that a cut from n of the N partners, drawn without replacement, leaves out more than (1 - goal) N of them, for any order without ties"""
    c = q.z.tolerated(n, goal); return float(hypergeom.cdf(c, N, math.floor((1 - goal) * N + 1e-9) + 1, n))


def block(job):
    p, case, key, score, i, folder = job; c = q.x.Case(p, case, key, score, q.y.FLOOR.get(score, (0, .11))[1]); out = {"workload": case, "key": key, "score": score, "partners": c.N, "pi": c.pi, "scan": int(c.scan.sum()) + c.key_calls}
    if c.N <= 100:
        return out | {"status": "exhaustive"}
    O = q.Orders(c, np.load(Path(folder) / f"{case}_{key}_{score}.npy")); rng = np.random.default_rng([SEED, i]); rows, tab, pred = {}, {}, []
    for _ in range(REPS):
        d = c.draw(rng)
        if d is None:
            for name in ("list", *(f"cut, {o}" for o in O.key)):
                rows.setdefault(name, []).append((1., out["scan"], 1.))
            pred.append(0.); continue
        n, drawn = d; s = drawn[c.has[drawn]]; vis = np.zeros(c.W, bool); vis[drawn] = True; pred.append(exact(n, c.N)); k = q.v.select({k: c.hit[k][s] for k in q.v.LADDER}, q.GOAL, q.x.table(tab, n, 1 - q.ALPHA))
        rows.setdefault("list", []).append((np.nan,) * 3 if k is None else ((c.has & (c.hit[k] | vis)).sum() / c.N, int(c.scan[vis].sum() + c.calls[k][~vis].sum()) + c.key_calls, c.rho[k]))
        for o in O.key:
            rows.setdefault(f"cut, {o}", []).append(O.deliver(o, q.cut(O.partner[o][s], n), vis))
    for name, r in rows.items():
        a = np.array(r, float); g = ~np.isnan(a[:, 0]); b = a[g]; rows[name] = {"runs": len(a), "certified": float(g.mean()), "low": float((b[:, 0] < q.GOAL).sum() / len(a)), "own_low": float((b[:, 2] < q.GOAL).sum() / len(a)), "recall": b[:, 0].mean(), "p05": float(np.percentile(b[:, 0], 5)), "calls": b[:, 1].mean()}
    return out | {"status": "sampled", "exact": float(np.mean(pred)), "rows": rows}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--profiles", type=Path, required=True); ap.add_argument("--work", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--processes", type=int, default=4); a = ap.parse_args(); t0 = time.time()
    if (a.output / "more.json").exists():
        sys.exit("more.json exists")
    a.output.mkdir(parents=True, exist_ok=True); p = dict(np.load(a.profiles)); jobs = [(c, k, s) for c in q.y.CONFIRM for k in q.v.KEYS for s in q.SCORES]; jobs = [({n: z for n, z in p.items() if n.startswith(f"{c}|{k}|")}, c, k, s, i, a.work) for i, (c, k, s) in enumerate(jobs)]; rows = []
    with ProcessPoolExecutor(a.processes) as ex:
        for j, r in zip(jobs, ex.map(block, jobs)):
            rows.append(r); print(*j[1:4], r["status"], round(time.time() - t0), "s", flush=True)
    (a.output / "more.json").write_text(json.dumps({"seed": SEED, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
