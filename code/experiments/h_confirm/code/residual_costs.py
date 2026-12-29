#!/usr/bin/env python3
"""Description only, after the verdicts of all plans (asked for by simulated reviews of round 38). For the natural combinations of experiment 16 and for the free keys of experiment 17:
(1) the questions of a scan and of one cut on the residual alone, without those that confirm links of a further key (they are spent before one chooses between a scan and a cut);
(2) the share of runs in which one cut, or a scan down to the floor, delivers less than .95 of ALL residual partners, also those below the floor;
    once with candidates of the same value selected together, as in the experiments, and once with a cut that splits them by their place (the learned score has many ties);
(3) the number of residual queries for which at least one question is asked: the cost if a clerk opens a record once and sees its candidates together.

    python residual_costs.py --profiles PROFILES_12 --work WORK_16 --free-profiles PROFILES_17 --free-work WORK_17 --output DIR [--processes 4]          writes DIR/residual_costs.json
"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_h_confirm as h  # noqa: E402

q, x, y = h.q, h.x, h.y; SEED, REPS = 2201, 2000


def block(job):
    p, case, key, score, i, folder = job; c = x.Case(p, case, key, score, y.FLOOR.get(score, (0, .11))[1]); every = c.N + c.below; keys = int(c.asked.sum()) + c.key_calls; scan = int(c.scan.sum()) + c.key_calls
    out = {"workload": case, "key": key, "score": score, "partners": c.N, "below_z0": c.below, "pi": c.pi, "residual": c.W, "scan": scan, "key_questions": keys, "scan_residual": scan - keys, "scan_records": int((c.n0 > 0).sum()), "scan_recall_every": c.N / every}
    if c.N <= 100:
        return out | {"status": "exhaustive"}
    sim = np.load(Path(folder) / f"{case}_{key}_{score}.npy"); O = q.Orders(c, sim); rng = np.random.default_rng([SEED, i]); best = np.full(c.W, -np.inf); np.maximum.at(best, O.q, O.sel["mixed"]); rows = []
    start = np.cumsum(c.n0) - c.n0; v = O.key["mixed"]; place = np.empty(len(v)); place[np.lexsort((np.arange(len(v)), -v))] = -np.arange(len(v), dtype=float); split = np.full(c.W, -np.inf); split[c.has] = place[start[c.has] + c.rank[c.has]]
    for _ in range(REPS if len(sim) <= h.HUGE else REPS // 5):
        d = c.draw(rng)
        if d is None:
            rows.append((1., scan, out["scan_records"], 1.)); continue
        n, drawn = d; s = drawn[c.has[drawn]]; vis = np.zeros(c.W, bool); vis[drawn] = True; value = q.cut(O.partner["mixed"][s], n); rec, ask, _ = O.deliver("mixed", value, vis); rows.append((rec, ask, int(((vis & (c.n0 > 0)) | (best >= value)).sum()), float((c.has & (vis | (split >= q.cut(split[s], n)))).sum() / c.N)))
    a = np.array(rows, float)
    return out | {"status": "sampled", "runs": len(a), "low": float((a[:, 0] < q.GOAL).mean()), "low_every": float((a[:, 0] * c.N / every < q.GOAL).mean()), "low_split": float((a[:, 3] < q.GOAL).mean()), "low_every_split": float((a[:, 3] * c.N / every < q.GOAL).mean()), "recall": float(a[:, 0].mean()), "calls": float(a[:, 1].mean()), "calls_residual": float(a[:, 1].mean() - keys), "records": float(a[:, 2].mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for o in ("profiles", "work", "free-profiles", "free-work", "output"):
        ap.add_argument(f"--{o}", type=Path, required=True)
    ap.add_argument("--processes", type=int, default=4); a = ap.parse_args(); t0 = time.time(); f = a.output / "residual_costs.json"
    if f.exists():
        sys.exit(f"{f} exists")
    P, F = dict(np.load(a.profiles)), dict(np.load(a.free_profiles)); cut = lambda p, c, k: {n: w for n, w in p.items() if n.startswith(f"{c}|{k}|")}
    todo = [(P, c, k, s, a.work) for c in y.CONFIRM for k in q.v.KEYS for s in h.SCORES] + [(F, c, h.KEY, s, a.free_work) for c in (h.ALL, h.HALF) for s in h.SCORES]; jobs = [(cut(p, c, k), c, k, s, i, w) for i, (p, c, k, s, w) in enumerate(todo)]; rows = []
    with ProcessPoolExecutor(a.processes) as ex:
        for r in ex.map(block, jobs):
            rows.append(r); print(r["workload"], r["key"], r["score"], r["status"], round(time.time() - t0), "s", flush=True)
    f.write_text(json.dumps({"seed": SEED, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
