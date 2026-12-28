#!/usr/bin/env python3
"""Description only, after the verdicts of all plans. For every natural combination of experiment 16:
(1) the share of runs in which one cut delivers less than .95 of ALL residual partners, also those below the floor z0 (a scan down to z0 is judged in the same way);
(2) one cut with the overall target instead of the residual target, i.e. the same rule and sample with the lower target of Eq. (1), which gives the price of the target alone.

    python every_partner.py --profiles PROFILES --work WORK --output DIR            writes DIR/every.json
"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_q_confirm as q  # noqa: E402

SEED, REPS, GOAL = 1905, 2000, .95


def block(job):
    p, case, key, score, i, folder = job; c = q.x.Case(p, case, key, score, q.y.FLOOR.get(score, (0, .11))[1]); every = c.N + c.below
    out = {"workload": case, "key": key, "score": score, "partners": c.N, "below_z0": c.below, "pi": c.pi, "scan": int(c.scan.sum()) + c.key_calls, "scan_recall_every": c.N / every}
    if c.N <= 100:
        return out | {"status": "exhaustive"}
    O = q.Orders(c, np.load(Path(folder) / f"{case}_{key}_{score}.npy")); rng = np.random.default_rng([SEED, i]); rows = {"residual": [], "overall": []}
    for _ in range(REPS):
        d = c.draw(rng)
        if d is None:
            for r in rows.values():
                r.append((1., out["scan"]))
            continue
        n, drawn = d; s = drawn[c.has[drawn]]; vis = np.zeros(c.W, bool); vis[drawn] = True; M = len(drawn); up = min(c.W, c.W * beta.ppf(.975, n + 1, M - n)) if M > n else c.W; slack = max(0., GOAL - (1 - GOAL) * c.right / up)
        value = q.cut(O.partner["mixed"][s], n); rows["residual"].append(O.deliver("mixed", value, vis)[:2])
        k = q.z.tolerated(n, slack, .025) if slack > 0 else n; rows["overall"].append(((vis & c.has).sum() / c.N, int(c.scan[vis].sum()) + int(c.asked[~vis].sum()) + c.key_calls) if k >= n else O.deliver("mixed", float(np.sort(O.partner["mixed"][s])[k]), vis)[:2])
    for name, r in rows.items():
        a = np.array(r); rows[name] = {"runs": len(a), "low": float((a[:, 0] < GOAL).mean()), "low_every": float((a[:, 0] * c.N / every < GOAL).mean()), "recall": float(a[:, 0].mean()), "p05": float(np.percentile(a[:, 0], 5)), "calls": float(a[:, 1].mean())}
    return out | {"status": "sampled", "rows": rows}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--profiles", type=Path, required=True); ap.add_argument("--work", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--processes", type=int, default=4); a = ap.parse_args(); t0 = time.time()
    if (a.output / "every.json").exists():
        sys.exit("every.json exists")
    a.output.mkdir(parents=True, exist_ok=True); p = dict(np.load(a.profiles)); jobs = [({n: v for n, v in p.items() if n.startswith(f"{c}|{k}|")}, c, k, s, i, a.work) for i, (c, k, s) in enumerate((c, k, s) for c in q.y.CONFIRM for k in q.v.KEYS for s in q.SCORES)]; rows = []
    with ProcessPoolExecutor(a.processes) as ex:
        for j, r in zip(jobs, ex.map(block, jobs)):
            rows.append(r); print(*j[1:4], r["status"], round(time.time() - t0), "s", flush=True)
    (a.output / "every.json").write_text(json.dumps({"seed": SEED, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
