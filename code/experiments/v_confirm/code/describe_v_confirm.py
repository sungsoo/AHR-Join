#!/usr/bin/env python3
"""After the verdicts of experiment 12 (descriptive): an overall target that knows how few residual queries have a partner.

    python describe_v_confirm.py DIR      DIR holds profiles.npz and natural.json; writes sharp.json

"all95" of the plan divides by all residual queries, as if each had a partner. "sharp" bounds the number of partners from the same sample:
the 100th partner arrives at visit M, so the share of queries with a partner is at most the upper Clopper-Pearson limit for 100 of M; with
E correct exact links the overall recall is at least .95 whenever residual recall is at least .95 - .05 E / N_up. Half of alpha goes to this
bound and half to the test of the limit, so the overall guarantee holds at .05. It replays the random orders of run_v_confirm.py.
"""
import json, math, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_v_confirm as v  # noqa: E402


def describe(job):
    p, case, key, score, i, old = job; g = lambda f: p[f"{case}|{key}|{f}"]; q = lambda f: p[f"{case}|{key}|{score}|{f}"]
    ex = g("exact"); res = ~ex; asked, rank, n0, n1 = g("asked")[res], q("rank")[res], q("n0")[res], q("n1")[res]; truth = np.nan_to_num(q("truth")[res], nan=-1.); has = rank >= 0
    W, N = int(res.sum()), int(has.sum()); right = int((ex & g("right")).sum()); key_calls = int(g("asked")[ex].sum()); out = {"workload": case, "key": key, "score": score, "partners": N}
    if N <= 100:
        return out | {"status": "exhaustive"}
    scan = asked + np.where(has, rank + 1, n0); alive = has & (truth >= v.THETA); hit = {k: alive & v.in_top(rank, k) for k in v.LADDER}
    calls = {k: asked + np.where(hit[k], rank + 1, n1 if k == 0 else np.minimum(k, n1)) for k in v.LADDER}
    total = right + N; rng = np.random.default_rng([v.SEED, i]); tables, rows, goals, both, up = {}, {"ahr": [], "sharp": []}, [], [], 0
    for _ in range(v.REPS):
        order = rng.permutation(W); seen = np.cumsum(has[order]); m = int(np.searchsorted(seen, 100)) + 1; n = max(100, math.ceil(W * 99 / (m - 1) / 40)); assert n < N
        drawn = order[:int(np.searchsorted(seen, n)) + 1]; s = drawn[has[drawn]]; vis = np.zeros(W, bool); vis[drawn] = True; ok = {k: hit[k][s] for k in v.LADDER}
        M = len(drawn); n_up = min(W, W * beta.ppf(.975, n, M - n + 1)) if M > n else W; up += n_up >= N; goal = max(0., .95 - .05 * right / n_up); goals.append(goal); two = {}
        for name, target, conf in (("ahr", .95, .95), ("sharp", goal, .975)):
            k = v.select(ok, target, tables.setdefault((n, conf), v.cp_table(n, conf)))
            if k is None:
                rows[name].append(None); continue
            got = has & (hit[k] | vis); two[name] = (got.sum() / N, int(scan[vis].sum() + calls[k][~vis].sum()) + key_calls, (right + hit[k].sum()) / total < .95, k); rows[name].append(two[name])
        if len(two) == 2:
            both.append((two["ahr"][0] - two["sharp"][0], two["ahr"][1] - two["sharp"][1], two["ahr"][1] / two["sharp"][1]))
    out |= {"status": "sampled", "goal": float(np.mean(goals)), "bound_holds": up / v.REPS, "scan": int(scan.sum()) + key_calls}
    for name, r in rows.items():
        x = np.array([z[:3] for z in r if z], float); lim = [z[3] for z in r if z]; out[name] = {"certified": len(x) / v.REPS}
        if len(x):
            out[name] |= {"low": float((x[:, 0] < .95).sum() / v.REPS), "recall": float(x[:, 0].mean()), "calls": float(x[:, 1].mean()), "overall_wrong": float(x[:, 2].sum() / v.REPS), "limits": {str(k): lim.count(k) for k in v.LADDER if k in lim}}
    assert abs(out["ahr"]["recall"] - old["ahr"]["recall"]) < 1e-12 and abs(out["ahr"]["calls"] - old["ahr"]["calls"]) < 1e-6      # the same samples as the planned run
    b = np.array(both); return out | {"paired": {"both_accept": len(b)} | ({"gap": b[:, 0].mean(), "gap_sd": b[:, 0].std(ddof=1), "partners": b[:, 0].mean() * N, "more_calls": b[:, 1].mean(), "ratio": b[:, 2].mean()} if len(b) > 1 else {})}


if __name__ == "__main__":
    D = Path(sys.argv[1]); p = dict(np.load(D / "profiles.npz")); old = json.loads((D / "natural.json").read_text())["rows"]
    jobs = [({x: a for x, a in p.items() if x.startswith(f"{r['workload']}|{r['key']}|")}, r["workload"], r["key"], r["score"], i, r) for i, r in enumerate(old)]
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(describe, jobs))
    (D / "sharp.json").write_text(json.dumps({"status": "descriptive, after the verdicts", "rows": rows}, indent=1))
    for r in rows:
        if r["status"] == "sampled":
            f = lambda a: " ".join(f"{r[a].get(k, -1):.3f}" for k in ("certified", "low", "recall", "calls"))
            print(f"{r['workload'][:14]:15s}{r['key']:5s}{r['score']:8s} N {r['partners']} goal {r['goal']:.3f} | AHR {f('ahr')} | sharp {f('sharp')} wrong {r['sharp'].get('overall_wrong')} | gap {r['paired'].get('gap', 9):.4f} +{r['paired'].get('partners', 0):.1f} partners, {r['paired'].get('more_calls', 0):.0f} calls, scan {r['scan']}")
