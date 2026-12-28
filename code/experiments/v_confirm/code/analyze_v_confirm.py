#!/usr/bin/env python3
"""Verdicts H1 to H5 of v_confirm (experiment 12). Criteria: the locked plan.toml.    python analyze_v_confirm.py DIR     DIR holds natural.json and profiles.npz"""
import json, sys
from pathlib import Path

import numpy as np
from scipy.stats import beta, t

HERE = Path(__file__).resolve().parent; D = Path(sys.argv[1]); x = json.loads((D / "natural.json").read_text()); P = np.load(D / "profiles.npz")
assert x["plan_sha256"] == json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"] and len(x["rows"]) == 40
R, M = {(r["workload"], r["key"], r["score"]): r for r in x["rows"]}, x["samples"]; AG, DS, BOTH = "Amazon-Google", "DBLP-Scholar, second half", ("trigram", "learned"); est, p = {}, {}


def mean_t(v, k):
    return v[0], v[1] / k ** .5, k


rng, draws = np.random.default_rng(1502), {}
for s in BOTH:                                         # H1: bootstrap over the queries that are residual with a partner under the first key
    a, b = P[f"{AG}|name|{s}|rank"], P[f"{AG}|rare|{s}|rank"]; q = np.flatnonzero(a >= 0); a, b = a[q], b[q]
    diff = lambda i: (a[i] == 0).mean() - (b[i][b[i] >= 0] == 0).mean()
    draws[s] = np.array([diff(rng.integers(len(q), size=len(q))) for _ in range(10000)]); est["H1", s] = float(diff(np.arange(len(q))))
p["H1"] = max(float(((draws[s] <= .05).sum() + 1) / 10001) for s in BOTH)
two = {s: R[AG, "rare", s] for s in BOTH}
ok2 = all(r["status"] == "sampled" and r["paired"]["both_accept"] >= 100 for r in two.values())
for s, r in two.items():
    est["H2", s] = mean_t(r["paired"]["gap"], r["paired"]["both_accept"]) if ok2 else None
p["H2"] = max(float(t.sf((est["H2", s][0] - .02) / max(est["H2", s][1], 1e-12), est["H2", s][2] - 1)) for s in BOTH) if ok2 else 1.
r = two["trigram"]; k = round(r["ahr"]["certified"] * M) if r["status"] == "sampled" else 0
est["H3", ""] = (r["ahr"]["calls"] / r["scan"], r["ahr"]["calls_sd"] / r["scan"] / k ** .5, k) if k > 1 else None
p["H3"] = float(t.cdf((est["H3", ""][0] - .75) / max(est["H3", ""][1], 1e-12), k - 1)) if k > 1 else 1.
r = R[DS, "rare", "trigram"]["paired"]; k = r["both_accept"]; tost = lambda v, lo, hi: max(float(t.sf((v[0] - lo) / max(v[1], 1e-12), k - 1)), float(t.cdf((v[0] - hi) / max(v[1], 1e-12), k - 1)))
est["H4", "recall"], est["H4", "calls"] = mean_t(r["gap"], k), mean_t(r["ratio"], k); p["H4"] = max(tost(est["H4", "recall"], -.01, .01), tost(est["H4", "calls"], .95, 1.05))
wrong = {"|".join(k): round(r["ahr"]["wrong"] * M) for k, r in R.items() if r["status"] == "sampled"}; p["H5"] = float(max(beta.sf(.05, c + 1, M - c) for c in wrong.values()))
order, adj, run = sorted(p, key=p.get), {}, 0.
for i, h in enumerate(order):
    run = max(run, min(1., p[h] * (5 - i))); adj[h] = run
level = {h: .05 / (5 - i) for i, h in enumerate(order)}; ci = lambda e, a: [e[0] - t.ppf(1 - a / 2, e[2] - 1) * e[1], e[0] + t.ppf(1 - a / 2, e[2] - 1) * e[1]]
E = {"H1": {s: {"difference": est["H1", s], "first": R[AG, "name", s]["first"], "first_after": R[AG, "rare", s]["first"], "adjusted_ci": np.quantile(draws[s], [level["H1"] / 2, 1 - level["H1"] / 2]).tolist()} for s in BOTH}}
for h, parts in (("H2", BOTH), ("H3", ("",)), ("H4", ("recall", "calls"))):
    E[h] = {s or "ratio": None if est[h, s] is None else {"mean": est[h, s][0], "se": est[h, s][1], "n": est[h, s][2], "ci": ci(est[h, s], .05), "adjusted_ci": ci(est[h, s], level[h])} for s in parts}
E["H5"] = {k: {"count": c, "rate": c / M, "upper": float(beta.ppf(1 - level["H5"], c + 1, M - c))} for k, c in wrong.items()}
V = {"H1": all(e["adjusted_ci"][0] >= .05 for e in E["H1"].values()), "H2": ok2 and all(e["adjusted_ci"][0] >= .02 for e in E["H2"].values()), "H3": bool(E["H3"]["ratio"] and E["H3"]["ratio"]["adjusted_ci"][1] <= .75),
     "H4": -.01 < E["H4"]["recall"]["adjusted_ci"][0] and E["H4"]["recall"]["adjusted_ci"][1] < .01 and .95 < E["H4"]["calls"]["adjusted_ci"][0] and E["H4"]["calls"]["adjusted_ci"][1] < 1.05, "H5": all(e["upper"] <= .05 for e in E["H5"].values())}
V = {h: bool(v) for h, v in V.items()}
out = {"supported": V, "p": p, "p_holm": adj, "level": level, "estimates": E}; (D / "judgement.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("supported", "p_holm")} | {"estimates": {k: v for k, v in E.items() if k != "H5"}, "H5 largest": max(E["H5"].items(), key=lambda z: z[1]["rate"])}, indent=1))
