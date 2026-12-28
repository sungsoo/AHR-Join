#!/usr/bin/env python3
"""Verdicts H1 to H3 of u_confirm (experiment 11). Criteria: the locked plan.toml.    python analyze_u_confirm.py DIR"""
import json, sys
from pathlib import Path

from scipy.stats import beta, t

HERE = Path(__file__).resolve().parent; D = Path(sys.argv[1]); x = json.loads((D / "natural.json").read_text())
assert x["plan_sha256"] == json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"] and len(x["rows"]) == 15
assert all(x["jaccard_rows_equal_experiment_10"].values()) and len(x["jaccard_rows_equal_experiment_10"]) == 5
R, N = {(r["workload"], r["similarity"]): r for r in x["rows"]}, x["samples"]; est, p = {}, {}
for h, case in (("H1", "Abt-Buy, model number"), ("H2", "DBLP-ACM")):
    r = R[case, "tfidf"]; q, m = r["paired"], r["partners"]; k = q["both_accept"]; mean, se = q["more_partners"] / m, q["more_partners_sd"] / m / k ** .5
    est[h] = {"mean": mean, "se": se, "n": k, "ci": [mean - t.ppf(.975, k - 1) * se, mean + t.ppf(.975, k - 1) * se]}; p[h] = float(t.sf((mean - .02) / se, k - 1)) if k >= 100 else 1.
wrong = {f"{w}|{s}": round(r["pattern"]["ahr"]["wrong"] * N) for (w, s), r in R.items() if s != "jaccard" and r["status"] == "sampled"}
p["H3"] = float(max(beta.sf(.05, k + 1, N - k) for k in wrong.values()))      # P(X <= k) at a true rate of .05
order, adj, run = sorted(p, key=p.get), {}, 0.
for i, h in enumerate(order):
    run = max(run, min(1., p[h] * (3 - i))); adj[h] = run
level = {h: .05 / (3 - i) for i, h in enumerate(order)}
for h in ("H1", "H2"):
    q = t.ppf(1 - level[h] / 2, est[h]["n"] - 1) * est[h]["se"]; est[h]["adjusted_ci"] = [est[h]["mean"] - q, est[h]["mean"] + q]
est["H3"] = {k: {"count": v, "rate": v / N, "upper": float(beta.ppf(1 - level["H3"], v + 1, N - v))} for k, v in wrong.items()}
out = {"supported": {"H1": est["H1"]["adjusted_ci"][0] >= .02 and est["H1"]["n"] >= 100, "H2": est["H2"]["adjusted_ci"][0] >= .02 and est["H2"]["n"] >= 100, "H3": all(v["upper"] <= .05 for v in est["H3"].values())},
       "p": p, "p_holm": adj, "level": level, "estimates": est}
(D / "judgement.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
