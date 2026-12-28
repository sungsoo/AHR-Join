#!/usr/bin/env python3
"""Verdicts of experiment 13 against the locked criteria:  python analyze_x_confirm.py DIR   (writes DIR/judgement.json)"""
import json, sys
from pathlib import Path

from scipy.stats import beta

D = Path(sys.argv[1]); load = lambda f: json.loads((D / f).read_text()); R, S, F = load("risk.json")["rows"], load("supg.json"), load("low_floor.json")["rows"]
assert len(R) == 40 and len(S["rows"]) == 8 and len(F) == 8
GOALS, KEYS = (.90, .97), ("name", "rare")
upper = lambda k, n, a: 1. if k == n else float(beta.ppf(1 - a, k + 1, n - k)); lower = lambda k, n, a: 0. if k == 0 else float(beta.ppf(a, k, n - k + 1))
pol = lambda r, g, p: next((x for x in r["policies"] if x["goal"] == g and x["policy"] == p and x["samples"]), None); win = lambda r, g: next(w for w in r["windows"] if w["goal"] == g)["in_window"]


def holm(tests, limit):
    """tests (name, count, number) from the clearest to the least clear; one-sided limit at .05/m, .05/(m-1), ..."""
    return {name: {"rate": k / n, "limit": limit(k, n, .05 / (len(tests) - i))} for i, (name, k, n) in enumerate(tests)}


diff = [abs(x["predicted_short"] - x["simulated_short"]) for r in R for x in r["policies"] if x["goal"] in GOALS and x["samples"]]
opened = {str(g): {k: sum(bool(win(r, g)) for r in R if r["key"] == k) for k in KEYS} for g in (*GOALS, .95)}
closed = sorted(((f"{r['workload']}, {r['key']}, {r['score']}, {g}", round(x["low"] * x["samples"]), x["samples"]) for r in R for g in GOALS if not win(r, g) for x in [pol(r, g, "overall")] if x), key=lambda t: t[1] / t[2])
h3 = holm(closed, upper)
pick = [next(r for r in S["rows"] if (r["workload"], r["key"], r["score"]) == c) for c in (("DBLP-ACM", "name", "trigram"), ("Amazon-Google", "rare", "trigram"))]
h4 = holm(sorted(((r["workload"], round(r["rank, formulas"]["low"] * S["samples"]), S["samples"]) for r in pick), key=lambda t: -t[1]), lower)
h5 = {}
for r in F:
    x = pol(r, .95, "residual"); h5[f"{r['workload']}, {r['key']}"] = {"partners": r["partners"], "below": r["below_z0"], "recall_all": x["recall"] * r["partners"] / (r["partners"] + r["below_z0"]) if x and x["recall"] else None}
need = [h5["Amazon-Google, rare"]["recall_all"], h5["DBLP-Scholar, second half, rare"]["recall_all"]]
V = {"H1": max(diff) <= .04, "H2": all(opened[str(g)]["rare"] - opened[str(g)]["name"] >= 5 for g in GOALS), "H3": all(x["limit"] <= .05 for x in h3.values()),
     "H4": all(x["limit"] >= .20 for x in h4.values()), "H5": all(x is not None and x >= .95 for x in need)}
out = {"verdicts": {k: bool(x) for k, x in V.items()}, "estimates": {"H1": {"largest_difference": max(diff), "comparisons": len(diff)}, "H2": opened, "H3": {"cases": len(h3), "largest_rate": max(x["rate"] for x in h3.values()), "largest_limit": max(x["limit"] for x in h3.values())}, "H4": h4, "H5": h5}}
(D / "judgement.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
