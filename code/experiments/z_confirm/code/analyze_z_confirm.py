#!/usr/bin/env python3
"""Verdicts of experiment 15 against the locked criteria.   python analyze_z_confirm.py DIR [--policies results/y_confirm/policies.json]"""
import argparse, json
from pathlib import Path

HERE = Path(__file__).resolve().parent; ap = argparse.ArgumentParser(); ap.add_argument("folder", type=Path); ap.add_argument("--policies", type=Path, default=HERE.parents[3] / "results/y_confirm/policies.json"); a = ap.parse_args()
d = json.loads((a.folder / "methods.json").read_text()); assert d["plan_sha256"] == json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]
R = [r for r in d["rows"] if r["status"] == "sampled"]; real = [r for r in R if r["score"] != "perfect"]; strong = lambda r: r["pi"] >= .60; name = lambda r: f"{r['workload']}, {r['key']}, {r['score']}"; H = {}
OV, RE = "SUPG, similarity, public code, overall, own", "SUPG, similarity, public code, residual, own"
z = [(abs(r["rows"][f"exact test, overall, {b}"][x := "threshold_low"] - r["rows"][f"exact test, overall, {b}"]["predicted_low"]), r["rows"][f"exact test, overall, {b}"]["runs"], name(r), b) for r in R for b in ("own", "triple")]
mean, worst = sum(q[0] for q in z) / len(z), max(q for q in z if q[1] >= 200); H["H1"] = {"supported": mean <= .04 and worst[0] <= .12, "mean": mean, "largest": worst[0], "where": worst[2:], "comparisons": len(z)}
s = [r for r in real if strong(r)]; n = [name(r) for r in s if r["rows"]["BARGAIN, overall, own"]["low"] > .5]; H["H2"] = {"supported": len(n) >= 2 / 3 * len(s), "cases": len(s), "short_in_more_than_half": n}
f = {name(r): [r["rows"][k]["low"] for k in (OV, "BARGAIN, overall, own")] for r in R if r["score"] == "perfect" and strong(r)}; H["H3"] = {"supported": bool(f) and all(min(q) > .5 for q in f.values()), "low": f}
w = {(name(r), k): r["rows"][k]["low"] for r in R for k in ("BARGAIN, residual, own", RE)}; bad = {f"{k[0]}: {k[1]}": q for k, q in w.items() if q > .10}; H["H4"] = {"supported": not bad, "cases": len(R), "largest": max(w.values()), "above": bad}
g = {(r["workload"], r["key"], r["score"]): r["rows"]["SUPG, similarity, public code, overall, fixed"]["low"] for r in real}; rise = {f"{c}, {q}": g[c, "rare", q] - g[c, "name", q] for c in ("Amazon-Google", "DBLP-Scholar") for q in ("jaccard", "tfidf", "trigram", "neural", "learned") if (c, "rare", q) in g and (c, "name", q) in g}
H["H5"] = {"supported": sum(q >= .20 for q in rise.values()) >= 6, "rise": rise}
P = {(r["workload"], r["key"], r["score"]): r["policies"]["residual0.95"]["calls"] for r in json.loads(a.policies.read_text())["rows"] if r["status"] == "sampled"}; c = {name(r): r["rows"]["BARGAIN, residual, own"]["calls"] / P[r["workload"], r["key"], r["score"]] for r in real}; H["H6"] = {"supported": sum(q > 1 for q in c.values()) >= 2 / 3 * len(c), "cases": len(c), "ratio": c}
(a.folder / "judgement.json").write_text(json.dumps(H, indent=1)); [print(k, "supported" if q["supported"] else "NOT SUPPORTED", json.dumps({x: y for x, y in q.items() if x != "supported"})[:900]) for k, q in H.items()]
