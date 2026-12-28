#!/usr/bin/env python3
"""Verdicts of experiment 14 against the locked criteria:  python analyze_y_confirm.py DIR   (writes DIR/judgement.json)"""
import json, sys
from pathlib import Path

D = Path(sys.argv[1]); load = lambda f: json.loads((D / f).read_text()); P = {(r["workload"], r["key"], r["score"]): r for r in load("policies.json")["rows"]}; S = {(r["workload"], r["key"], r["score"]): r for r in load("supg.json")["rows"]}
assert len(P) == len(S) == 40
SCORES, PUB = ("jaccard", "tfidf", "trigram", "neural", "learned"), "public code"
AG = {s: P["Amazon-Google", "rare", s] for s in SCORES}; sup = lambda c, k, s, what: S[c, k, s][f"{what}, {PUB}"]

diff = [abs(q["low"] - q["predicted_low"]) for r in P.values() if r["status"] == "sampled" for q in r["policies"].values()]                                             # H1
rise = {f"{c}, {s}": [sup(c, "name", s, "overall")["low"], sup(c, "rare", s, "overall")["low"]] for c in ("Amazon-Google", "DBLP-Scholar") for s in SCORES}                 # H2
bad = lambda q, a: q.get("calls") is None or q["low"] > .05 or 1 - q["certified"] > .20 or q["calls"] > a["calls"]
fail = {n: {s: bool(bad(r["policies"][n], r["policies"]["residual0.95"])) for s, r in AG.items()} for n in ("overall0.98", "overall0.99", "overall0.95, sample x3")}          # H3
more = {s: sup("Amazon-Google", "rare", s, "residual")["calls"] / r["policies"]["residual0.95"]["calls"] for s, r in AG.items()}                                             # H4
own = {str(k): r["policies"]["residual0.95"]["low"] for k, r in P.items() if r["status"] == "sampled"}                                                                         # H5
V = {"H1": max(diff) <= .04, "H2": sum(b - a >= .20 for a, b in rise.values()) >= 6, "H3": all(sum(z.values()) >= 4 for z in fail.values()), "H4": sum(z > 1 for z in more.values()) >= 4, "H5": max(own.values()) <= .05}
out = {"verdicts": {k: "supported" if x else "not supported" for k, x in V.items()}, "H1": {"largest_difference": max(diff), "comparisons": len(diff)}, "H2": rise, "H3": fail, "H4": more, "H5": {"worst": max(own.values()), "cases": len(own)}}
(D / "judgement.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
