#!/usr/bin/env python3
"""python analyze_q_confirm.py DIR   judges the hypotheses of plan 16 from DIR/cuts.json and writes DIR/judgement.json"""
import json, sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1]); R = [r for r in json.loads((D / "cuts.json").read_text())["rows"] if r["status"] == "sampled"]; name = lambda r: f"{r['workload']}, {r['key']}, {r['score']}"
C = lambda r, m="cut, mixed": r["rows"][m]["calls"]; wins = lambda m: [name(r) for r in R if C(r) < C(r, m)]; need = lambda share: int(np.ceil(share * len(R) - 1e-9))
low = {name(r): r["rows"]["cut, mixed"]["low"] for r in R}; ratio = {name(r): C(r) / C(r, "list") for r in R}; main = [r for r in R if (r["workload"], r["key"]) == ("DBLP-Scholar", "rare")]; h3 = {r["score"]: C(r) / C(r, "BARGAIN, score, x1") for r in main}
h4 = {f: len(wins(f"BARGAIN, score, x{f}")) for f in ("0.25", "0.5", "1", "2", "4")}; best = {name(r): C(r) / min(C(r, f"BARGAIN, score, x{f}") for f in h4) for r in R}
J = {"cases": len(R), "H1": {"supported": max(low.values()) <= .05, "largest": max(low.values()), "where": max(low, key=low.get)},
     "H2": {"supported": sum(v < 1 for v in ratio.values()) >= need(.75) and float(np.median(list(ratio.values()))) <= .95, "cheaper": sum(v < 1 for v in ratio.values()), "median": float(np.median(list(ratio.values()))), "ratio": ratio},
     "H3": {"supported": sum(v < 1 for v in h3.values()) >= 4, "ratio": h3}, "H4": {"supported": min(h4.values()) >= need(2 / 3), "cheaper": h4}, "H5": {"supported": len(wins("BARGAIN, mixed, x1")) >= need(2 / 3), "cheaper": len(wins("BARGAIN, mixed, x1"))},
     "descriptive": {"cheaper than the best budget of BARGAIN in hindsight": sum(v < 1 for v in best.values()), "ratio to it": best, "median ratio to it": float(np.median(list(best.values())))}}
(D / "judgement.json").write_text(json.dumps(J, indent=1)); print(json.dumps({k: ({a: b for a, b in v.items() if not isinstance(b, dict) or len(b) < 8} if isinstance(v, dict) else v) for k, v in J.items()}, indent=1))
