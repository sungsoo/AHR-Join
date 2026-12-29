#!/usr/bin/env python3
"""python analyze_l_confirm.py DIR   judges the hypotheses of plan 18 from DIR/models.json and writes DIR/judgement.json"""
import json, sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1]); R = {r["case"]: r for r in json.loads((D / "models.json").read_text())["rows"]}; T = ("both say yes", "one says yes"); models = [m for m in R["acm"]["models"] if m not in T]; assert len(models) == 2 and len(R) == 3
six = {f"{c}, {m}": R[c]["models"][m] for c in R for m in models}; v = {k: (x["verifier"]["low"], x["verifier"]["wrong"]) for k, x in six.items()}; both = {c: r["models"][T[0]]["verifier"]["low"] for c, r in R.items()}; order = {k: x["order"]["low"] for k, x in six.items()}
ratio = {k: x["order"]["calls"] / R[k.split(",")[0]]["order: similarity"]["calls"] for k, x in six.items()}; over = {f"{k}, {m}": x[f"{m}, overall"]["low"] for k, x in six.items() if not k.startswith("abt") for m in ("SUPG", "BARGAIN")}; assert len(over) == 8
J = {"H1": {"supported": all(a > .05 or b > .05 for a, b in v.values()), "short, wrong links": v}, "H2": {"supported": min(both.values()) > .5, "short": both}, "H3": {"supported": max(order.values()) <= .05, "short": order},
     "H4": {"supported": sum(x < 1 for x in ratio.values()) >= 5 and float(np.median(list(ratio.values()))) <= .8, "ratio": ratio, "median": float(np.median(list(ratio.values())))}, "H5": {"supported": min(over.values()) > .5, "short": over}}
(D / "judgement.json").write_text(json.dumps(J, indent=1)); print(json.dumps(J, indent=1))
