#!/usr/bin/env python3
"""python analyze_o_confirm.py DIR MODELS   judges the hypotheses of plan 19 from DIR/orders.json and MODELS (models.json of experiment 18, for H4) and writes DIR/judgement.json"""
import json, sys
from pathlib import Path

D = Path(sys.argv[1]); R = {r["case"]: r for r in json.loads((D / "orders.json").read_text())["rows"]}; assert len(R) == 9
model = next(r for r in json.loads(Path(sys.argv[2]).read_text())["rows"] if r["case"] == "scholar"); two = {c: r["one cut"]["trigram"] for c, r in R.items()}; one = {c: r["one cut"]["learned"] for c, r in R.items()}; free = ("scholar_free_half", "scholar_free"); others = [c for c in R if c not in free]; assert len(others) == 7
low = {c: r["low"] for c, r in two.items()}; h2 = {c: (two[c]["calls"] / one[c]["calls"], two[c]["calls"] / R[c]["scan"]) for c in free}; h3 = {c: two[c]["calls"] / one[c]["calls"] for c in others}; llama = model["models"]["llama3.1:8b"]["order"]["calls"]; assert model["partners"] == R[free[0]]["partners"] and model["pairs"] == R[free[0]]["pairs"]
P = R["scholar_free"]["published"]; h5 = {m: P[f"{m}, overall"]["low"] for m in ("BARGAIN-U", "BARGAIN-A", "SUPG")}; a = P["BARGAIN-A, residual"]; h7 = {c: R[c]["published"]["BARGAIN-A, residual"]["low"] for c in others}
J = {"H1": {"supported": max(low.values()) <= .05, "short": low}, "H2": {"supported": all(s <= .6 and t <= .3 for s, t in h2.values()), "ratio to one score, ratio to the scan": h2}, "H3": {"supported": sum(r < 1 for r in h3.values()) >= 5, "ratio": h3},
     "H4": {"supported": two[free[0]]["calls"] <= llama, "questions": two[free[0]]["calls"], "order of the model": llama}, "H5": {"supported": min(h5.values()) > .5, "short": h5}, "H6": {"supported": a["calls"] < two["scholar_free"]["calls"] and a["low"] <= .05, "BARGAIN-A": (a["calls"], a["low"]), "one cut": two["scholar_free"]["calls"]},
     "H7": {"supported": sum(r > .05 for r in h7.values()) >= 2, "short": h7}}
(D / "judgement.json").write_text(json.dumps(J, indent=1)); print(json.dumps(J, indent=1))
