#!/usr/bin/env python3
"""python analyze_h_confirm.py DIR EXPERIMENT16   judges the hypotheses of plan 17 from DIR/cuts.json and DIR/methods.json (H6 also from EXPERIMENT16/more.json) and writes DIR/judgement.json"""
import json, sys
from pathlib import Path

import numpy as np

D, Q = map(Path, sys.argv[1:3]); by = lambda f: {(r["workload"], r["score"]): r for r in json.loads(f.read_text())["rows"]}; C, M = by(D / "cuts.json"), by(D / "methods.json"); ALL = "DBLP-Scholar"; S = [s for w, s in C if w == ALL]; assert len(S) == 5 and len(C) == 10 and len(M) == 12
first = {r["score"]: r["rows"]["cut, mixed"]["calls"] for r in json.loads((Q / "more.json").read_text())["rows"] if r["workload"] == ALL and r["key"] == "name"}
low = {f"{m}, {s}": M[ALL, s]["rows"][f"{m}, overall"]["low"] for m in ("SUPG", "BARGAIN") for s in S}; missed = {f"{m}, {s}": M[ALL, s]["rows"][f"{m}, overall"]["overall_missed"] for m in ("SUPG", "BARGAIN") for s in S}
perfect = {m: M[ALL, "perfect"]["rows"][f"{m}, overall"]["low"] for m in ("SUPG", "BARGAIN")}; cut = {f"{w}, {s}": r["rows"]["cut, mixed"]["low"] for (w, s), r in C.items()}; one = {s: C[ALL, s]["rows"]["cut, mixed"]["calls"] for s in S}
scan = {s: one[s] / C[ALL, s]["scan"] for s in S}; bar = {f: {s: one[s] / C[ALL, s]["rows"][f"BARGAIN, x{f}"]["calls"] for s in S} for f in ("0.25", "0.5", "1", "2", "4")}; wins = {f: sum(v < 1 for v in r.values()) for f, r in bar.items()}; whole = {s: one[s] / first[s] for s in S}
J = {"H1": {"supported": min(low.values()) > .5 and max(missed.values()) <= .05, "short": low, "overall target missed": missed}, "H2": {"supported": min(perfect.values()) > .5, "short": perfect}, "H3": {"supported": max(cut.values()) <= .05, "short": cut},
     "H4": {"supported": sum(v <= .5 for v in scan.values()) >= 4 and float(np.median(list(scan.values()))) <= .25, "of a scan": scan, "median": float(np.median(list(scan.values())))}, "H5": {"supported": wins["1"] >= 4 and min(wins.values()) >= 3, "cheaper": wins, "ratio": bar}, "H6": {"supported": sum(v < 1 for v in whole.values()) >= 4, "ratio": whole}}
(D / "judgement.json").write_text(json.dumps(J, indent=1)); print(json.dumps(J, indent=1))
