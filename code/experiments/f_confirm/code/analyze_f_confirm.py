"""python analyze_f_confirm.py DIR   judges the hypotheses of plan 21 from DIR/movies.json and DIR/pilot.json and writes DIR/judgement.json"""
import json, sys
from pathlib import Path

D = Path(sys.argv[1]); d = json.loads((D / "movies.json").read_text()); p = json.loads((D / "pilot.json").read_text()); assert d["plan_sha256"] == p["plan_sha256"]
R = {(r["part"], r["select"]): r for r in d["rows"]}; assert len(R) == 6; parts, floors = ("fresh", "all"), ("fields5", "fields4"); name = lambda a, f: f"{a}, {f}"
more = {a: R[a, "fields5"]["partners"] / R[a, "learned"]["partners"] for a in parts}; price = {a: R[a, "fields5"]["one cut"]["calls"] / R[a, "learned"]["one cut"]["calls"] for a in parts}
share = {a: d["reach"][a]["fields4"]["that share a word"] / d["reach"][a]["share a word"] for a in parts}; low = {name(a, f): R[a, f]["one cut"]["low"] for a in parts for f in floors}
u = {t: {name(a, f): R[a, f]["published"][f"BARGAIN-U, {t}"]["low"] for a in parts for f in floors} for t in ("overall", "residual")}; shown = {a: p["movies"][a]["fields5"]["shown"] for a in parts}; rest = {k: v["shown"] for k, v in p["other tasks"].items()}; assert len(rest) == 8
J = {"H1": {"supported": min(more.values()) >= 1.5 and max(price.values()) <= 1.1, "partners": more, "questions": price}, "H2": {"supported": min(share.values()) >= .8, "held of those that share a word": share}, "H3": {"supported": max(low.values()) <= .05, "short": low},
     "H4": {"supported": min(u["overall"].values()) > .05 and max(u["residual"].values()) <= .05, "short": u}, "H5": {"supported": min(shown.values()) >= .9, "shown": shown}, "H6": {"supported": max(rest.values()) <= .05, "shown": rest}}
(D / "judgement.json").write_text(json.dumps(J, indent=1) + "\n"); print(json.dumps(J, indent=1))
