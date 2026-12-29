#!/usr/bin/env python3
"""python analyze_m_confirm.py DIR   judges the hypotheses of plan 20 from DIR/movies.json and writes DIR/judgement.json"""
import json, sys
from pathlib import Path

D = Path(sys.argv[1]); R = {(r["select"], r["order"]): r for r in json.loads((D / "movies.json").read_text())["rows"]}; assert len(R) == 7
one = [(s, s) for s in ("jaccard", "tfidf", "trigram", "learned")]; two = ("learned", "trigram"); five = one + [two]; name = lambda k: k[0] if k[0] == k[1] else " + ".join(k); P = lambda k, m: R[k]["published"][m]
low = {name(k): r["one cut"]["low"] for k, r in R.items()}; over = {m: {name(k): (P(k, f"{m}, overall")["low"], P(k, f"{m}, overall")["overall_missed"]) for k in five} for m in ("BARGAIN-U", "SUPG")}; res = {m: {name(k): P(k, f"{m}, residual")["low"] for k in five} for m in ("BARGAIN-U", "SUPG", "BARGAIN-A")}
save = {s[0]: R[s]["one cut"]["calls"] / R[s]["scan"] for s in one[:3]}; cost = {name(k): R[k]["one cut"]["calls"] for k in five}; below = {k[0]: R[k]["below the floor"] / R[k]["residual partners, all"] for k in one}
gap = {name(k): (R[k]["predicted short, exact test"], P(k, "exact test, overall")["selected_low"]) for k in five} | {"perfect": (R[two]["predicted short, exact test, perfect"], P(two, "exact test, overall, perfect")["selected_low"])}; perfect = P(two, "BARGAIN-U, overall, perfect")["low"]
J = {"H1": {"supported": max(low.values()) <= .05, "short": low},
     "H2": {"supported": all(l > .05 for l, _ in over["BARGAIN-U"].values()) and sum(l > .05 for l, _ in over["SUPG"].values()) >= 3 and all(m <= .05 for v in over.values() for _, m in v.values()), "short, overall target missed": over},
     "H3": {"supported": all(l <= .05 for m in ("BARGAIN-U", "SUPG") for l in res[m].values()), "short": {m: res[m] for m in ("BARGAIN-U", "SUPG")}}, "H4": {"supported": any(l > .05 for l in res["BARGAIN-A"].values()), "short": res["BARGAIN-A"]},
     "H5": {"supported": max(save.values()) <= .5, "one cut / scan": save}, "H6": {"supported": all(cost[name(two)] < cost[s[0]] for s in one), "questions": cost}, "H7": {"supported": below["learned"] > .05 and below["learned"] > below["trigram"], "share below the floor": below},
     "H8": {"supported": all(abs(a - b) <= .1 for a, b in gap.values()), "predicted, simulated": gap}, "H9": {"supported": perfect > .05, "short": perfect}}
(D / "judgement.json").write_text(json.dumps(J, indent=1) + "\n"); print(json.dumps(J, indent=1))
