#!/usr/bin/env python3
"""Verdicts H1 to H3 of n_confirm. Criteria: the locked plan.toml. An exhaustive pair has no certificate, recall 1 and cost 1."""
import argparse, json
from pathlib import Path

from scipy.stats import beta, binom, norm


def judge(pairs, alpha=.05):
    s = {p["pair"]: p["rule"] for p in pairs}; ex = {k for k, v in s.items() if v["status"] == "exhaustive"}
    bad = {k: (0, 1) if k in ex else (v["ahr"]["below_count"], v["reps"]) for k, v in s.items()}
    p1 = max(0.0 if k in ex else float(binom.cdf(x, n, .05)) for k, (x, n) in bad.items())
    gap = {k: 0.0 if k in ex else v["ahr"]["all"] - v["slack"]["all"] for k, v in s.items()}
    cost = {k: (1.0, 0.0) if k in ex else (v["ahr"]["cost"], v["ahr"]["cost_sd"] / v["reps"] ** .5) for k, v in s.items()}
    p3 = max((1.0 if m > .5 else 0.0) if se == 0 else float(norm.cdf((m - .5) / se)) for m, se in cost.values())
    order = sorted((("H1", p1), ("H3", p3)), key=lambda x: x[1]); level, open_ = {}, True     # H2 has no test: a mean over fixed data
    for i, (h, p) in enumerate(order):
        a = alpha / (3 - i); open_ = open_ and p <= a; level[h] = (a, open_)
    a1, a3 = level["H1"][0], level["H3"][0]
    up1 = {k: None if k in ex else float(beta.ppf(1 - a1, x + 1, n - x)) for k, (x, n) in bad.items()}
    up3 = {k: m + float(norm.ppf(1 - a3)) * se for k, (m, se) in cost.items()}
    return {"supported": {"H1": level["H1"][1] and all(v is None or v <= .05 for v in up1.values()), "H2": any(v >= .05 for v in gap.values()),
                          "H3": level["H3"][1] and all(v <= .5 for v in up3.values())},
            "estimates": {"H1": {k: {"rate": bad[k][0] / bad[k][1], "upper": up1[k]} for k in s},
                          "H2": {k: {"difference": v, "label": "loss" if v >= .05 else "none" if abs(v) < .01 else "small"} for k, v in gap.items()},
                          "H3": {k: {"mean": cost[k][0], "upper": up3[k]} for k in s}}, "exhaustive": sorted(ex)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("result", type=Path); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    d = json.loads(a.result.read_text()); assert d["plan_sha256"] == json.loads((Path(__file__).resolve().parents[1] / "plan.lock.json").read_text())["sha256"] and len(d["pairs"]) == 4
    out = judge(d["pairs"]); a.output.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
