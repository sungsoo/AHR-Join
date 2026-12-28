#!/usr/bin/env python3
"""Verdicts H1 to H4 of r_confirm. Criteria: the locked plan.toml."""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "c1_confirm" / "code"))
from analyze_c1_confirm import ci, holm_levels, p_mean  # noqa: E402


def judge(st, ab, full, alpha=.05):
    by = lambda k: [s[k] for s in ab if k in s]
    arr = lambda rows, f: np.array([np.nan if (v := f(r)) is None else v for r in rows], float)
    gap = lambda r: r["n100"]["ahr"]["decidable"] - r["n100"]["slack"]["decidable"]
    d = {k: arr(by(k), gap) for k in "AB"}
    eq = arr(st, lambda s: gap(s["pi80"]))
    cost = arr(st, lambda s: s["natural"]["rule"]["ahr"]["cost"])
    vio = {"rule/natural": arr(st, lambda s: s["natural"]["rule"]["ahr"]["below"]), "rule/all": arr(full, lambda s: s["all"]["rule"]["ahr"]["below"]),
           "cap10/natural": arr(st, lambda s: s["natural"]["n100"]["cap10"]["below"])}
    for k in "AB":
        vio[f"rule/{k}"] = arr(by(k), lambda r: r["rule"]["ahr"]["below"]); vio[f"cap10/{k}"] = arr(by(k), lambda r: r["n100"]["cap10"]["below"])

    def p(v, m, side):   # no spread: the t test is undefined, so the side of the criterion decides
        if np.isnan(v).any():
            return 1.0
        if np.std(v) == 0:
            return 0.0 if (v[0] < m if side == "less" else v[0] > m if side == "greater" else v[0] != m) else 1.0
        return p_mean(v, m, side)
    raw = {"H1": max(p(v, 0, "two") for v in d.values()), "H2": max(p(eq, .01, "less"), p(-eq, .01, "less")),
           "H3": p(cost, .5, "less"), "H4": max(p(v, .05, "less") for v in vio.values())}
    holm = holm_levels(raw, alpha); lv = {h: 1 - v["level"] for h, v in holm.items()}
    iv = lambda v, h: [float(v.mean())] * 2 if np.std(v) == 0 else ci(v, lv[h])
    est = lambda v, h: {"mean": float(v.mean()), "ci": iv(v, h)}
    rej = {h: bool(holm[h]["rejected"]) for h in holm}
    sup = {"H1": rej["H1"] and all(v.mean() >= .05 and iv(v, "H1")[0] > 0 for v in d.values()),
           "H2": rej["H2"] and -.01 < iv(eq, "H2")[0] and iv(eq, "H2")[1] < .01,
           "H3": rej["H3"] and iv(cost, "H3")[1] <= .5, "H4": rej["H4"] and all(iv(v, "H4")[1] <= .05 for v in vio.values())}
    return {"holm": holm, "supported": {k: bool(v) for k, v in sup.items()},
            "estimates": {"H1": {k: est(v, "H1") for k, v in d.items()}, "H2": est(eq, "H2"), "H3": est(cost, "H3"),
                          "H4": {k: est(v, "H4") for k, v in vio.items()}}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path); a = ap.parse_args()
    x = {k: json.loads((a.folder / f"{k}.json").read_text()) for k in ("statements", "chemistry", "full")}
    lock = json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]
    assert all(v["mode"] == "confirm" and v["plan_sha256"] == lock for v in x.values())
    assert [len(v["per_seed"]) for v in x.values()] == [20, 40, 8]
    out = judge(*(v["per_seed"] for v in x.values()))
    (a.folder / "judgement.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
