#!/usr/bin/env python3
"""Verdicts H1 to H3 of g_confirm (experiment 8). Criteria: the locked plan.toml."""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "c1_confirm" / "code"))
from analyze_c1_confirm import ci, holm_levels, p_mean  # noqa: E402


def verdicts(cases, alpha=.05):
    """cases: hypothesis -> (criterion, {case: one value per seed}); every case must exceed the criterion"""
    p = lambda v, m: 1.0 if np.isnan(v).any() else float(v[0] <= m) if np.std(v) == 0 else p_mean(v, m, "greater")
    cases = {h: (m, {k: np.array(v, float) for k, v in c.items()}) for h, (m, c) in cases.items()}
    holm = holm_levels({h: max(p(v, m) for v in c.values()) for h, (m, c) in cases.items()}, alpha); sup, ests = {}, {}
    for h, (m, c) in cases.items():
        est = {k: {"mean": float(v.mean()), "ci": [float(v.mean())] * 2 if np.std(v) == 0 else list(map(float, ci(v, 1 - holm[h]["level"]))), "seeds": len(v)} for k, v in c.items()}
        sup[h] = bool(holm[h]["rejected"] and all(e["ci"][0] >= m for e in est.values())); ests[h] = est if len(est) > 1 else next(iter(est.values()))
    return {"holm": holm, "supported": sup, "criteria": {h: m for h, (m, _) in cases.items()}, "estimates": ests}


def judge(st, ch):
    ratio = lambda r, k: r[k]["calls"] / r["residual"]["calls"]
    return verdicts({"H1": (1.25, {"natural": [ratio(s["natural"], "overall0.99") for s in st]}),
                     "H2": (.05, {"pi90": [s["pi90"]["residual"]["recall"] - s["pi90"]["overall0.98"]["recall"] for s in st]}),
                     "H3": (1.25, {k: [s[k]["supg_whole"]["score_formulas"]["calls"] / s[k]["supg_whole"]["ahr"]["calls"] for s in ch if k in s] for k in "AB"})})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("folder", type=Path); a = ap.parse_args()
    x = {k: json.loads((a.folder / f"{k}.json").read_text()) for k in ("statements", "chemistry")}
    lock = json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]
    assert all(v["mode"] == "confirm" and v["plan_sha256"] == lock for v in x.values()) and [len(v["per_seed"]) for v in x.values()] == [20, 40]
    out = judge(*(v["per_seed"] for v in x.values())); (a.folder / "judgement.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
