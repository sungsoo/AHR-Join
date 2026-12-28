#!/usr/bin/env python3
"""Verdicts H1 to H5 of s_confirm (experiment 10). Criteria: the locked plan.toml."""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "g_confirm" / "code"))
from analyze_g_confirm import verdicts  # noqa: E402

BASE = dict(goal=.95, z0=.10, gap=.01)
is_base = lambda r: all(r[k] == v for k, v in BASE.items())


def judge(x):
    """verdicts() asks whether a mean exceeds a criterion, so upper criteria enter with the opposite sign"""
    full = lambda sim, key: [r for r in x["full"] if (r["similarity"], r["key"]) == (sim, key)]
    gap = lambda r: r["eq5"]["ahr"]["decidable_recall"] - r["eq5"]["slack"]["decidable_recall"]
    calls = lambda r, n: r[n]["ahr"]["calls"]
    stat = [r for r in x["fields"] if r["workload"] == "statements" and is_base(r)]; scholar = next(r for r in x["natural"] if r["workload"] == "DBLP-Scholar" and is_base(r))
    model = next(r for r in x["natural"] if r["workload"].endswith("model number") and is_base(r))
    ratio = lambda r: calls(r, "pattern") / min(calls(r, "eq5"), calls(r, "n100"))
    wrong = {}
    for r in x["chemistry"] + x["full"] + x["forms"] + [r for r in x["fields"] if r["goal"] == .95]:
        if r["status"] == "sampled":
            wrong.setdefault("|".join(str(r.get(k, "")) for k in ("workload", "similarity", "key", "generator", "z0", "gap")), []).append(-r["pattern"]["ahr"]["wrong"])
    short = {k: len(v) for k, v in wrong.items() if len(v) < 8}
    out = verdicts({"H1": (-.02, {"full": [-gap(r) for r in full("skeleton", "standard")]}), "H2": (-.05, {"full": [-a["partners"] / b["partners"] for a, b in zip(full("skeleton", "skeleton"), full("skeleton", "standard"), strict=True)]}),
                    "H3": (-1.25, {"statements": [-ratio(r) for r in stat], "chemistry": [-ratio(r) for r in full("paper", "standard")]}),
                    "H5": (.02, {"Abt-Buy": [int(k) / model["partners"] for k, v in model["pattern"]["more_partners"].items() for _ in range(v)]}),
                    "H4": (-.05, {k: v for k, v in wrong.items() if k not in short})})
    level = 1 - out["holm"]["H4"]["level"]; nat = {}
    for r in x["natural"]:
        if r["goal"] == .95 and r["status"] == "sampled":
            k = round(r["pattern"]["ahr"]["wrong"] * 2000); nat[f"{r['workload']}|{r['z0']}|{r['gap']}"] = {"rate": k / 2000, "upper": float(beta.ppf(level, k + 1, 2000 - k))}
    out["natural"] = {"DBLP-Scholar_call_ratio": ratio(scholar), "wrong": nat}
    out["supported"]["H3"] &= ratio(scholar) <= 1.25; out["supported"]["H4"] &= all(v["upper"] <= .05 for v in nat.values())
    out["too_few_seeds_for_an_interval"] = short; out["note"] = "Criteria with an upper limit are stored with the opposite sign."
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("folder", type=Path); a = ap.parse_args()
    x = {k: json.loads((a.folder / f"{k}.json").read_text()) for k in ("chemistry", "full", "forms", "fields", "natural")}; lock = json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]
    assert all(v["mode"] == "confirm" and v["plan_sha256"] == lock for v in x.values())
    assert {k: len(v["per_seed"]) for k, v in x.items()} == {"chemistry": 240, "full": 32, "forms": 48, "fields": 20 * 16, "natural": 35}
    out = judge({k: v["per_seed"] for k, v in x.items()}); (a.folder / "judgement.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "estimates"}, indent=1)); print(json.dumps({k: out["estimates"][k] for k in ("H1", "H2", "H3")}, indent=1))
