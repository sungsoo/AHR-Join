#!/usr/bin/env python3
"""Verdicts H1 to H3 of t_confirm (experiment 9). Criteria: the locked plan.toml."""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "g_confirm" / "code"))
from analyze_g_confirm import verdicts  # noqa: E402

RULES = ("no_enol", "hetero", "score")


def judge(ch, st):
    full = {k: [r["all"]["rule"] for r in ch if r["workload"] == "all" and r["rule"] == k] for k in RULES}
    gap = lambda r: r["ahr"]["got_decidable"] - r["slack"]["got_decidable"]
    return verdicts({"H1": (.01, {k: [gap(r) for r in v] for k, v in full.items()}),
                     "H2": (.95, {k: [r["slack"]["got_all"] for r in v] for k, v in full.items()}),
                     "H3": (.01, {"pi90": [gap(s["pi90"]["n100"]) for s in st]})})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("folder", type=Path); a = ap.parse_args()
    x = {k: json.loads((a.folder / f"{k}.json").read_text()) for k in ("chemistry", "statements")}
    lock = json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]
    assert all(v["mode"] == "confirm" and v["plan_sha256"] == lock for v in x.values()) and [len(v["per_seed"]) for v in x.values()] == [8 * 4 + 20 * 2, 20]
    out = judge(*(v["per_seed"] for v in x.values())); (a.folder / "judgement.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
