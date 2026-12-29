#!/usr/bin/env python3
"""Description only, after the verdicts of plan 18 (asked for by simulated reviews of round 38): from the stored answers alone,
(1) two rules for a model as the verifier of a complete scan, the first yes in the order of the similarity or the most probable yes of all candidates, over 25 thresholds on the probability of yes;
(2) how many of the candidates that a model confirms wrongly belong to queries for which the reference lists no partner above the floor.

    python rules.py --answers ../../../../results/l_confirm --output DIR            writes DIR/rules.json (seconds)
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

CASES, MODELS = ("scholar", "acm", "abt"), ("qwen2.5_7b-instruct", "llama3.1_8b"); LEVELS = (.01, .02, .05, *(round(.05 * i, 2) for i in range(2, 20)), .98, .99)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--answers", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args(); rows = []
    if (a.output / "rules.json").exists():
        sys.exit("rules.json exists")
    for c in CASES:
        q = np.load(a.answers / f"questions_{c}.npz"); keep = ~q["easy"]; who, sim, partner = q["query"][keep], q["similarity"][keep], q["partner"][keep]; N = len(np.unique(who[partner])); known = np.isin(who, who[partner])
        for m in MODELS:
            p = np.load(a.answers / f"answers_{m}_{c}.npz")["p"][keep]; yes = p[:, 0] / np.maximum(p.sum(1), 1e-12); false = (p[:, 0] > p[:, 1]) & ~partner; out = {"case": c, "model": m, "partners": N, "wrongly confirmed": int(false.sum()), "of these without a partner in the reference": int((false & ~known).sum()), "rules": []}
            for t in LEVELS:
                e = {"threshold": t}
                for rule, value in (("first yes", sim), ("most probable yes", yes)):
                    ok = np.flatnonzero(yes > t if t != .5 else p[:, 0] > p[:, 1]); o = ok[np.lexsort((ok, -sim[ok], -value[ok], who[ok]))]; first = o[np.r_[True, who[o][1:] != who[o][:-1]]] if len(o) else o; right = int(partner[first].sum()); e[rule] = {"recall": right / N, "wrong": 1 - right / max(1, len(first))}
                out["rules"].append(e)
            rows.append(out); half = next(e for e in out["rules"] if e["threshold"] == .5); print(c, m, out["wrongly confirmed"], out["of these without a partner in the reference"], half, "best recall with <= 5% wrong:", max([e[r]["recall"] for e in out["rules"] for r in ("first yes", "most probable yes") if e[r]["wrong"] <= .05], default=None))
    a.output.mkdir(parents=True, exist_ok=True); (a.output / "rules.json").write_text(json.dumps({"rows": rows}, indent=1))


if __name__ == "__main__":
    main()
