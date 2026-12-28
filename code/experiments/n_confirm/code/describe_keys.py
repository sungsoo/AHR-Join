#!/usr/bin/env python3
"""DBLP-ACM with a looser and a stricter exact key. Descriptive, asked for in review after the results were seen.

    python describe_keys.py --data DIR --output natural_keys.json
"""
import argparse, json
from pathlib import Path

import numpy as np

from run_n_confirm import KWorkload, evaluate, load, profile, rule

KEYS = {"title": lambda r: r[1] and r[1][:1], "title, year": lambda r: r[1],
        "title, year, author words": lambda r: r[1] and (*r[1], tuple(sorted(r[2])))}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args(); left, right, partners = load(a.data, "DBLP-ACM"); out = {"status": "descriptive, after the results", "keys": {}}
    for i, (name, key) in enumerate(KEYS.items()):
        L, R = ([(r[0], key(r), r[2]) for r in x] for x in (left, right))
        w = KWorkload(profile(L, R, partners)); e = evaluate(w, np.random.default_rng([901, 3, i]), rule(w.n_res), 2000)
        out["keys"][name] = {"exact": w.n_exact, "exact_wrong": w.n_exact - w.ex_ok, "exact_share": float(w.ex_pos / (w.ex_pos + w.pos)), "partners": int(w.has.sum()),
                             "top1": float((w.rank[w.has] == 0).mean()), "goal": e["_goal"], "n": e["_n"], "status": e["status"],
                             **{k: {q: e[k][q] for q in ("all", "below", "certified_rate", "cost")} for k in ("ahr", "slack") if k in e}}
    a.output.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
