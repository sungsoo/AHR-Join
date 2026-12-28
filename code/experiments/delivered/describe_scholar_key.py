#!/usr/bin/env python3
"""DBLP-Scholar with a stronger use of the title. Descriptive, asked for in review after the results were seen.

title         the title alone as the exact key (the paper uses title and year)
loose_title   title and year first; then the title alone as a loose key: the oracle confirms at most three records with the same title

    python describe_scholar_key.py --pairs DIR --output scholar_key.json
"""
import argparse, json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_delivered as d  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    left, right, partners = d.rn.load(a.pairs, "DBLP-Scholar"); path = a.pairs / "dblp_scholar"
    title = [{r["id"]: " ".join(d.rn.words(r["title"])) for r in d.rn.read(path / f"table{x}.csv")} for x in "AB"]
    out = {"status": "descriptive, after the results", "no_year": float(np.mean([d.rn.year_of(r["year"]) is None for r in d.rn.read(path / "tableB.csv")])), "keys": {}}
    alone = [[(r[0], (t[r[0]],) if t[r[0]] else None, r[2]) for r in x] for x, t in zip((left, right), title)]
    for name, (L, Q) in {"title, year": (left, right), "title": alone}.items():
        w = d.KWorkload(d.rn.profile(L, Q, partners)); e = d.evaluate(w, None, np.random.default_rng([901, 41]), 100, 500)["ahr"]
        out["keys"][name] = {"exact": int(w.n_exact), "exact_wrong": int(w.n_exact - w.ex_ok), "share": float(w.ex_pos / (w.ex_pos + w.pos)), "correct_share": float(w.ex_ok / (w.ex_pos + w.pos)),
                             "partners": int(w.has.sum()), "n100": {k: e[k] for k in ("certified_rate", "got_all", "below_got", "calls")}}
    same, uses, calls, found = defaultdict(list), Counter(r[1] for r in left if r[1]), 0, 0
    for r in left:
        same[title[0][r[0]]].append(r[0])
    for r in right:
        if r[1] and uses.get(r[1]) == 1:
            continue
        for x in same.get(title[1][r[0]], [])[:3] if title[1][r[0]] else []:
            calls += 1
            if x in partners.get(r[0], ()):
                found += 1; break
    out["loose_title"] = {"calls": calls, "found": found}
    a.output.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
