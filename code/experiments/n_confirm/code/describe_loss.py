#!/usr/bin/env python3
"""What the partners are that a limit of one candidate loses on DBLP-ACM. Descriptive, added after the results were seen.

A residual query is called *shared* if at least two DBLP records carry its normalised title and year (recurring columns,
editorials), and *single* otherwise. The label needs no reference link.
    python describe_loss.py --data DIR --result n_confirm.json --output natural_loss.json
"""
import argparse, json
from collections import Counter
from pathlib import Path

import numpy as np

from run_n_confirm import KWorkload, T0, load, profile

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--data", "--result", "--output"):
        ap.add_argument(x, type=Path, required=True)
    a = ap.parse_args()
    left, right, partners = load(a.data, "DBLP-ACM"); w = KWorkload(profile(left, right, partners))
    count = Counter(r[1] for r in left if r[1]); shared = np.array([count.get(right[i][1], 0) > 1 for i in w.res])
    run = next(p for p in json.loads(a.result.read_text())["pairs"] if p["pair"] == "DBLP-ACM")["rule"]; out = {"status": "descriptive, after the results"}
    for lab, m in (("shared", w.has & shared), ("single", w.has & ~shared)):
        hit = {k: float(w.at_k(T0, k)[0][m].mean()) for k in (0, 1, 2, 3, 5, 10, 20, 50)}
        mean = lambda q: float(sum(hit[int(k)] * c for k, c in run[q]["limits"].items()) / sum(run[q]["limits"].values()))
        out[lab] = {"partners": int(m.sum()), "not_first": int((m & (w.rank > 0)).sum()), "ahr": mean("ahr"), "slack": mean("slack"), "recall_at": hit}
    out["check"] = {q: sum(out[l][q] * out[l]["partners"] for l in ("shared", "single")) / int(w.has.sum()) - run[q]["all"] for q in ("ahr", "slack")}
    a.output.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
