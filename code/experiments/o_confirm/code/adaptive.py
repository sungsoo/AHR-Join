#!/usr/bin/env python3
"""BARGAIN-A aimed at the residual with the candidates of experiment 19, five orders and five label budgets. Written after the verdict of the plan (its H7 failed): a description, not a test.

    python adaptive.py FOLDER_OF_PAIRS_FILES OUTPUT.json          (about two minutes)

FOLDER_OF_PAIRS_FILES also holds orders.json, which gives our label budget for each case.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import run_o_confirm as o  # noqa: E402

lm, y, z, dz = o.lm, o.y, o.z, o.dz
ORDERS, BUDGETS, REPS, SEED = ("trigram", "tfidf", "jaccard", "neural", "learned"), (.1, .25, .5, 1, 2), 200, 2302


def block(job):
    root, row, name = job; Q = dict(np.load(root / f"pairs_{row['case']}.npz")); Q["easy"] = np.zeros(len(Q["similarity"]), bool); c = lm.Residual(Q, Q["similarity"] if name == "learned" else Q[name]); rng = np.random.default_rng([SEED, list(o.CASES).index(row["case"]), ORDERS.index(name)])
    u = y.Whole(c.n0, c.rank, np.maximum(c.sim, 0), 0, 0); L = len(u.a); place = np.sort(u.partner[c.has]); out = {"case": row["case"], "order": name, "partners": c.N, "scan": row["scan"], "budget": row["budget"], "rows": {}}
    for f in BUDGETS:
        s1 = int(round(f * row["budget"])); r, inside, paid = [], [], []
        for _ in range(REPS):
            s = dz.Search(L, lambda t: u.full[u.o[t]].astype(float), s1, rng, z.ALPHA); d, a = s.region(); S = rng.integers(0, d, max(0, s1 - len(s.seen))); pos = S[u.full[u.o[S]]]; t = z.threshold(pos, alpha=z.ALPHA / 2 + a) if len(pos) else None
            got, ask, lab, done = u.verify(d if t is None else t + 1, u.o[np.r_[S, np.fromiter(s.seen, int, len(s.seen))].astype(int)]); r.append((got[c.has].mean(), lab + ask + int(c.asked[~done].sum()) + c.key_calls)); inside.append(np.searchsorted(place, d) / c.N); paid.append(lab)
        out["rows"][str(f)] = lm.told(r) | {"partners_in_region": float(np.mean(inside)), "labels_paid": float(np.mean(paid))}
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1]); rows = json.loads((root / "orders.json").read_text())["rows"]
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(block, [(root, r, n) for r in rows for n in ORDERS]))
    Path(sys.argv[2]).write_text(json.dumps({"runs": REPS, "seed": SEED, "rows": out}, indent=1))
    for r in out:
        print(f"{r['case']:18s} {r['order']:8s}", *(f"x{f}: {100 * v['low']:5.1f}% {v['calls'] / r['scan']:.2f} {v['partners_in_region']:.3f} |" for f, v in r["rows"].items()))
