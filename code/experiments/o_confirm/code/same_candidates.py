#!/usr/bin/env python3
"""After the verdict of experiment 19 (descriptive): the orders of the two language models against string orders of exactly the same candidate pairs, one cut, a correct verifier.

    python same_candidates.py --data PAIRS --vectors WORKFOLDER14 --models MODELS --pairs PAIRS19 --output FILE

MODELS: results/l_confirm (candidates and answers of experiment 18); PAIRS19: results/o_confirm (candidates of the learned score). Two sets of candidates: all that experiment 18 asked about (three cases), and on DBLP--ACM the shorter list of the learned score, which those answers cover completely.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np

import run_o_confirm as o

lm, v, h, q = o.lm, o.v, o.h, o.q
SEED, STRINGS = 2303, ("jaccard", "tfidf", "trigram")


def strings(a, tag, Q):
    """string similarities of the candidate pairs of experiment 18"""
    case = lm.CASES[tag][0]; left, right, *_ = v.load(a.data, case); sc = v.Scorer(left, h.vectors(a.vectors, f"{case.split(',')[0]}_L", len(left))); full = v.load(a.data, case.split(",")[0])[1]; at = {r[0]: i for i, r in enumerate(full)}; vr = h.vectors(a.vectors, f"{case.split(',')[0]}_R", len(full))
    m = ~Q["easy"]; query, who = Q["query"][m], Q["left"][m]; out = {s: np.zeros(len(query)) for s in STRINGS}; ids = np.unique(query)
    for b in range(0, len(ids), v.CHUNK):
        part = ids[b:b + v.CHUNK]; s = sc.base([right[i] for i in part], vr[[at[right[i][0]] for i in part]])[0]; w = np.flatnonzero((query >= part[0]) & (query <= part[-1])); row = np.searchsorted(part, query[w])
        for n in STRINGS:
            out[n][w] = s[n][row, who[w]]
    own = lm.CASES[tag][2]; assert own == "learned" or np.allclose(out[own], Q["similarity"][m], atol=1e-6); return out


def compare(Q, scores, i):
    base = Q["similarity"][~Q["easy"]]; c0 = lm.Residual(Q, base); rng = np.random.default_rng([SEED, i]); D = [c0.draw(rng) for _ in range(o.REPS)]; out = {}
    for name, score in scores.items():
        c = lm.Residual(Q, score); O = lm.Cut(c, lm.spread(c, base)); r = []
        for n, drawn in D:
            vis = np.zeros(c.W, bool); vis[drawn] = True; r.append(O.deliver("mixed", q.cut(O.partner["mixed"][drawn[c.has[drawn]]], n), vis))
        out[name] = {"low": float(np.mean([t[0] < q.GOAL for t in r])), "calls": float(np.mean([t[1] for t in r]))}
    return {"partners": c0.N, "pairs": int(len(base)), "runs": o.REPS, "orders": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("data", "vectors", "models", "pairs", "output"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args(); rows = []; stored = {z["case"]: z for z in json.loads((a.models / "models.json").read_text())["rows"]}
    for i, tag in enumerate(lm.CASES):
        Q = dict(np.load(a.models / f"questions_{tag}.npz")); m = ~Q["easy"]; S = strings(a, tag, Q); P = {k: np.load(a.models / f"answers_{lm.plain(k)}_{tag}.npz")["p"][m] for k in lm.MODELS}; M = {k: (p[:, 0] + 1e-12) / (p.sum(1) + 2e-12) for k, p in P.items()}
        rows.append({"case": tag, "candidates": "of experiment 18 (" + lm.CASES[tag][2] + ")"} | compare(Q, S | M, i))
        for k in lm.MODELS:
            print(tag, k, rows[-1]["orders"][k], "stored:", stored[tag]["models"][k]["order"]["calls"])
        if tag == "acm":                                                                   # the learned score's candidates of the same queries
            L = dict(np.load(a.pairs / "pairs_acm_first.npz")); L["easy"] = np.zeros(len(L["similarity"]), bool); left_of = {(x, y): j for j, (x, y) in enumerate(zip(Q["query"][m], Q["left"][m]))}; res = np.repeat(L["residual"], L["n0"]); at = np.array([left_of[x, y] for x, y in zip(res, L["left"])])
            assert np.array_equal(L["partner"], Q["partner"][m][at]); rows.append({"case": tag, "candidates": "of the learned score"} | compare(L, {k: w[at] for k, w in (S | M).items()}, 10 + i))
    a.output.write_text(json.dumps({"seed": SEED, "rows": rows}, indent=1) + "\n")
    for r in rows:
        t = r["orders"]; print(r["case"], r["candidates"], r["partners"], r["pairs"], {k: (round(w["calls"]), w["low"]) for k, w in t.items()})
