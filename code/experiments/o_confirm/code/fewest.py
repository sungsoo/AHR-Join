#!/usr/bin/env python3
"""After the verdict of experiment 19 (descriptive): let the score with the fewest candidates above its floor select, a count that costs no question, and let trigrams order.

    python fewest.py --data PAIRS --vectors WORKFOLDER14 --profiles P14 --free-profiles P17 --pairs PAIRS19 --output FILE

The rule keeps the learned score in six of the eight tasks (experiment 19 has their costs) and chooses the word score on Abt--Buy; the two joins there are run here with 2,000 samples.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
from scipy.stats import beta, hypergeom

import run_o_confirm as o

lm, v, y, h, q = o.lm, o.v, o.y, o.h, o.q; SEED, SCORES = 2304, ("jaccard", "tfidf", "trigram", "neural", "learned")


def words(a, key):
    """residual queries of Abt--Buy with the candidates of the word score, their trigram similarity, and the number of partners below the floor"""
    case, p = "Abt-Buy", np.load(a.profiles); g = lambda f: p[f"{case}|{key}|{f}"]; left, right, partners, *_ = v.load(a.data, case); pos = {r[0]: j for j, r in enumerate(left)}; res = np.flatnonzero(~g("exact")); n0 = g("tfidf|n0")[res]; who, sim = lm.listing(a.data, a.vectors, case, key, "tfidf"); assert len(who) == n0.sum()
    query = np.repeat(res, n0); own = {j: {pos[t] for t in partners.get(right[j][0], ())} for j in res}; truth = np.array([l in own[j] for l, j in zip(who, query)]); sc = v.Scorer(left, h.vectors(a.vectors, f"{case}_L", len(left))); vr = h.vectors(a.vectors, f"{case}_R", len(right)); tri = np.zeros(len(who))
    for b in range(0, len(res), v.CHUNK):
        part = res[b:b + v.CHUNK]; s = sc.base([right[i] for i in part], vr[part])[0]["trigram"]; w = np.flatnonzero((query >= part[0]) & (query <= part[-1])); tri[w] = s[np.searchsorted(part, query[w]), who[w]]
    Q = {"easy": np.zeros(len(who), bool), "n0": n0, "similarity": sim, "partner": truth, "asked": g("asked")[res], "key_calls": int(g("asked")[g("exact")].sum()), "exact_right": int((g("exact") & g("right")).sum()), "exact_wrong": int((g("exact") & ~g("right")).sum())}
    return Q, tri, sum(len(own[j]) > 0 for j in res)


def one_cut(Q, score, i):
    base = Q["similarity"]; c0 = lm.Residual(Q, base); rng = np.random.default_rng([SEED, i]); c = lm.Residual(Q, score); O = lm.Cut(c, lm.spread(c, base)); r = []
    for _ in range(o.REPS):
        n, drawn = c0.draw(rng); vis = np.zeros(c.W, bool); vis[drawn] = True; r.append(O.deliver("mixed", q.cut(O.partner["mixed"][drawn[c.has[drawn]]], n), vis))
    return {"partners": c.N, "scan": int(c0.scan.sum()) + c0.key_calls, "runs": o.REPS, "low": float(np.mean([t[0] < q.GOAL for t in r])), "calls": float(np.mean([t[1] for t in r]))}, [t[0] * c.N for t in r]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("data", "vectors", "profiles", "free-profiles", "pairs", "output"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args(); P, F = np.load(a.profiles), np.load(a.free_profiles); counts, runs = [], []
    for tag, (case, key) in o.CASES.items():
        p = F if key == "free" else P; res = ~p[f"{case}|{key}|exact"]; n = {s: int(p[f"{case}|{key}|{s}|n0"][res].sum()) for s in SCORES}; assert n["learned"] == len(np.load(a.pairs / f"pairs_{tag}.npz")["partner"]); counts.append({"case": tag, "pairs above the floor": n, "fewest": min(n, key=n.get)}); print(counts[-1])
    assert {z["case"]: z["fewest"] for z in counts if z["fewest"] != "learned"} == {"abt_first": "tfidf", "abt_further": "tfidf"}
    for i, (tag, key) in enumerate((("abt_first", "name"), ("abt_further", "rare"))):
        Q, tri, every = words(a, key); r, found = one_cut(Q, tri, i); runs.append({"case": tag, "candidates": "tfidf", "order": "trigram", "all residual partners": every} | r | {"low_all": float(np.mean(np.array(found) < q.GOAL * every - 1e-9))}); print(runs[-1])
    a.output.write_text(json.dumps({"seed": SEED, "counts": counts, "runs": runs}, indent=1) + "\n")
