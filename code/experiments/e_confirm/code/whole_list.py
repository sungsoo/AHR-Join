#!/usr/bin/env python3
"""After the verdicts of experiment 22, descriptive. The planned procedure lets a pilot choose one way of selection; its guarantee covers the partners above the chosen floor only. This program counts every version against ALL residual partners, and adds a version without a choice.

    python whole_list.py --work ../../../../results/e_confirm --output whole_list.json

two scores:      the fixed setting of the paper (a learned score selects, trigrams order), no pilot
pilot:           as planned (30 partners; a way may miss 5% of them)
strict pilot:    60 partners; a way may miss none of them
whole list .4:   the candidates of all ways of the plan together; the contract covers every partner that some way holds. Order: the lists (learned, titles, fields) in turn, one pair from each, without repetition (Proposition 5); one cut
whole list .5:   the same without the lists between .4 and .5
Seed 2703, 2,000 runs on all residual queries. The locked functions of run_e_confirm.py are used unchanged. "cheapest check in hindsight": the cheapest complete search down to one floor of one score (steps of .01) that finds at least as many partners as the run finds on average; it needs the links.
"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import run_e_confirm as e

SEED, REPS = 2703, 2000


def places(d, way):
    """the order of one way over all its pairs (similarity divided by the root of the place within the query), as 0, 1, 2, ...; -1 outside"""
    s, t = way; k = d["in learned"] if s == "learned" else d[s] >= t; who, base = d["query"][k], d[s][k]; x = d["trigram"][k] if s == "learned" else base; m = len(who); o = np.lexsort((-base, -x, who)); n0 = np.bincount(who, minlength=d["W"]); place = np.empty(m, int); place[o] = np.arange(m) - (np.cumsum(n0) - n0)[who[o]]
    r = np.empty(m, int); r[np.lexsort((np.arange(m), -base, -x / np.sqrt(place + 1)))] = np.arange(m); out = np.full(len(k), -1); out[k] = r; return out


class Together(e.Way):
    """the union of several lists, one pair from each in turn"""
    def __init__(self, d, ways):
        P = np.array([places(d, w) for w in ways]); k = (P >= 0).any(0); turn = np.where(P >= 0, P * len(ways) + np.arange(len(ways))[:, None], np.iinfo(np.int64).max).min(0)[k]; assert len(np.unique(turn)) == len(turn); self.lists, self.turn, self.inside, self.hit = P[:, k], turn, k, d["partner"][k]; value = -turn.astype(float); W = d["W"]
        o = np.lexsort((-value, d["query"][k])); who, hit, value = d["query"][k][o], d["partner"][k][o], value[o]; n0 = np.bincount(who, minlength=W); start = np.cumsum(n0) - n0; place = np.arange(len(who)) - start[who]; rank = np.full(W, -1); at = np.flatnonzero(hit); rank[who[at][::-1]] = place[at][::-1]; self.count, self.has = len(who), rank >= 0; self.N = int(self.has.sum()); self.scan = np.where(self.has, rank + 1, n0); use = place <= np.where(self.has, rank, 1 << 40)[who]; self.who, self.value = who[use], value[use]; self.at = np.full(W, -np.inf); self.at[self.has] = value[start[self.has] + rank[self.has]]


def hindsight(d, need):
    """the cheapest complete search of one score with one floor that finds at least `need` partners"""
    best = None
    for s in [x for x in ("title", "fields", "learned") if x in d]:
        for t in np.arange(.01, 1.0001, .01) if s == "learned" else np.arange(.4, 1.0001, .01):
            k = (d[s] >= t - 1e-12) & (d["in learned"] if s == "learned" else True); x = {**{a: d[a][k] for a in ("query", "partner", "learned", "trigram")}, "W": d["W"], "in learned": np.ones(k.sum(), bool)}
            if s != "learned":
                x |= {s: d[s][k]}
            w = e.Way(x, (s, None if s == "learned" else 0.))
            if w.N >= need and (best is None or w.scan.sum() < best["questions"]):
                best = {"score": s, "floor": round(float(t), 2), "partners": w.N, "questions": int(w.scan.sum())}
    return best


def job(z):
    work, i, reps = z; pair, key = list(e.TASKS)[i]; Z = np.load(work / f"{pair}_{key}.npz"); d = {k: Z[k] if Z[k].ndim else Z[k].item() for k in Z.files}; W, every = d["W"], d["every"]; ways = [w for w in e.WAYS if w[0] in d]; S = {w: e.Way(d, w) for w in ways}; count = {w: s.count for w, s in S.items()}; has, cost, holds = e.searched(d, ways); best = max(s.N for s in S.values()); rng = np.random.default_rng([SEED, i]); names = [s for s in ("title", "fields") if s in d]
    joint = {f"whole list {str(t)[1:]}": Together(d, [("learned", None)] + [(s, t) for s in names]) for t in (.4, .5)}; assert joint["whole list .4"].N == has.sum(); out = {}
    for name, goal, near in (("two scores", 0, 0), ("pilot", 30, .95), ("strict pilot", 60, 1.), ("whole list .4", 0, 0), ("whole list .5", 0, 0)):
        rows = []; one = S[ways[0]] if name == "two scores" else joint.get(name)
        for _ in range(reps):
            if one:
                got, ask = one.cut(np.ones(W, bool), rng); rows.append((0, ask, got.sum(), one.N)); continue
            o = rng.permutation(W); seen = np.cumsum(has[o]); n = int(np.searchsorted(seen, goal)) + 1 if seen[-1] >= goal else W; P = o[:n]; held = {w: int(holds[w][P].sum()) for w in ways}; top = max(held.values()); w = min((w for w in ways if held[w] >= near * top), key=lambda w: count[w]); rest = np.ones(W, bool); rest[P] = False; got, ask = S[w].cut(rest, rng); rows.append((cost[P].sum(), ask, has[P].sum() + got.sum(), S[w].N))
        p, a, f, own = np.array(rows, float).T; low = lambda N: float((f < .95 * N - 1e-9).mean())
        out[name] = {"questions": float((p + a).mean()), "questions, 5th and 95th percentile": [float(x) for x in np.percentile(p + a, (5, 95))], "of these for the pilot": float(p.mean()), "partners returned": float(f.mean()), "mean share of all residual partners": float(f.mean() / every), "below .95 of its own set": low(own), "below .95 of the best way": low(best), "below .95 of all residual partners": low(every), "cheapest check in hindsight": hindsight(d, f.mean())}
        if one:
            out[name] |= {"partners it holds": one.N, "candidates": one.count, "complete search": int(one.scan.sum())}
        if name in joint:                                                               # Proposition 5 (b): pairs needed to hold 95% of the partners that every list holds, against the best single list
            u = one; k = len(u.lists); worst = 0
            for share in (.5, .8, .9, .95, 1.):
                need = math_ceil(share * min((u.hit & (l >= 0)).sum() for l in u.lists)); alone = min(np.sort(l[u.hit & (l >= 0)])[need - 1] + 1 for l in u.lists); together = np.searchsorted(np.sort(u.turn), np.sort(u.turn[u.hit])[need - 1], side="right"); worst = max(worst, together / alone)
            out[name] |= {"lists": k, "largest ratio of selected pairs, interleaved to best list": float(worst)}; assert worst <= k
    return {"pair": pair, "key": key, "residual queries": W, "residual partners, all": every, "partners of the best way": best, **out}


def math_ceil(x):
    return max(1, int(np.ceil(x - 1e-9)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--work", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--reps", type=int, default=REPS); a = ap.parse_args()
    with ProcessPoolExecutor(3) as ex:
        rows = list(ex.map(job, [(a.work, i, a.reps) for i in range(len(e.TASKS))]))
    a.output.write_text(json.dumps({"note": __doc__, "runs": a.reps, "rows": rows}, indent=1) + "\n")
    for r in rows:
        print(r["pair"], r["key"], "queries", r["residual queries"], "all", r["residual partners, all"], "best way", r["partners of the best way"])
        for k in ("two scores", "pilot", "strict pilot", "whole list .4", "whole list .5"):
            x = r[k]; print(f"   {k:13s} {x['questions']:7.0f} {[round(t) for t in x['questions, 5th and 95th percentile']]} share of all {x['mean share of all residual partners']:.3f} short own {x['below .95 of its own set']:.3f} best {x['below .95 of the best way']:.3f} all {x['below .95 of all residual partners']:.3f} | hindsight {x['cheapest check in hindsight']}", {t: x[t] for t in ("partners it holds", "complete search", "largest ratio of selected pairs, interleaved to best list") if t in x})
