#!/usr/bin/env python3
"""e_confirm (experiment 22): the whole procedure (count, pilot, choice of the way of selection, one cut) on the nine tasks. Protocol and criteria: ../plan.toml (locked).

    python run_e_confirm.py prepare  --data PAIRS --work20 WORK20 --work DIR     the candidate pairs of every way
    python run_e_confirm.py simulate --work DIR --output DIR                     procedure.json; refuses to run if the plan differs from its lock

PAIRS: the four pairs of experiment 11; WORK20: the folder that run_m_confirm.py fills (movies).
"""
from __future__ import annotations

import argparse, collections, hashlib, json, math, sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]; sys.path.insert(0, str(HERE.parents[1] / "f_confirm/code"))
import floors as fl  # noqa: E402
import run_f_confirm as f  # noqa: E402

m = f.m; v, q = m.v, m.q
SEED, HALF_SEED, REPS, GOAL_PILOT, NEAR = 2701, 2700, 2000, 30, .95
TASKS = {("Movies", "free"): None, ("DBLP-Scholar", "free"): "scholar_free", ("DBLP-Scholar", "name"): "scholar_first", ("DBLP-Scholar", "rare"): "scholar_further", ("Amazon-Google", "name"): "google_first", ("Amazon-Google", "rare"): "google_further", ("DBLP-ACM", "name"): "acm_first", ("Abt-Buy", "name"): "abt_first", ("Abt-Buy", "rare"): "abt_further"}
WAYS = [("learned", None)] + [(s, t) for s in ("title", "fields") for t in (.4, .5, .6)]; LARGE = [k for k in TASKS if k[0] in ("Movies", "DBLP-Scholar")]
label = lambda w: w[0] if w[1] is None else f"{w[0]} {w[1]}"


# ---------------------------------------------------------------- candidates
def build(a, pair, key):
    """every pair that some way selects: number of the residual query, is it a partner, the scores"""
    left, right, res, own, *_ = fl.load(a, pair, key); W, n = len(res), np.int64(len(left)); C = np.load(a.work20 / "candidates_learned.npz" if pair == "Movies" else ROOT / f"results/o_confirm/pairs_{TASKS[pair, key]}.npz"); gone = np.zeros(0, np.int64)
    if pair != "Movies":
        assert np.array_equal(C["residual"], res)
    if key == "rare":                                                                   # what the loose key has asked about is not asked again
        A, B, *_ = v.load(a.data, pair); index = {}
        for i, r in enumerate(A):
            for t in r[2]:
                index.setdefault(t, []).append(i)
        gone = np.unique(np.array([k * n + j for k in range(W) for j in v.proposals(B[res[k]][2], index)[:C["asked"][k]]], np.int64))
    codes = {"learned": (np.repeat(np.arange(W), C["n0"]) * n + C["left"], C["learned" if pair == "Movies" else "similarity"]), "trigram": (np.repeat(np.arange(W), C["n0"]) * n + C["left"], C["trigram"])}
    for s, fields in (("title", ("title",)), ("fields", ("title", "authors"))):
        if s == "title" or any(r["authors"] for r in left):
            i, j, x = f.by_fields(left, right, res, fields, .4); codes[s] = (i * n + j, x)
    P = np.setdiff1d(np.concatenate([c for c, _ in codes.values()]), gone); out = {"W": W, "every": sum(map(bool, own)), "query": P // n, "partner": np.array([int(p % n) in own[p // n] for p in P]), "in learned": np.isin(P, codes["learned"][0])}
    for s, (c, x) in codes.items():
        at = np.searchsorted(P, c).clip(max=len(P) - 1); ok = P[at] == c; out[s] = np.zeros(len(P)); out[s][at[ok]] = x[ok]
    return out


def part(d, half, name):
    if half == "all":
        return d
    W = d["W"]; p = np.random.default_rng([HALF_SEED, len(name)]).permutation(W); ids = np.sort(p[:W // 2] if half == "explored" else p[W // 2:]); new = np.full(W, -1); new[ids] = np.arange(len(ids)); k = new[d["query"]] >= 0
    return {x: y[k] if isinstance(y, np.ndarray) else y for x, y in d.items()} | {"query": new[d["query"][k]], "W": len(ids)}


# ---------------------------------------------------------------- one way of selection
class Way:
    def __init__(self, d, way):
        s, t = way; k = d["in learned"] if s == "learned" else d[s] >= t; base = d[s][k]; order = d["trigram"][k] if s == "learned" else base; W = d["W"]; who, hit = d["query"][k], d["partner"][k]
        o = np.lexsort((-base, -order, who)); who, hit, order, base = who[o], hit[o], order[o], base[o]; n0 = np.bincount(who, minlength=W); start = np.cumsum(n0) - n0; place = np.arange(len(who)) - start[who]; rank = np.full(W, -1); at = np.flatnonzero(hit); rank[who[at][::-1]] = place[at][::-1]
        self.count, self.has = len(who), rank >= 0; self.N = int(self.has.sum()); self.scan = np.where(self.has, rank + 1, n0); value = np.empty(len(who)); value[np.lexsort((np.arange(len(who)), -base, -order / np.sqrt(place + 1)))] = np.arange(len(who), 0, -1.)
        use = place <= np.where(self.has, rank, 1 << 40)[who]; self.who, self.value = who[use], value[use]; self.at = np.full(W, -np.inf); self.at[self.has] = value[start[self.has] + rank[self.has]]

    def cut(self, rest, rng):
        """one cut on the queries `rest`: which partners are returned, questions"""
        ids = np.flatnonzero(rest); N = int(self.has[ids].sum()); order = rng.permutation(ids); seen = np.cumsum(self.has[order]); n = N
        if N >= 100:
            n = max(100, math.ceil(len(ids) * 99 / int(np.searchsorted(seen, 100)) / 40))
        if n >= N:
            return self.has & rest, int(self.scan[ids].sum())
        drawn = order[:int(np.searchsorted(seen, n)) + 1]; vis = np.zeros(len(rest), bool); vis[drawn] = True; level = q.cut(self.at[drawn[self.has[drawn]]], n)
        return rest & self.has & ((self.at >= level) | vis), int(self.scan[drawn].sum()) + int(((self.value >= level) & rest[self.who] & ~vis[self.who]).sum())


def searched(d, ways):
    """the pilot's search of every query in the union of the ways (by the richest similarity, then the learned score): does it find a partner, questions, which ways hold this partner"""
    rich = "fields" if "fields" in d else "title"; inside = {w: d["in learned"] if w[0] == "learned" else d[w[0]] >= w[1] for w in ways}; u = np.any(list(inside.values()), 0); who, hit = d["query"][u], d["partner"][u]; o = np.lexsort((-d["learned"][u], -d[rich][u], who)); who, hit = who[o], hit[o]
    W = d["W"]; n0 = np.bincount(who, minlength=W); start = np.cumsum(n0) - n0; first = np.full(W, -1); at = np.flatnonzero(hit); first[who[at][::-1]] = at[::-1]; has = first >= 0; holds = {w: np.zeros(W, bool) for w in ways}
    for w in ways:
        holds[w][has] = inside[w][u][o][first[has]]
    return has, np.where(has, first - start + 1, n0), holds


def choose(held, count):
    top = max(held.values()); return min((w for w in held if held[w] >= NEAR * top), key=lambda w: count[w])


# ---------------------------------------------------------------- the procedure
def notice(d, S, rng):
    """how often would a pilot notice a loss as large as that of the learned score on the movies? One way holds every partner of the task, the other the share 3,395 / 5,549 of them, drawn at random"""
    has, cost, _ = searched(d, list(S)); W, ids = d["W"], np.flatnonzero(has); share = 3395 / 5549; old = new = 0; k = 20000
    for _ in range(k):
        x = int(rng.hypergeometric(len(ids), W - len(ids), min(200, W))); lost = x - rng.binomial(x, share); old += lost > 0 and .5 ** lost <= .05; new += rng.binomial(min(GOAL_PILOT, len(ids)), share) < NEAR * min(GOAL_PILOT, len(ids))
    return {"partners in 200 queries": 200 * len(ids) / W if W > 200 else len(ids), "200 queries": old / k, "30 partners": new / k}


def job(x):
    work, i, half, reps = x; pair, key = list(TASKS)[i]; Z = np.load(work / f"{pair}_{key}.npz"); d = part({k: Z[k] if Z[k].ndim else Z[k].item() for k in Z.files}, half, f"{pair}_{key}"); W = d["W"]; ways = [w for w in WAYS if w[0] in d]; S = {w: Way(d, w) for w in ways}; count = {w: s.count for w, s in S.items()}; has, cost, holds = searched(d, ways)
    best = max(ways, key=lambda w: S[w].N); rng = np.random.default_rng([SEED, i, ("explored", "fresh", "all").index(half)]); rows, picked = [], collections.Counter()
    for _ in range(reps):
        o = rng.permutation(W); seen = np.cumsum(has[o]); n = int(np.searchsorted(seen, GOAL_PILOT)) + 1 if seen[-1] >= GOAL_PILOT else W; P = o[:n]; w = choose({w: int(holds[w][P].sum()) for w in ways}, count); picked[label(w)] += 1; s = S[w]; rest = np.ones(W, bool); rest[P] = False; got, ask = s.cut(rest, rng); left = int((s.has & rest).sum())
        rows.append((n, cost[P].sum(), s.N / S[best].N, got.sum() / left if left else 1., ask, s.scan[rest].sum(), (has[P].sum() + got.sum()) / S[best].N))
    r = np.array(rows, float); alone = {}
    for w, s in S.items():
        t = [s.cut(np.ones(W, bool), rng) for _ in range(max(1, reps // 4))]; alone[label(w)] = {"candidates": s.count, "partners": s.N, "complete search": int(s.scan.sum()), "one cut": float(np.mean([y for _, y in t])), "short": float(np.mean([g.sum() < q.GOAL * s.N for g, _ in t]))}
    M = r.mean(0); return {"pair": pair, "key": key, "part": half, "residual queries": W, "runs": reps, "partners found by any way": int(has.sum()), "best way": label(best), "ways": alone, "chosen": dict(picked.most_common()), "pilot": {"queries": M[0], "questions": M[1], "questions, 95th percentile": float(np.percentile(r[:, 1], 95))}, "chosen way against best": {"mean": M[2], "below .9": float((r[:, 2] < .9).mean())}, "short": float((r[:, 3] < q.GOAL - 1e-12).mean()),
        "questions": {"one cut": M[4], "complete search": M[5], "pilot and one cut": M[1] + M[4], "pilot and complete search": M[1] + M[5]}, "returned against best way": M[6], "notices": notice(d, S, rng)} | ({"residual partners, all": d["every"]} if half == "all" else {})


def judge(rows):
    n = lambda f: [f(r) for r in rows]; big = [r["questions"]["pilot and one cut"] / r["questions"]["pilot and complete search"] for r in rows if r["part"] == "all" and (r["pair"], r["key"]) in LARGE]; assert len(big) == 4 and len(rows) == 18
    a, b, c, e = max(n(lambda r: r["short"])), max(n(lambda r: r["chosen way against best"]["below .9"])), min(n(lambda r: r["returned against best way"])), max(big)
    return {"H1": {"supported": a <= .05, "largest share of short runs": a}, "H2": {"supported": b <= .15, "largest share of runs with a poor choice": b}, "H3": {"supported": c >= .9, "smallest mean share": c}, "H4": {"supported": e <= .8, "ratios": big}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("step", choices=("prepare", "simulate"))
    for t in ("data", "work20", "work", "output"):
        ap.add_argument(f"--{t}", type=Path)
    ap.add_argument("--explore", action="store_true"); ap.add_argument("--reps", type=int, default=REPS); ap.add_argument("--processes", type=int, default=5); a = ap.parse_args()
    if a.step == "prepare":
        a.free_profiles, a.profiles = ROOT / "results/h_confirm/profiles.npz", ROOT / "results/y_confirm/profiles.npz"; a.work.mkdir(parents=True, exist_ok=True)
        for pair, key in TASKS:
            a_ = argparse.Namespace(**vars(a)); a_.work = a.work20; d = build(a_, pair, key); np.savez_compressed(a.work / f"{pair}_{key}.npz", **d); print(pair, key, d["W"], "residual queries,", d["every"], "partners,", len(d["query"]), "pairs", flush=True)
        return
    sha = hashlib.sha256((HERE.parent / "plan.toml").read_bytes()).hexdigest(); parts = ("explored",) if a.explore else ("fresh", "all")
    if not a.explore and sha != json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]:
        sys.exit("plan.toml differs from the lock")
    now = lambda: datetime.now().astimezone().isoformat(timespec="seconds"); begin, rows = now(), []; a.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.processes) as ex:
        for r in ex.map(job, [(a.work, i, h, a.reps) for h in parts for i in range(len(TASKS))]):
            rows.append(r); print(r["part"], r["pair"], r["key"], "| pilot", {k: round(x) for k, x in r["pilot"].items()}, "| against best", r["chosen way against best"], "| short", r["short"], "|", {k: round(x) for k, x in r["questions"].items()}, "| returned", round(r["returned against best way"], 3), "|", r["chosen"], r["notices"], flush=True)
    (a.output / ("explored.json" if a.explore else "procedure.json")).write_text(json.dumps({"plan_sha256": sha, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "started": begin, "ended": now(), "rows": rows}, indent=1) + "\n")
    if not a.explore:
        j = json.loads(json.dumps(judge(rows), default=lambda x: x.item())); (a.output / "judgement.json").write_text(json.dumps(j, indent=1) + "\n"); print(json.dumps(j, indent=1))


if __name__ == "__main__":
    main()
