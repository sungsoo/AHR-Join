#!/usr/bin/env python3
"""Counts the version without a choice (whole_list.py) again, without any code of the project except in --engine.

    python check_whole_list.py --work DIR --results whole_list.json --output independent_whole_list.json [--runs 400]
    python check_whole_list.py --work DIR --engine --output engine_whole_list.json

First command: plain loops build the lists, let them take turns, draw samples and find the cut. Second: complete runs of the released engine (txagentrag.join.lists) on the same residual queries, compared question for question with these loops. DIR holds the pairs of run_e_confirm.py; every query is a block of its own, because the stored pairs carry no names of records.
"""
import argparse, json, math, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, stdev

import numpy as np

TASKS = (("Movies", "free", .5), ("DBLP-Scholar", "free", .4), ("Amazon-Google", "rare", .4))


def tolerated(n):
    """largest number c of sampled partners behind the cut with P(Bin(n, .05) <= c) <= .05"""
    total, c = 0., -1
    for k in range(n + 1):
        total += math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(.05) + (n - k) * math.log(.95))
        if total > .05:
            return c
        c = k


def ordered(work, pair, key, floor):
    """the lists, best pair first: a pair is its number in the file"""
    Z = np.load(work / f"{pair}_{key}.npz"); col = {k: Z[k].tolist() for k in Z.files if k not in ("W", "every")}; W = int(Z["W"]); out = {}
    for name in ["learned"] + [s for s in ("title", "fields") if s in col]:
        by = {}
        for i, q in enumerate(col["query"]):
            if name == "learned" and col["in learned"][i]:
                by.setdefault(q, []).append((-col["trigram"][i], -col["learned"][i], i))
            elif name != "learned" and col[name][i] >= floor:
                by.setdefault(q, []).append((-col[name][i], -col[name][i], i))
        out[name] = [i for *_, i in sorted((s / math.sqrt(j), b, i) for v in by.values() for j, (s, b, i) in enumerate(sorted(v), 1))]
    return W, col["query"], col["partner"], out


def turns(lists):
    seen, order = set(), []
    for step in range(max(map(len, lists))):
        for v in lists:
            if step < len(v) and v[step] not in seen:
                seen.add(v[step]); order.append(v[step])
    return order


def one(by, first, W, order):
    """questions, returned partners, the cut (a place in the common order); `order`: the visits"""
    got, visited, need, asked, hit = [], set(), None, 0, set()
    for r in order:
        visited.add(r); v = by.get(r, ())
        if first[r] is None:
            asked += len(v)
        else:
            asked += first[r] + 1; got.append(v[first[r]][0]); hit.add(r)
        if len(got) == 100 and need is None and first[r] is not None:
            need = max(100, math.ceil(W * 99 / (len(visited) - 1) / 40))
        if need and len(got) >= need:
            break
    else:
        return asked, hit, math.inf
    cut = sorted(got, reverse=True)[tolerated(need)]
    for r in range(W):
        if r not in visited:
            for t, h in by.get(r, ()):
                if t > cut:
                    break
                asked += 1
                if h:
                    hit.add(r); break
    return asked, hit, cut


def prepared(work, pair, key, floor):
    W, query, partner, lists = ordered(work, pair, key, floor); by = {}
    for t, i in enumerate(turns(list(lists.values()))):
        by.setdefault(query[i], []).append((t, partner[i]))
    return W, query, partner, lists, by, [next((j for j, (_, h) in enumerate(by.get(r, ())) if h), None) for r in range(W)]


def again(x):
    work, results, runs, k = x; pair, key, floor = TASKS[k]; W, _, _, _, by, first = prepared(work, pair, key, floor); N = sum(f is not None for f in first); row = next(r for r in json.loads(results.read_text())["rows"] if (r["pair"], r["key"]) == (pair, key)); s = row[f"whole list {str(floor)[1:]}"]; rng = random.Random(7000 + k); R = []
    for _ in range(runs):
        order = list(range(W)); rng.shuffle(order); a, h, _ = one(by, first, W, order); R.append((a, len(h)))
    return {"pair": pair, "key": key, "floor": floor, "runs": runs, "partners": N, "partners, program": s["partners it holds"], "questions": mean(a for a, _ in R), "standard error": stdev(a for a, _ in R) / math.sqrt(runs), "questions, program": s["questions"], "returned": mean(h for _, h in R), "returned, program": s["partners returned"], "short": sum(h < .95 * N for _, h in R) / runs, "short, program": s["below .95 of its own set"]}


def engine(x):
    work, k, seed = x; sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
    from types import SimpleNamespace
    from txagentrag.join import JoinRecord, residual_contract
    from txagentrag.join.lists import ListsJoinEngine
    pair, key, floor = TASKS[k]; W, query, partner, lists, by, first = prepared(work, pair, key, floor); names = SimpleNamespace(fingerprint_family="none", config_label="lists", policy=SimpleNamespace(label="lists"), canonicalize=lambda text: SimpleNamespace(raw=text, inchikey=None, canonical_smiles=None, fingerprint=text))
    used = sorted({i for v in lists.values() for i in v}); L = [JoinRecord(f"L{i}", f"L{i}", {"target": str(query[i])}, payload=partner[i]) for i in used]; R = [JoinRecord(f"R{r}", f"R{r}", {"target": str(r)}) for r in range(W)]; asked = []
    e = ListsJoinEngine(residual_contract(qualifier_keys=("target",), qualifier_weight=0., connectivity_tier="off", random_seed=seed), {n: [(f"L{i}", f"R{query[i]}") for i in v] for n, v in lists.items()}, canonicalizer=names); res = e.join(L, R, oracle=lambda a, b: asked.append(1) or a.payload)
    order = list(range(W)); random.Random(seed).shuffle(order); a, h, cut = one(by, first, W, order); mine = {"questions": len(asked), "matches": len(res.matches)}; loop = {"questions": a, "matches": len(h)}
    return {"pair": pair, "key": key, "floor": floor, "seed": seed, "status": res.trace.certificate_status, "engine": mine, "loop": loop, "match": mine == loop and {int(m.right_key[1:]) for m in res.matches} == h}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--work", type=Path, required=True); ap.add_argument("--results", type=Path); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--runs", type=int, default=400); ap.add_argument("--engine", action="store_true"); a = ap.parse_args()
    with ProcessPoolExecutor(3) as ex:
        out = list(ex.map(engine, [(a.work, k, s) for k in range(3) for s in (17, 29, 43)]) if a.engine else ex.map(again, [(a.work, a.results, a.runs, k) for k in range(3)]))
    a.output.write_text(json.dumps(out, indent=1) + "\n"); [print(r) for r in out]
