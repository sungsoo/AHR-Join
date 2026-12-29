#!/usr/bin/env python3
"""After the verdicts of experiment 22, descriptive. What would a user pay who knew the links and could pick the cheapest complete search?

    python hindsight.py --data PAIRS --work14 WORKFOLDER14 --work17 WORKFOLDER17 --work20 WORKFOLDER20 --work ../../../../results/e_confirm --output hindsight.json

A complete search asks about every candidate of one score down to one floor (steps of .01), for each residual query in the order of the score until the partner is found
(for the learned score also in the order of the trigrams, as in the setting with two scores; the cheaper one counts).
For rankings in turn (floor .5) and for the pilot, both from whole_list.json, this program finds the cheapest such search that finds at least as many partners as the
version returns on average. Scores: all of the paper, that is Jaccard, words, trigrams and the embedding on the whole record (floors from .1, as in experiments 14, 17 and 20,
whose working folders hold the sorted similarities), the learned score (from .01, on movies from .001), titles or names, and titles and names of people by field.
For the movies the learned score below .01 and the embedding are computed again here (experiment 20 did not store them; half a minute with three processes).

It replaces the field "cheapest check in hindsight" of whole_list.json. That search left out the scores on the whole record except the learned one and tried title, name and field floors from .4 upwards only, because the stored candidate
pairs go down to .4, and so missed cheaper searches. If the candidates are asked in the order of the same score, the questions of a complete search never fall when the floor falls. So lower floors matter only
where a score lacks partners at .4 and costs less there than the best search found. For these cases the pairs are made again from the source data, down to .3, .2, .1, .05,
until the lowest floor finds enough partners or costs more than the best search; "lowest floor tried" says where this ended. "all searches" lists every search of every score. For the scores on the whole record the
program asserts that no lower floor can be cheaper.
"""
import argparse, csv, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import run_e_confirm as e

LOWER = (.3, .2, .1, .05)


def searches(who, hit, value, W, floors, order=None):
    """for every floor: partners found and questions of the complete search"""
    o = np.lexsort((-value, who)) if order is None else np.lexsort((-value, -order, who)); who, hit, value = who[o], hit[o], value[o]; out = []
    for t in floors:
        k = value >= t - 1e-12; q, h = who[k], hit[k]; n0 = np.bincount(q, minlength=W); start = np.cumsum(n0) - n0; first = np.full(W, -1); at = np.flatnonzero(h); first[q[at][::-1]] = (at - start[q[at]])[::-1]
        out.append((round(float(t), 2), int((first >= 0).sum()), int(np.where(first >= 0, first + 1, n0).sum())))
    return out


def whole_record(a, pair, key, score, W):
    """the same for a score on the whole record, from its stored similarities (best first within each query) and the place of the partner"""
    floors = np.arange(.1, 1.0001, .01)
    if pair == "Movies":
        C = np.load(a.work20 / f"candidates_{score}.npz"); n0, x = C["n0"], C[score]; own = e.fl.load(argparse.Namespace(work=a.work20), pair, key)[3]; who = np.repeat(np.arange(W), n0); n = 1 << 32
        pairs = np.array(sorted(q * n + l for q, o in enumerate(own) for l in o)); mine = who * n + C["left"]; at = np.flatnonzero(pairs[np.searchsorted(pairs, mine).clip(max=len(pairs) - 1)] == mine); start = np.cumsum(n0) - n0; first = np.full(W, -1); truth = np.full(W, np.nan)
        first[who[at][::-1]] = (at - start[who[at]])[::-1]; truth[who[at][::-1]] = x[at][::-1]
    else:
        P = np.load(a.free_profiles if key == "free" else a.profiles); g = f"{pair}|{key}|"; res = ~P[g + "exact"]; first, truth, n0 = (P[g + f"{score}|{f}"][res] for f in ("rank", "truth", "n0")); x = np.load((a.work17 if key == "free" else a.work14) / f"{pair}_{key}_{score}.npy"); who = np.repeat(np.arange(W), n0)
    assert len(n0) == W and len(x) == n0.sum(); step = np.searchsorted(floors - 1e-12, x, side="right") - 1; k = step >= 0; above = np.bincount(who[k] * len(floors) + step[k], minlength=W * len(floors)).reshape(W, -1)[:, ::-1].cumsum(1)[:, ::-1]; out = []
    for j, t in enumerate(floors):
        found = (first >= 0) & (truth >= t - 1e-12); out.append((round(float(t), 2), int(found.sum()), int(np.where(found, first + 1, above[:, j]).sum())))
    return out


MORE = {"learned": np.array([.001, .002, .003, .005, .007, .01]), "neural": np.arange(.1, 1.0001, .01)}


def movie_chunk(x):
    """for some queries: partners found and questions of the complete search per floor, for the learned score and the embedding"""
    from threadpoolctl import threadpool_limits
    I, own = x; right, vr, sc, model = (e.m.STATE[k] for k in ("right", "vr", "sc", "model")); part = [right[i] for i in I]; out = {}
    with threadpool_limits(1):
        s, c = sc.base(part, vr[I]); p = np.zeros(c.shape); keep = s["trigram"] >= .02; p[keep] = model.predict_proba(sc.features(part, s, c)[keep])[:, 1] if keep.any() else 0
    for name, v in (("learned", np.round(p, 9)), ("neural", s["neural"])):
        F = MORE[name]; found, asked = np.zeros(len(F), int), np.zeros(len(F), int)
        for row, o in zip(v, own):
            n = np.array([(row >= f - 1e-12).sum() for f in F]); o = sorted(o); best = min(o, key=lambda l: (-row[l], l)) if o else None
            hit = row[best] >= F - 1e-12 if o else np.zeros(len(F), bool); place = (row > row[best]).sum() + (row[:best] == row[best]).sum() + 1 if o else 0; found += hit; asked += np.where(hit, place, n)
        out[name] = found, asked
    return out


def movies(a, res):
    own = e.fl.load(argparse.Namespace(work=a.work20), "Movies", "free")[3]; model = e.m.teacher(a.data, a.work14); jobs = [(res[i:i + 200], own[i:i + 200]) for i in range(0, len(res), 200)]
    with ProcessPoolExecutor(3, initializer=e.m.start, initargs=(a.work20, model)) as ex:
        r = list(ex.map(movie_chunk, jobs))
    return {n: [(round(float(t), 3), int(k), int(z)) for t, k, z in zip(F, sum(x[n][0] for x in r), sum(x[n][1] for x in r))] for n, F in MORE.items()}


def low_pairs(a, pair, key, score, low):
    """the pairs of one similarity down to `low`, without those that the loose key has asked about (as in run_e_confirm.build)"""
    b = argparse.Namespace(**vars(a)); b.work = a.work20; left, right, res, own, *_ = e.fl.load(b, pair, key); n = np.int64(len(left)); i, j, x = e.f.by_fields(left, right, res, ("title",) if score == "title" else ("title", "authors"), low)
    if key == "rare":
        asked = np.load(e.ROOT / f"results/o_confirm/pairs_{e.TASKS[pair, key]}.npz")["asked"]; A, B, *_ = e.v.load(a.data, pair); index = {}
        for k, r in enumerate(A):
            for t in r[2]:
                index.setdefault(t, []).append(k)
        gone = np.unique(np.array([k * n + l for k in range(len(res)) for l in e.v.proposals(B[res[k]][2], index)[:asked[k]]], np.int64)); ok = ~np.isin(i * n + j, gone); i, j, x = i[ok], j[ok], x[ok]
    return i, np.array([b in own[k] for k, b in zip(i, j)]), x, len(res)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); [ap.add_argument(f"--work{n}", type=Path, required=True) for n in (14, 17, 20)]; ap.add_argument("--work", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    a.free_profiles, a.profiles = e.ROOT / "results/h_confirm/profiles.npz", e.ROOT / "results/y_confirm/profiles.npz"; old = {(r["pair"], r["key"]): r for r in json.loads((a.work / "whole_list.json").read_text())["rows"]}; rows = []
    for pair, key in e.TASKS:
        d = np.load(a.work / f"{pair}_{key}.npz"); W = int(d["W"]); S = {}
        for s in ("learned", "title", "fields"):
            if s in d.files:
                k = d["in learned"] if s == "learned" else d[s] >= .4; S[s] = searches(d["query"][k], d["partner"][k], d[s][k], W, np.arange(.01, 1.0001, .01) if s == "learned" else np.arange(.4, 1.0001, .01))
        k = d["in learned"]; S["learned, order of the trigrams"] = searches(d["query"][k], d["partner"][k], d["learned"][k], W, np.arange(.01, 1.0001, .01), d["trigram"][k])
        S |= {s: whole_record(a, pair, key, s, W) for s in ("jaccard", "tfidf", "trigram", "neural") if (pair, s) != ("Movies", "neural")}
        if pair == "Movies":
            new = movies(a, np.load(a.work20 / "links.npz")["residual"]); assert new["learned"][-1] == S["learned"][0]; S |= {"learned": new["learned"][:-1] + S["learned"], "neural": new["neural"]}
        row = {"pair": pair, "key": key, "lowest floor tried": {}}; need = {"rankings in turn, floor .5": old[pair, key]["whole list .5"], "pilot": old[pair, key]["pilot"]}
        best = lambda x: min((z, t, n, s) for s in S for t, n, z in S[s] if n >= x["partners returned"])
        for s in ("title", "fields"):
            for low in LOWER if s in S else ():
                if any(S[s][0][1] < x["partners returned"] and S[s][0][2] < best(x)[0] for x in need.values()):
                    S[s] = searches(*low_pairs(a, pair, key, s, low), np.arange(low, 1.0001, .01)); row["lowest floor tried"][s] = low
        for s in set(S) & {"jaccard", "tfidf", "trigram", "neural", "learned"}:
            assert all(S[s][0][1] >= x["partners returned"] or S[s][0][2] > best(x)[0] for x in need.values()), "a lower floor might be cheaper"
        for name, x in need.items():
            z, t, n, s = best(x); row[name] = {"partners returned": x["partners returned"], "questions": x["questions"], "cheapest search": {"score": s, "floor": t, "partners": n, "questions": z}, "field of whole_list.json": x["cheapest check in hindsight"]["questions"]}; assert z <= x["cheapest check in hindsight"]["questions"]
        row["all searches: floor, partners, questions"] = {s: " ".join(f"{t:g},{n},{z}" for t, n, z in v) for s, v in S.items()}; rows.append(row); print(pair, key, row["lowest floor tried"], *(f"{name}: {x['cheapest search']} instead of {x['field of whole_list.json']}, ratio {x['questions'] / x['cheapest search']['questions']:.2f};" for name, x in row.items() if name in need), flush=True)
    a.output.write_text(json.dumps({"note": __doc__, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
