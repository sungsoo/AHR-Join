"""A description made after the verdicts of experiment 21: what does a floor do to the partners that are covered, to a scan and to one cut?

    python floors.py --work WORK20 --data PAIRS --profiles P14 --free-profiles P17 --output floors.json          (some minutes)

For the movies, for DBLP-Scholar behind the free keys and for the four pairs behind the first key: candidates by the similarity of titles (products: names) alone and, where there are names of persons, by fields (the larger of titles and names of persons), with floors from .2 to .6.
One cut in the order similarity / sqrt(place), 2,000 samples with the contract of the paper. The floors were tried after the reference links were known, so the table describes and recommends nothing.
"""
import argparse, csv, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import run_f_confirm as f

m = f.m; SEED, REPS, FLOORS = 2603, 2000, (.2, .3, .4, .5, .6)
TASKS = [("Movies", "free"), ("DBLP-Scholar", "free"), ("DBLP-Scholar", "name"), ("Amazon-Google", "name"), ("DBLP-ACM", "name"), ("Abt-Buy", "name")]


def load(a, pair, key):
    """left rows, right rows, residual queries, partners of each residual query, right and wrong links of the keys"""
    if pair == "Movies":
        left, right = (m.rn.read(a.work / f"table{t}.csv") for t in "AB"); L = np.load(a.work / "links.npz"); own = {}
        for x, y in csv.reader(open(a.work / "reference.csv", encoding="utf-8"), delimiter="|"):
            if x.isdigit():
                own.setdefault(int(x), set()).add(int(y))
        return left, right, L["residual"], [own.get(i, set()) for i in L["residual"]], 8869, 138
    A, B, own, *_ = m.v.load(a.data, pair); d = a.data / m.rn.PAIRS[pair][0]; d = d if (d / "tableA.csv").exists() else d / "raw"; raw = [{r["id"]: {"title": r.get("title") or r.get("name") or "", "authors": r.get("authors") or ""} for r in m.rn.read(d / f"table{t}.csv")} for t in "AB"]
    P = np.load(a.free_profiles if key == "free" else a.profiles); g = f"{pair}|{key}|"; ex = P[g + "exact"]; at = {r[0]: i for i, r in enumerate(A)}; res = np.flatnonzero(~ex); right = int((ex & P[g + "right"]).sum())
    return [raw[0][r[0]] for r in A], [raw[1][r[0]] for r in B], res, [{at[l] for l in own.get(B[i][0], ())} for i in res], right, int(ex.sum()) - right


def job(x):
    a, pair, key = x; left, right, res, own, exact, wrong = load(a, pair, key); every = sum(map(bool, own)); out = []
    for name, fields in (("title", ("title",)), ("fields", ("title", "authors"))):
        if name == "fields" and not any(r["authors"] for r in left):
            continue
        q, l, s = f.by_fields(left, right, res, fields, FLOORS[0]); hit = np.array([b in own[i] for i, b in zip(q, l)])
        for floor in FLOORS:
            k = s >= floor; u, t, v = q[k], hit[k], s[k]; first = np.zeros(len(t), bool); w = np.flatnonzero(t); first[w[np.unique(u[w], return_index=True)[1]]] = True
            c = m.lm.Residual({"easy": np.zeros(len(t), bool), "n0": np.bincount(u, minlength=len(res)), "similarity": v, "partner": first, "asked": np.zeros(len(res), int), "key_calls": 0, "exact_right": exact, "exact_wrong": wrong}, v); O = m.lm.Cut(c, m.lm.spread(c, v)); rng = np.random.default_rng([SEED, int(100 * floor)]); r = []
            row = {"pair": pair, "key": key, "similarity": name, "floor": floor, "residual partners, all": every, "partners": c.N, "candidates": len(v), "scan": int(c.scan.sum())}
            for _ in range(REPS):
                drawn = c.draw(rng)
                if drawn is None:
                    break
                n, i = drawn; vis = np.zeros(c.W, bool); vis[i] = True; r.append(O.deliver("mixed", m.q.cut(O.partner["mixed"][i[c.has[i]]], n), vis))
            out.append(row | ({"one cut": m.lm.told(r)} if len(r) == REPS else {"one cut": None}))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for t in ("work", "data", "profiles", "free-profiles", "output"):
        ap.add_argument(f"--{t}", type=Path, required=True)
    ap.add_argument("--processes", type=int, default=3); a = ap.parse_args(); rows = []
    with ProcessPoolExecutor(a.processes) as ex:
        for r in ex.map(job, [(a, *t) for t in TASKS]):
            rows += r; [print(z["pair"], z["key"], z["similarity"], z["floor"], z["partners"], "of", z["residual partners, all"], "scan", z["scan"], "cut", z["one cut"] and (round(z["one cut"]["calls"]), z["one cut"]["low"]), flush=True) for z in r]
    a.output.write_text(json.dumps({"seed": SEED, "runs": REPS, "rows": rows}, indent=1) + "\n")
