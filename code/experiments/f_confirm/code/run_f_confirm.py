"""f_confirm (experiment 21): what the floor hides on the movies, and what a comparison field by field gives back. Protocol and criteria: ../plan.toml (locked).

    python run_f_confirm.py prepare  --work WORK20 --output WORK21         the similarity by fields and its candidates for all queries, for the half used in the exploration and for the fresh half; prints counts without the reference
    python run_f_confirm.py simulate --output WORK21 --results DIR         all policies on the fresh half and on all queries (movies.json). Refuses to run if the plan differs from its lock; --explore runs the first half only
    python run_f_confirm.py pilot    --output WORK21 --data PAIRS --profiles P14 --free-profiles P17 --results DIR     the pilot that compares two sets of candidates, on the movies and on the eight other tasks (pilot.json)

WORK20: the folder that experiment 20 wrote. The similarity by fields is the larger of two cosines of TF-IDF weights of character trigrams within words: title with title, names with names. No reference link enters it.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, re, shutil, sys, time, unicodedata
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / "m_confirm/code"))
import run_m_confirm as m  # noqa: E402

FLOORS = {"fields5": .5, "fields4": .4}; SEED, HALF_SEED, PILOT_SEED, PILOT, REPEATS = 2601, 2500, 2602, 200, 20000
CASES = [("learned", "trigram"), ("fields5", "fields5"), ("fields4", "fields4")]; PARTS = ("fresh", "all")
m.SCORES = (*m.SCORES, *FLOORS); m.SEED = SEED; m.cases = lambda: CASES


# ---------------------------------------------------------------- the similarity by fields
plain = lambda s: " ".join(re.findall("[a-z0-9]+", unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()))


def vectors(left, right, field):
    from sklearn.feature_extraction.text import TfidfVectorizer
    a, b = ([plain(r[field]) for r in t] for t in (left, right)); t = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3)).fit(a + b); return t.transform(a), t.transform(b)


def by_fields(left, right, queries, fields=("title", "authors"), low=.4):
    """for each query the left records whose similarity by fields is at least `low`: row, column, value, best first"""
    V = [vectors(left, right, f) for f in fields]; R, C, S = [], [], []
    for i in range(0, len(queries), 500):
        part = queries[i:i + 500]; x = None
        for a, b in V:
            y = (b[part] @ a.T).tocsr(); x = y if x is None else x.maximum(y)
        x = x.tocsr(); keep = x.data >= low; R.append(np.repeat(np.arange(len(part)), np.diff(x.indptr))[keep] + i); C.append(x.indices[keep]); S.append(x.data[keep])
    r, c, s = map(np.concatenate, (R, C, S)); o = np.lexsort((c, -s, r)); return r[o], c[o], s[o]


# ---------------------------------------------------------------- the three sets of queries
def halves(links):
    """the residual queries of the exploration and the fresh ones; the linked queries are divided in the same way"""
    link, res = links["link"][:, 0], links["residual"]; out = []
    for ids, seed in ((res, HALF_SEED), (np.flatnonzero(link >= 0), HALF_SEED + 1)):
        p = np.random.default_rng(seed).permutation(len(ids)); k = len(ids) // 2; out.append((np.sort(ids[p[:k]]), np.sort(ids[p[k:]])))
    return {"explored": np.sort(np.r_[out[0][0], out[1][0]]), "fresh": np.sort(np.r_[out[0][1], out[1][1]]), "all": np.arange(len(link))}


def prepare(a):
    L = np.load(a.work / "links.npz"); rows = lambda t: m.rn.read(a.work / f"table{t}.csv"); left, right = rows("A"), rows("B"); res = L["residual"]; r, c, s = by_fields(left, right, res); print("candidates by fields", {k: int((s >= f).sum()) for k, f in FLOORS.items()}, flush=True)
    G = np.load(a.work / "candidates_learned.npz"); start = np.r_[0, np.cumsum(G["n0"])]; ref = [(int(x), int(y)) for x, y in csv.reader(open(a.work / "reference.csv", encoding="utf-8"), delimiter="|") if x.isdigit()]
    for name, ids in halves(L).items():
        w = a.output / name; w.mkdir(parents=True, exist_ok=True); new = np.full(len(right), -1); new[ids] = np.arange(len(ids)); shutil.copyfile(a.work / "tableA.csv", w / "tableA.csv")
        with open(w / "tableB.csv", "w", encoding="utf-8", newline="") as g:
            t = csv.writer(g); t.writerow(("id", "title", "authors")); t.writerows((int(new[i]), right[i]["title"], right[i]["authors"]) for i in ids)
        (w / "reference.csv").write_text("D1|D2\n" + "".join(f"{new[x]}|{y}\n" for x, y in ref if new[x] >= 0)); at = np.flatnonzero(new[res] >= 0); np.savez_compressed(w / "links.npz", link=L["link"][ids], residual=new[res[at]])
        where = np.concatenate([np.arange(start[k], start[k + 1]) for k in at]); np.savez(w / "candidates_learned.npz", n0=G["n0"][at], **{k: G[k][where] for k in ("left", *m.SCORES[:4])})
        place = np.full(len(res), -1); place[at] = np.arange(len(at)); mine = place[r] >= 0; count = {"learned": len(where)}
        for k, f in FLOORS.items():
            keep = mine & (s >= f); np.savez(w / f"candidates_{k}.npz", n0=np.bincount(place[r[keep]], minlength=len(at)), left=c[keep].astype(np.int32), **{k: s[keep]}); count[k] = int(keep.sum())
        (w / "counts.json").write_text(json.dumps({"queries": len(ids), "residual queries": len(at), "candidates": count}, indent=1) + "\n"); print(name, len(ids), "queries,", len(at), "residual,", count)


# ---------------------------------------------------------------- policies
def job(x):
    part, work, i = x; return {"part": part} | m.run((work, i))


SKIP = {"the", "and"}
words = lambda s: {w for w in plain(s).split() if len(w) >= 3} - SKIP


def reach(work):
    """residual partners, those that share a word of three or more letters with their query in any field, and how many of each a set of candidates holds"""
    L = np.load(work / "links.npz"); A, B = (m.rn.read(work / f"table{t}.csv") for t in "AB"); own = {}
    for x, y in csv.reader(open(work / "reference.csv", encoding="utf-8"), delimiter="|"):
        if x.isdigit():
            own.setdefault(int(x), set()).add(int(y))
    text = lambda r: r["title"] + " " + r["authors"]; res = L["residual"]; has = np.array([i in own for i in res]); share = np.array([h and any(words(text(B[i])) & words(text(A[j])) for j in own[i]) for i, h in zip(res, has)]); title = np.array([bool(B[i]["title"]) for i in res])
    out = {"residual partners, all": int(has.sum()), "share a word": int(share.sum()), "with a title": int((has & title).sum()), "with a title, share a word": int((share & title).sum())}
    for k in ("learned", *FLOORS):
        C = np.load(work / f"candidates_{k}.npz"); q = np.repeat(np.arange(len(res)), C["n0"]); hit = np.zeros(len(res), bool); hit[q[[j in own.get(res[i], ()) for i, j in zip(q, C["left"])]]] = True; out[k] = {"partners": int(hit.sum()), "that share a word": int((hit & share).sum()), "with a title": int((hit & title).sum())}
    return out


def locked():
    d = hashlib.sha256((HERE.parent / "plan.toml").read_bytes()).hexdigest()
    if d != json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]:
        sys.exit("plan.toml differs from the lock")
    return d


def simulate(a):
    parts = ("explored",) if a.explore else PARTS; d = None if a.explore else locked(); now = lambda: datetime.now().astimezone().isoformat(timespec="seconds"); begin = now(); a.results.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.processes) as ex:
        rows = []
        for r in ex.map(job, [(p, a.output / p, i) for p in parts for i in range(len(CASES))]):
            rows.append(r); print(r["part"], r["select"], "/", r["order"], r["partners"], r["one cut"], r["scan"], r["seconds"], "s", flush=True)
    counts = {p: json.loads((a.output / p / "counts.json").read_text()) for p in parts}
    (a.results / ("explored.json" if a.explore else "movies.json")).write_text(json.dumps({"plan_sha256": d, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "started": begin, "ended": now(), "counts": counts, "reach": {p: reach(a.output / p) for p in parts}, "rows": rows}, indent=1) + "\n"); print("saved")


# ---------------------------------------------------------------- the pilot
def compare(first, second, rng):
    """how often does a one-sided sign test at level .05 on PILOT random residual queries show that `second` covers more partners than `first`?"""
    x, y = np.flatnonzero(second & ~first), np.flatnonzero(first & ~second); W = len(first); only2, only1 = np.zeros(W, bool), np.zeros(W, bool); only2[x], only1[y] = True, True; shown = 0
    for _ in range(REPEATS):
        i = rng.choice(W, PILOT, replace=False); u, v = int(only2[i].sum()), int(only1[i].sum()); shown += u + v > 0 and stats.binom.sf(u - 1, u + v, .5) <= .05
    return {"residual queries": W, "covered by the learned score": int(first.sum()), "covered by fields": int(second.sum()), "only fields": len(x), "only learned": len(y), "shown": shown / REPEATS}


def movies(work):
    has, scan = {}, {}
    for k in ("learned", *FLOORS):
        Q, _, _ = m.questions(work, k); c = m.lm.Residual(Q, Q["similarity"]); has[k], scan[k] = c.has, c.scan
    return has, scan


def pilot(a):
    locked(); rng = np.random.default_rng(PILOT_SEED); out = {"plan_sha256": locked(), "seed": PILOT_SEED, "pilot": PILOT, "repeats": REPEATS, "movies": {}, "other tasks": {}}
    for p in PARTS:
        has, scan = movies(a.output / p); out["movies"][p] = {k: compare(has["learned"], has[k], rng) | {"mean questions of a pilot": float(PILOT * (scan["learned"] + scan[k]).mean())} for k in FLOORS}
    out["other tasks"] = other_tasks(a, rng); a.results.mkdir(parents=True, exist_ok=True); (a.results / "pilot.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out, indent=1))


TASKS = [("DBLP-Scholar", "free"), ("DBLP-Scholar", "name"), ("DBLP-Scholar", "rare"), ("Amazon-Google", "name"), ("Amazon-Google", "rare"), ("DBLP-ACM", "name"), ("Abt-Buy", "name"), ("Abt-Buy", "rare")]


def other_tasks(a, rng):
    """the eight other tasks of the paper: is the partner above the floor of the learned score (stored ranks), and is its similarity by fields at least .5? Products have names only, so there it is the similarity of names"""
    P = {True: np.load(a.free_profiles), False: np.load(a.profiles)}; out, seen = {}, {}
    for pair, key in TASKS:
        if pair not in seen:
            left, right, own, *_ = m.v.load(a.data, pair); d = a.data / m.rn.PAIRS[pair][0]; d = d if (d / "tableA.csv").exists() else d / "raw"; raw = [{r["id"]: {"title": r.get("title") or r.get("name") or "", "authors": r.get("authors") or ""} for r in m.rn.read(d / f"table{t}.csv")} for t in "AB"]
            L, R = [raw[0][r[0]] for r in left], [raw[1][r[0]] for r in right]; at = {r[0]: i for i, r in enumerate(left)}; links = [(i, at[l]) for i, r in enumerate(right) for l in own.get(r[0], ())]; i, j = np.array(links).T; best = np.zeros(len(right))
            for f in ("title", "authors"):
                if any(r[f] for r in L):
                    A, B = vectors(L, R, f); np.maximum.at(best, i, np.asarray(B[i].multiply(A[j]).sum(1)).ravel())
            seen[pair] = best
        p, g = P[key == "free"], f"{pair}|{key}|"; res = ~p[g + "exact"]; assert len(res) == len(seen[pair]); first, second = p[g + "learned|rank"][res] >= 0, seen[pair][res] >= FLOORS["fields5"]; every = int(p[g + "positive"][res].sum())
        trig = p[g + "trigram|rank"][res] >= 0; out[f"{pair}, {key}"] = compare(first, second, rng) | {"residual partners, all": every, "covered by trigrams": int(trig.sum()), "check of 20 partners raises an alarm": {s: float(stats.hypergeom.sf(3, every, every - int(h.sum()), 20)) for s, h in (("learned", first), ("trigram", trig))}}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("step", choices=("prepare", "simulate", "pilot"))
    for t in ("work", "output", "results", "data", "profiles", "free-profiles"):
        ap.add_argument(f"--{t}", type=Path)
    ap.add_argument("--explore", action="store_true"); ap.add_argument("--processes", type=int, default=5); a = ap.parse_args(); {"prepare": prepare, "simulate": simulate, "pilot": pilot}[a.step](a)
