#!/usr/bin/env python3
"""m_confirm (experiment 20): everything frozen, a new natural pair from another domain (two tables of movies). Protocol and criteria: ../plan.toml (locked).

    python run_m_confirm.py convert  --source DIR --work DIR        two tables with the columns of the other pairs (id, title, authors); the reference is copied, not read
    python run_m_confirm.py score    --data PAIRS --vectors WORK14 --work DIR     free links, candidates of four scores and their other scores; no reference
    python run_m_confirm.py simulate --work DIR --output DIR        opens the reference; all policies (movies.json). Refuses to run if the plan differs from its lock

SOURCE: imdb.csv, dbpedia.csv and gt.csv of the folder data/ccer/D10 of AI-team-UoA/pyJedAI (Apache-2.0); PAIRS: the four pairs of experiment 11; WORK14: the token vectors that run_y_confirm.py --data writes.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, re, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / f"{e}_confirm/code") for e in "olhqzyxvb"]
import run_o_confirm as o  # noqa: E402

lm, dz, h, q, z, y, x, v = o.lm, o.dz, o.h, o.q, o.z, o.y, o.x, o.v; rn = v.rn
SCORES, SEED, REPS, METHOD_REPS, CHUNK = ("jaccard", "tfidf", "trigram", "learned"), 2401, 2000, 200, 200
NAME = "Movies"


# ---------------------------------------------------------------- tables
def convert(a):
    """D2 (title with the year in parentheses, actor, director; 23,182 records) is the left table, D1 (title, starring, writer; 27,615 records) gives the queries. Names keep their form; numbers in parentheses after names are dropped."""
    rows = lambda f: list(csv.DictReader(open(a.source / f, encoding="utf-8", newline=""), delimiter="|", quoting=csv.QUOTE_NONE)); a.work.mkdir(parents=True, exist_ok=True)
    clean = lambda s: " ".join(re.sub(r"\([^)]*\)", " ", s or "").split())
    left = [(r["id"], clean(r["title"]), ", ".join(t for t in (clean(r["actor name"]), clean(r["director name"])) if t)) for r in rows("dbpedia.csv")]
    right = [(r["id"], clean(r["title"]), ", ".join(t for t in (clean(r["starring"]), clean(r["writer"])) if t)) for r in rows("imdb.csv")]
    for f, t in (("tableA.csv", left), ("tableB.csv", right)):
        with open(a.work / f, "w", encoding="utf-8", newline="") as g:
            w = csv.writer(g); w.writerow(("id", "title", "authors")); w.writerows(t)
    (a.work / "reference.csv").write_bytes((a.source / "gt.csv").read_bytes())
    for f in ("tableA", "tableB"):
        t = left if f == "tableA" else right; (a.work / f"{f}.txt").write_text("".join(" ".join((r[1] + " " + r[2]).split()) + "\n" for r in t), encoding="utf-8")
    print(len(left), "left records,", len(right), "queries,", sum(not r[1] for r in right), "without a title")


def tables(work):
    """records as in the other experiments: (id, exact key, words). There is no year in the queries, so the key of title and year never applies."""
    return [[(r["id"], None, frozenset(rn.words(r["title"]) + rn.words(r["authors"]))) for r in rn.read(work / f"table{t}.csv")] for t in "AB"], [{r["id"]: r for r in rn.read(work / f"table{t}.csv")} for t in "AB"]


# ---------------------------------------------------------------- scores
def embed(work):
    program = work / "embed"; subprocess.run(["swiftc", "-O", str(HERE.parents[1] / "v_confirm/code/embed.swift"), "-o", str(program)], check=True, stderr=subprocess.DEVNULL)
    return [v.embed(program, (work / f"table{t}.txt").read_text(encoding="utf-8").split("\n")[:-1], work / f"vec{t}") for t in "AB"]


def teacher(data, vectors):
    """the learned score of experiments 12 to 19 for publications: trained on DBLP-ACM, not changed"""
    left, right, *_ = v.load(data, "DBLP-ACM"); return v.teach(data, "DBLP-ACM", {"DBLP-ACM": (h.vectors(vectors, "DBLP-ACM_L", len(left)), h.vectors(vectors, "DBLP-ACM_R", len(right)))})


STATE = {}


def start(work, model):
    (left, right), _ = tables(work); vl, vr = np.load(work / "vecA.npy"), np.load(work / "vecB.npy"); STATE.update(right=right, vr=vr, sc=v.Scorer(left, vl), model=model)


def chunk(I):
    """for the queries I: per selecting score the candidates above its floor, best first, with all scores of these pairs"""
    from threadpoolctl import threadpool_limits
    right, vr, sc, model = (STATE[k] for k in ("right", "vr", "sc", "model")); part = [right[i] for i in I]; out = {}
    with threadpool_limits(1):
        s, c = sc.base(part, vr[I]); f = np.zeros(c.shape); keep = s["trigram"] >= .02
        if keep.any():
            f[keep] = model.predict_proba(sc.features(part, s, c)[keep])[:, 1]
    s["learned"] = np.round(f, 9); above = int((s["neural"] >= .10).sum())
    for name in SCORES:
        floor = y.FLOOR.get(name, (.10, .11))[0]; n0, who, val = np.zeros(len(I), int), [], []
        for j in range(len(I)):
            k = np.flatnonzero(s[name][j] >= floor); k = k[np.lexsort((k, -s[name][j][k]))]; n0[j] = len(k); who.append(k); val.append(np.stack([s[t][j][k] for t in SCORES]))
        out[name] = n0, np.concatenate(who).astype(np.int32), np.concatenate(val, 1).astype(np.float32 if name == "jaccard" else np.float64)
    return out, above


def score(a):
    t0 = time.time(); (left, right), raw = tables(a.work)
    if not (a.work / "vecB.npy").exists():
        for t, w in zip("AB", embed(a.work)):
            np.save(a.work / f"vec{t}.npy", w)
    print("embedded", round(time.time() - t0), "s", flush=True)
    link = h.links(left, right, *raw); res = np.flatnonzero(link[:, 0] < 0); print("free links per key", {s: int((link[:, 1] == i).sum()) for i, s in enumerate(h.STEPS)}, "residual queries", len(res), flush=True)
    model = teacher(a.data, a.vectors); jobs = [res[i:i + CHUNK] for i in range(0, len(res), CHUNK)]; parts = {s: [] for s in SCORES}; above = 0
    with ProcessPoolExecutor(a.processes, initializer=start, initargs=(a.work, model)) as ex:
        for n, (r, k) in enumerate(ex.map(chunk, jobs)):
            above += k; [parts[s].append(r[s]) for s in SCORES]
            if n % 20 == 0:
                print(n, "of", len(jobs), round(time.time() - t0), "s", flush=True)
    counts = {}
    for s in SCORES:
        n0, who, val = (np.concatenate([p[i] for p in parts[s]], -1) for i in range(3)); counts[s] = int(n0.sum()); np.savez(a.work / f"candidates_{s}.npz", n0=n0, left=who, **{t: val[i] for i, t in enumerate(SCORES)})
    np.savez_compressed(a.work / "links.npz", link=link, residual=res); info = {"queries": len(right), "left": len(left), "residual queries": len(res), "free links per key": [int((link[:, 1] == i).sum()) for i in range(5)], "candidates": counts, "embedding above .10": above, "all residual pairs": len(res) * len(left)}
    (a.work / "counts.json").write_text(json.dumps(info, indent=1) + "\n"); print(info, round(time.time() - t0), "s")


# ---------------------------------------------------------------- policies
def cases():
    """(score that selects, score that orders): every score alone, the two scores of the paper, and the other orders of the learned candidates"""
    return [(s, s) for s in SCORES] + [("learned", t) for t in SCORES[:3]]


def questions(work, select):
    """the candidates of one selecting score in the format of experiment 19; one partner per query counts, the first in the order"""
    C = np.load(work / f"candidates_{select}.npz"); L = np.load(work / "links.npz"); (left, right), _ = tables(work); own = {}
    for r in csv.DictReader(open(work / "reference.csv", encoding="utf-8"), delimiter="|"):
        own.setdefault(int(r["D1"]), set()).add(int(r["D2"]))
    assert all(r[0] == str(i) for t in (left, right) for i, r in enumerate(t)); link, res, n0 = L["link"][:, 0], L["residual"], C["n0"]; query = np.repeat(res, n0); code = np.int64(len(left)); pairs = np.array(sorted(a * code + b for a, w in own.items() for b in w)); mine = query * code + C["left"]
    at = np.searchsorted(pairs, mine).clip(max=len(pairs) - 1); truth = pairs[at] == mine; right_link = np.array([l >= 0 and l in own.get(i, ()) for i, l in enumerate(link)]); has = np.array([i in own for i in range(len(link))])
    title = np.array([bool(r["title"]) for r in rn.read(work / "tableB.csv")])
    facts = {"queries": len(link), "matchable": int(has.sum()), "free links": int((link >= 0).sum()), "right links": int(right_link.sum()), "wrong links": int(((link >= 0) & ~right_link).sum()), "wrong links, reference lists another partner": int(((link >= 0) & ~right_link & has).sum()), "residual queries": len(res), "residual partners, all": int(has[res].sum()), "of these without a title": int((has[res] & ~title[res]).sum()), "matchable without a title": int((has & ~title).sum()), "queries with several partners": sum(len(w) > 1 for w in own.values())}
    return {"easy": np.zeros(len(truth), bool), "n0": n0, "similarity": C[select], "partner": truth, "asked": np.zeros(len(res), int), "key_calls": 0, "exact_right": int(right_link.sum()), "exact_wrong": int(((link >= 0) & ~right_link).sum())}, C, facts | {"titled": title[res]}


def run(job):
    work, i = job; select, order = cases()[i]; t0 = time.time(); Q, C, facts = questions(work, select); titled = facts.pop("titled"); base = Q["similarity"]; few = 5 if len(base) > h.HUGE else 1; c0 = lm.Residual(Q, base); rng = np.random.default_rng([SEED, SCORES.index(select), 0]); D = [c0.draw(rng) for _ in range(REPS // few)]; assert None not in D
    c = lm.Residual(Q, C[order]); every = facts["residual partners, all"]; out = facts | {"select": select, "order": order, "pairs": len(base), "partners": c.N, "below the floor": every - c.N, "pi": c.pi, "sample": float(np.mean([n for n, _ in D]))}
    O = lm.Cut(c, lm.spread(c, base)); r, cal = [], []
    for n, drawn in D:
        vis = np.zeros(c.W, bool); vis[drawn] = True; r.append(O.deliver("mixed", q.cut(O.partner["mixed"][drawn[c.has[drawn]]], n), vis)); cal.append(int(c.scan[drawn].sum()))
    out["one cut"] = lm.told(r) | {"low_all": float(np.mean([t[0] * c.N < q.GOAL * every - 1e-6 for t in r])), "calls_p05": float(np.percentile([t[1] for t in r], 5)), "calls_p95": float(np.percentile([t[1] for t in r], 95))}
    out["scan"] = int(c.scan.sum()); out["scan of the selecting score"] = int(c0.scan.sum()); s1 = out["budget"] = int(round(np.mean(cal))); rng = np.random.default_rng([SEED, i, 1]); out["published"] = {}; T = c.right + c.N; out["window"] = {"upper end": q.GOAL + (1 - q.GOAL) * c.pi, "lower end for the residual": max(0., (q.GOAL - c.pi) / (1 - c.pi))}
    for proxy in ("score", "perfect") if order == "trigram" and select == "learned" else ("score",):
        for goal, right, extra in (("overall", c.right, int(Q["exact_wrong"])), ("residual", 0, 0)):
            sim = np.maximum(c.sim, 0)
            if proxy == "perfect":
                sim = .5 * sim; at = c.start[c.has] + c.rank[c.has]; sim[at] = .6 + .4 * rng.random(len(at))
            u = y.Whole(c.n0, c.rank, sim, right, extra); L = len(u.a); label = u.full[u.o]; place = np.sort(u.partner[c.has]); rows = {k: [] for k in ("BARGAIN-U", "exact test", "BARGAIN-A", "SUPG")}

            def note(name, m, pick):
                got, ask, lab, _ = u.verify(m, pick); g = got[c.has]; rows[name].append((g.mean(), lab + ask, m == L, (right + g.sum()) / T, g[titled[c.has]].mean() if titled[c.has].any() else np.nan, g[~titled[c.has]].mean() if (~titled[c.has]).any() else np.nan, np.searchsorted(place, m) / c.N))
            guess = []
            for _ in range(METHOD_REPS // few):
                S = rng.integers(0, L, s1); pos = S[label[S]]; guess.append(z.hidden(len(pos), c.N, T) if right else 0.)
                for name, test in (("BARGAIN-U", z.bet), ("exact test", z.exact)):
                    t = z.threshold(pos, test=test) if len(pos) else None; note(name, L if t is None else t + 1, u.o[S])
                s = dz.Search(L, lambda t: label[t].astype(float), s1, rng, z.ALPHA); d, a = s.region(); S = rng.integers(0, d, s1 - len(s.seen)); pos = S[label[S]]; t = z.threshold(pos, alpha=z.ALPHA / 2 + a) if len(pos) else None; note("BARGAIN-A", d if t is None else t + 1, u.o[np.r_[S, np.fromiter(s.seen, int, len(s.seen))]])
                S, mass = u.sample(s1, rng); pick = u.o[S]; note("SUPG", y.supg_count(u.a, u.full[pick], S, mass, z.COEF["official"], q.GOAL, public=True), pick)
            for name, w in rows.items():
                b = np.array(w, float); out["published"][f"{name}, {goal}" + (", perfect" if proxy == "perfect" else "")] = lm.told([t[:2] for t in w]) | {"all_pairs": float(b[:, 2].mean()), "overall": float(b[:, 3].mean()), "overall_missed": float((b[:, 3] < q.GOAL).mean()), "recall with a title": float(b[:, 4].mean()), "recall without a title": float(b[:, 5].mean()), "selected_low": float((b[:, 6] < q.GOAL).mean())}
            if right:
                out["predicted short, exact test" + (", perfect" if proxy == "perfect" else "")] = float(np.mean(guess))
    return out | {"seconds": round(time.time() - t0)}


def simulate(a):
    d = hashlib.sha256((HERE.parent / "plan.toml").read_bytes()).hexdigest(); lock = json.loads((HERE.parent / "plan.lock.json").read_text())
    if d != lock["sha256"]:
        sys.exit("plan.toml differs from the lock")
    counts = json.loads((a.work / "counts.json").read_text())
    if counts["candidates"] != lock["candidates"]:
        sys.exit("the candidates differ from those counted before the lock")
    a.output.mkdir(parents=True, exist_ok=True); now = lambda: datetime.now().astimezone().isoformat(timespec="seconds"); begin = now()
    with ProcessPoolExecutor(a.processes) as ex:
        rows = []
        for r in ex.map(run, [(a.work, i) for i in range(len(cases()))]):
            rows.append(r); print(r["select"], "/", r["order"], r["one cut"], r["scan"], r["seconds"], "s", flush=True)
    (a.output / "movies.json").write_text(json.dumps({"plan_sha256": d, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "started": begin, "ended": now(), "counts": counts, "rows": rows}, indent=1) + "\n"); print("saved")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("step", choices=("convert", "score", "simulate"))
    for t in ("source", "work", "data", "vectors", "output"):
        ap.add_argument(f"--{t}", type=Path)
    ap.add_argument("--processes", type=int, default=6); a = ap.parse_args(); {"convert": convert, "score": score, "simulate": simulate}[a.step](a)
