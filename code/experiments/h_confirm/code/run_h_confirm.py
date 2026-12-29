#!/usr/bin/env python3
"""h_confirm (experiment 17): free keys, a large natural residual. DBLP-Scholar with a chain of keys that cost no question. Protocol and criteria: ../plan.toml (locked).

    python run_h_confirm.py --data PAIRS --vectors WORK --work DIR --output DIR      WORK: the folder that run_y_confirm.py --data writes (its token vectors); DIR (work) receives the similarities
    ... --keys-only                                                                  only what the chain does on every pair (keys.json); no lock needed
"""
from __future__ import annotations

import argparse, collections, hashlib, json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / f"{e}_confirm/code") for e in "qzyxvb"]
import run_q_confirm as q  # noqa: E402

z, y, x, v = q.z, q.y, q.x, q.v; rn = v.rn; warnings.filterwarnings("ignore", message=".*encountered in matmul")
ALL, HALF, KEY, SCORES = "DBLP-Scholar", "DBLP-Scholar, second half", "free", q.SCORES
SEED, REPS, METHOD_REPS, FACTORS, HUGE = 2001, 2000, 200, q.FACTORS, 10_000_000      # above HUGE candidate pairs (the embedding): a fifth of the runs
STOP = frozenset("a an and as at by for from in is its of on or the to using via with".split())
STEPS = ("title and year", "title", "title without spaces", "set of title words", "three title words and surname")


# ---------------------------------------------------------------- free keys
def chain(first, title, authors):
    """the keys of a record from strict to loose; None: the record lacks the field or it is too short. first: the key of the other experiments."""
    t = rn.words(title); c = [w for w in t if w not in STOP]; s = rn.words((authors or "").split(",")[0]); glued = "".join(t)
    return first, " ".join(t) if len(t) > 1 else None, glued if len(glued) >= 12 else None, frozenset(c) if len(c) > 1 else None, (*c[:3], s[-1]) if len(c) > 2 and s else None


def links(left, right, raw_left, raw_right):
    """for every query the left record that the first key with exactly one hit selects (-1: none) and the number of that key"""
    index = [collections.defaultdict(list) for _ in STEPS]; field = lambda r, *names: next((r[n] for n in names if r.get(n)), "")
    keys = lambda r, raw: chain(r[1], field(raw, "title", "name"), field(raw, "authors"))
    for i, r in enumerate(left):
        for d, k in zip(index, keys(r, raw_left[r[0]])):
            if k is not None:
                d[k].append(i)
    out = []
    for r in right:
        hit = -1, -1
        for s, (d, k) in enumerate(zip(index, keys(r, raw_right[r[0]]))):
            if k is not None and len(d.get(k, ())) == 1:
                hit = d[k][0], s; break
        out.append(hit)
    return np.array(out)


def records(root, case):
    name = case.split(",")[0]; folder = Path(root) / rn.PAIRS[name][0]; folder = folder if (folder / "tableA.csv").exists() else folder / "raw"
    return [{r["id"]: r for r in rn.read(folder / f"table{t}.csv")} for t in "AB"]


def describe(root, case):
    left, right, partners, *_ = v.load(root, case); hit = links(left, right, *records(root, case)); own = [partners.get(r[0], ()) for r in right]; has = np.array([bool(o) for o in own]); ok = np.array([h >= 0 and left[h][0] in o for h, o in zip(hit[:, 0], own)])
    out = {"workload": case, "queries": len(right), "matchable": int(has.sum()), "steps": []}
    for s in range(len(STEPS)):
        here, upto = hit[:, 1] == s, (hit[:, 1] >= 0) & (hit[:, 1] <= s)
        out["steps"].append({"key": STEPS[s], "links": int(here.sum()), "right": int((here & ok).sum()), "wrong": int((here & ~ok).sum()), "wrong, reference lists another partner": int((here & ~ok & has).sum()), "share so far": float((upto & ok).sum() / has.sum()), "left so far": int((has & ~(upto & ok)).sum())})
    return out


# ---------------------------------------------------------------- candidates
def vectors(folder, tag, n):
    w = np.concatenate([np.fromfile(f, np.float32).reshape(-1, 512) for f in sorted(Path(folder).glob(f"{tag}.*.f32"), key=lambda f: int(f.name.split(".")[-2]))]); assert len(w) == n; return w


def candidates(job):
    """profile (as in experiment 12) and similarities of one score behind the free keys, for all queries and for the second half"""
    root, vec, folder, score = job; floor = y.FLOOR.get(score, (.10, .11))[0]; vecs = {}
    for c in (ALL, "DBLP-ACM"):
        l, r, *_ = v.load(root, c); vecs[c] = vectors(vec, f"{c}_L", len(l)), vectors(vec, f"{c}_R", len(r))
    left, right, partners, *_ = v.load(root, ALL); link = links(left, right, *records(root, ALL))[:, 0]; pos = {r[0]: i for i, r in enumerate(left)}; own = [{pos[t] for t in partners.get(r[0], ())} for r in right]; sc = v.Scorer(left, vecs[ALL][0])
    model = v.teach(root, "DBLP-ACM", vecs) if score == "learned" else None; W = len(right); out = {f: np.zeros(W, int) for f in ("rank", "n0", "n1")} | {"truth": np.full(W, np.nan)}; out["rank"][:] = -1; sims, who, res = [], [], np.flatnonzero(link < 0)
    for a in range(0, len(res), v.CHUNK):
        I = res[a:a + v.CHUNK]; part = [right[i] for i in I]; s, c = sc.base(part, vecs[ALL][1][I])
        if model is not None:
            p = np.zeros(c.shape); keep = s["trigram"] >= .02; p[keep] = model.predict_proba(sc.features(part, s, c)[keep])[:, 1] if keep.any() else 0; s["learned"] = np.round(p, 9)
        for i, row in zip(I, s[score]):
            k = np.flatnonzero(row >= floor); k = k[np.lexsort((k, -row[k]))]; at = np.flatnonzero(np.isin(k, list(own[i]))) if own[i] else (); out["n0"][i] = len(k); out["n1"][i] = (row[k] >= y.FLOOR.get(score, (0, .11))[1]).sum(); sims.append(row[k]); who.append(k)
            if len(at):
                out["rank"][i], out["truth"][i] = at[0], row[k[at[0]]]
    sims, who = np.concatenate(sims), np.concatenate(who).astype(np.int32); second = {r[0] for r in v.load(root, HALF)[1]}; second = np.array([r[0] in second for r in right]); prof = {}
    for case, use in ((ALL, np.ones(W, bool)), (HALF, second)):
        for f, a in (("exact", link >= 0), ("right", np.array([h in o for h, o in zip(link, own)])), ("positive", np.array([bool(o) for o in own])), ("asked", np.zeros(W, int))):
            prof[f"{case}|{KEY}|{f}"] = a[use]
        for f, a in out.items():
            prof[f"{case}|{KEY}|{score}|{f}"] = a[use]
        keep = np.repeat(use[res], out["n0"][res]); np.save(Path(folder) / f"{case}_{KEY}_{score}.npy", sims[keep])
        if score == "learned":
            np.save(Path(folder) / f"{case}_{KEY}_{score}_left.npy", who[keep])
    return prof


# ---------------------------------------------------------------- policies
def cuts(job):
    """the list, one cut and BARGAIN aimed at the residual"""
    p, case, score, i, folder = job; c = x.Case(p, case, KEY, score, y.FLOOR.get(score, (0, .11))[1]); sim = np.load(Path(folder) / f"{case}_{KEY}_{score}.npy"); O = q.Orders(c, sim); rng = np.random.default_rng([SEED, i]); rows, tab, labels, n_used, few = {}, {}, [], [], 5 if len(sim) > HUGE else 1
    for _ in range(REPS // few):
        d = c.draw(rng); assert d is not None; n, drawn = d; s = drawn[c.has[drawn]]; vis = np.zeros(c.W, bool); vis[drawn] = True; labels.append(int(c.scan[drawn].sum())); n_used.append(n)
        k = v.select({k: c.hit[k][s] for k in v.LADDER}, q.GOAL, x.table(tab, n, 1 - q.ALPHA))
        rows.setdefault("list", []).append((np.nan,) * 3 if k is None else ((c.has & (c.hit[k] | vis)).sum() / c.N, int(c.scan[vis].sum() + c.calls[k][~vis].sum()), c.rho[k]))
        for o in ("mixed", "score"):
            rows.setdefault(f"cut, {o}", []).append(O.deliver(o, q.cut(O.partner[o][s], n), vis))
    own = int(np.mean(labels)); u = y.Whole(c.n0, c.rank, sim, 0, 0); L = len(u.a); place = np.sort(u.partner[c.has])
    for f in FACTORS:
        for _ in range(METHOD_REPS // few):
            S = np.sort(rng.integers(0, L, max(1, int(own * f)))); pick = u.o[S]; pos = rng.permutation(S[u.full[pick]]); t = z.threshold(pos) if len(pos) else None; m = L if t is None else t + 1; got, ask, lab, _ = u.verify(m, pick)
            rows.setdefault(f"BARGAIN, x{f:g}", []).append((got[c.has].mean(), lab + ask, np.searchsorted(place, m) / c.N))
    return {"workload": case, "score": score, "queries": len(p[f"{case}|{KEY}|exact"]), "residual": c.W, "partners": c.N, "below": c.below, "right": c.right, "pi": c.pi, "scan": int(c.scan.sum()), "pairs": len(sim), "budget": own, "n": float(np.mean(n_used)), "rows": {k: summary(r, c) for k, r in rows.items()}}


def summary(r, c):
    a = np.array(r, float); b = a[~np.isnan(a[:, 0])]
    return {"runs": len(a), "certified": len(b) / len(a), "low": float((b[:, 0] < q.GOAL).sum() / len(a)), "own_low": float((b[:, 2] < q.GOAL).sum() / len(a)), "recall": float(b[:, 0].mean()), "p05": float(np.percentile(b[:, 0], 5)), "calls": float(b[:, 1].mean()), "overall": float((c.right + b[:, 0].mean() * c.N) / (c.right + c.N))}


def methods(job):
    """SUPG (public code), BARGAIN and the exact test with one target for the whole result, and SUPG aimed at the residual"""
    p, case, score, i, folder = job; base = "jaccard" if score == "perfect" else score; c = x.Case(p, case, KEY, base, y.FLOOR.get(base, (0, .11))[1]); sim = np.load(Path(folder) / f"{case}_{KEY}_{base}.npy"); rng = np.random.default_rng([SEED, 100 + i]); b = []
    while len(b) < 50:
        d = c.draw(rng); b.append(int(c.scan[d[1]].sum())) if d else None
    s1 = int(np.mean(b)); wrong = int((p[f"{case}|{KEY}|exact"] & ~p[f"{case}|{KEY}|right"]).sum()); rows = {}
    if score == "perfect":
        start = np.cumsum(c.n0) - c.n0; sim = .5 * sim.astype(float); at = start[c.has] + c.rank[c.has]; sim[at] = .6 + .4 * rng.random(len(at))
    for goal, right, extra in (("overall", c.right, wrong), ("residual", 0, 0)):
        u = y.Whole(c.n0, c.rank, sim, right, extra); L = len(u.a); T = right + c.N; place = np.sort(u.partner[c.has])

        def note(name, m, pick, drawn):
            got, ask, lab, _ = u.verify(m, pick); g = int(got[c.has].sum()); rows.setdefault(f"{name}, {goal}", []).append((g / c.N, ((min(m, right) if m <= u.ne else right) + g) / T, lab + ask, m == L, np.searchsorted(place, m) / c.N, z.hidden(drawn, c.N, T) if drawn else 0.))
        for _ in range(METHOD_REPS // (5 if len(sim) > HUGE else 1)):
            S, mass = u.sample(s1, rng); pick = u.o[S]; note("SUPG", y.supg_count(u.a, u.full[pick], S, mass, z.COEF["official"], q.GOAL, public=True), pick, 0)
            if goal == "overall" or score == "perfect":
                S = np.sort(rng.integers(0, L, s1)); pick = u.o[S]; pos = rng.permutation(S[u.full[pick]])
                for name, test in (("BARGAIN", z.bet), ("exact test", z.exact)):
                    t = z.threshold(pos, test=test) if len(pos) else None; note(name, L if t is None else t + 1, pick, len(pos))
    keys = ("recall", "overall", "calls", "all_pairs", "selected_recall", "predicted_low")
    return {"workload": case, "score": score, "partners": c.N, "pi": c.pi, "scan": int(c.scan.sum()), "budget": s1, "rows": {k: dict(zip(keys, np.array(r, float).mean(0))) | {"runs": len(r), "low": float(np.mean([t[0] < q.GOAL for t in r])), "selected_low": float(np.mean([t[4] < q.GOAL for t in r])), "overall_missed": float(np.mean([t[1] < q.GOAL for t in r]))} for k, r in rows.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--vectors", type=Path); ap.add_argument("--work", type=Path); ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--processes", type=int, default=6); ap.add_argument("--keys-only", action="store_true"); a = ap.parse_args(); t0 = time.time(); plan = HERE.parent / "plan.toml"; h = hashlib.sha256(plan.read_bytes()).hexdigest() if plan.exists() else None
    if a.output.exists():
        sys.exit("--output must not exist yet")
    if not a.keys_only and (h is None or h != json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]):
        sys.exit("plan.toml differs from the lock")
    a.output.mkdir(parents=True); meta = {"plan_sha256": None if a.keys_only else h, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}; save = lambda name, d: (a.output / name).write_text(json.dumps(meta | d, indent=1))
    save("keys.json", {"rows": [describe(a.data, c) for c in (*rn.PAIRS, HALF, "DBLP-Scholar, first half")]})
    if a.keys_only:
        return
    a.work.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.processes) as ex:
        p = {k: w for r in ex.map(candidates, [(a.data, a.vectors, a.work, s) for s in SCORES]) for k, w in r.items()}; np.savez_compressed(a.output / "profiles.npz", **p); print("profiles", round(time.time() - t0), "s", flush=True)
        jobs = [(p, c, s, i, a.work) for i, (c, s) in enumerate((c, s) for c in (ALL, HALF) for s in SCORES)]; m = [(p, c, s, i, a.work) for i, (c, s) in enumerate((c, s) for c in (ALL, HALF) for s in (*SCORES, "perfect"))]
        f, g = [ex.submit(cuts, j) for j in jobs], [ex.submit(methods, j) for j in m]
        save("methods.json", {"rows": [r.result() for r in g]}); print("methods", round(time.time() - t0), "s", flush=True); save("cuts.json", {"rows": [r.result() for r in f]})
    print("saved", a.output, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
