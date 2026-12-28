#!/usr/bin/env python3
"""u_confirm (experiment 11): the natural pairs with a better similarity. Protocol and criteria: ../plan.toml (locked).

    python run_u_confirm.py --data DIR --reference ../../../../results/s_confirm/natural.json --output natural.json
Refuses to run if the plan differs from its lock. The Jaccard rows repeat experiment 10 and must reproduce it.
"""
from __future__ import annotations

import argparse, hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "s_confirm/code"))
import run_s_confirm as s  # noqa: E402
from model_key import load_with_model_key  # noqa: E402

rn, d, MODEL = s.rn, s.d, s.MODEL
CASES, SIMS, REPS = (*rn.PAIRS, MODEL), ("jaccard", "tfidf", "trigram"), 2000


def features(tokens, sim):
    return tokens if sim == "tfidf" else {f" {t} "[i:i + 3] for t in tokens for i in range(len(t))}


def profile(left, right, partners, sim, chunk=1000):
    """run_n_confirm.profile with the cosine of idf-weighted binary vectors instead of Jaccard similarity"""
    pos = {r[0]: i for i, r in enumerate(left)}; by_key = {}
    for i, r in enumerate(left):
        if r[1] is not None:
            by_key.setdefault(r[1], []).append(i)
    fl, fr = [features(r[2], sim) for r in left], [features(r[2], sim) for r in right]
    vocab = {t: i for i, t in enumerate(sorted(set().union(*fl)))}; df = np.zeros(len(vocab))
    for f in fl:
        df[[vocab[t] for t in f]] += 1
    idf, unseen = np.log((1 + len(left)) / (1 + df)) + 1, np.log(1 + len(left)) + 1

    def matrix(rows):
        ij = [(i, vocab[t]) for i, f in enumerate(rows) for t in f if t in vocab]; i, j = map(np.array, zip(*ij))
        norm = np.array([np.sqrt(sum(idf[vocab[t]] ** 2 if t in vocab else unseen ** 2 for t in sorted(f))) or 1. for f in rows])
        return sparse.csr_matrix((idf[j] / norm[i], (i, j)), shape=(len(rows), len(vocab)))
    L = matrix(fl).T.tocsc(); out, scores = {k: [] for k in ("exact", "exact_ok", "positive", "truth", "rank", "scan_calls", "conn_calls")}, []
    for a in range(0, len(right), chunk):
        block = np.round(np.asarray((matrix(fr[a:a + chunk]) @ L).todense()), 12)      # equal records get equal scores
        for r, z0 in zip(right[a:a + chunk], block):
            own = {pos[x] for x in partners.get(r[0], ())}; hit = by_key.get(r[1], []) if r[1] is not None else []
            exact, truth, rank, z = len(hit) == 1, np.nan, -1, np.array([])
            if not exact:
                keep = np.flatnonzero(z0 >= rn.FLOOR); order = keep[np.lexsort((keep, -z0[keep]))]; z = z0[order]
                at = [k for k, i in enumerate(order) if i in own]
                if at:
                    rank, truth = at[0], z[at[0]]
            for k, v in (("exact", exact), ("exact_ok", exact and hit[0] in own), ("positive", bool(own)), ("truth", truth), ("rank", rank),
                         ("scan_calls", 0 if exact else rank + 1 if rank >= 0 else len(z)), ("conn_calls", 0)):
                out[k].append(v)
            scores.append(z)
    return {k: np.array(v) for k, v in out.items()} | {"scores": scores}


def paired(w, rng, reps, goal=.95, z0=.10, gap=.01):
    """the pattern rule on the same random orders as run_s_confirm.evaluate: partners and calls where both policies accept"""
    theta, goals, more, calls = round(z0 + gap, 4), {"ahr": goal, "slack": s.slack_target(w.n_exact, w.n_res, goal)}, [], []
    for _ in range(reps):
        order = rng.permutation(w.n_res); ns, c = s.sizes(w.has, order, w.n_res); n = ns["pattern"]
        if n >= w.has.sum():
            continue
        drawn = order[:int(np.searchsorted(c, n)) + 1]; q = drawn[w.has[drawn]]; seen = np.zeros(w.n_res, bool); seen[drawn] = True; res = []
        for g in goals.values():
            k = s.select(w.truth[q], w.rank[q], theta, g)
            if k is not None:
                hit, cost = w.at_k(theta, k); res.append((int((w.has & (hit | seen)).sum()), int(w.scan[seen].sum()) + int(cost[~seen].sum()) + w.ex_calls))
        if len(res) == 2:
            more.append(res[0][0] - res[1][0]); calls.append(res[0][1] - res[1][1])
    m = np.array(more, float); return {"both_accept": len(m), "more_partners": float(m.mean()) if len(m) else None, "more_partners_sd": float(m.std(ddof=1)) if len(m) > 1 else None, "more_calls": float(np.mean(calls)) if calls else None}


def run(job):
    root, name, sim = job; t0 = time.time(); left, right, partners = load_with_model_key(root) if name == MODEL else rn.load(root, name)
    w = d.KWorkload(rn.profile(left, right, partners) if sim == "jaccard" else profile(left, right, partners, sim)); dec = np.ones(w.n_res, bool); seed = [1201, 32, 0] if sim == "jaccard" else [1301, 33, 0]
    out = s.evaluate(w, dec, np.random.default_rng(seed), REPS) | {"paired": paired(w, np.random.default_rng(seed), REPS)}
    return {"workload": name, "similarity": sim, **out, "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--data", "--reference", "--output"):
        ap.add_argument(x, type=Path, required=True)
    a = ap.parse_args(); raw = (HERE.parent / "plan.toml").read_bytes(); h = hashlib.sha256(raw).hexdigest()
    if a.output.exists():
        sys.exit("--output must not exist yet")
    if h != json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]:
        sys.exit("plan.toml differs from the lock")
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(run, [(a.data, n, m) for m in SIMS for n in sorted(CASES, key=lambda n: n != "DBLP-Scholar")]))
    old = {r["workload"]: r for r in json.loads(a.reference.read_text())["per_seed"] if (r["goal"], r["z0"], r["gap"]) == (.95, .10, .01)}
    same = {r["workload"]: all(json.loads(json.dumps(r[k])) == v for k, v in old[r["workload"]].items() if k not in ("seed", "workload", "seconds")) for r in rows if r["similarity"] == "jaccard"}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"plan_sha256": h, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "samples": REPS, "jaccard_rows_equal_experiment_10": same, "rows": rows}, indent=1))
    print("saved", a.output, same)


if __name__ == "__main__":
    main()
