#!/usr/bin/env python3
"""y_confirm (experiment 14): which policy keeps the records outside exact keys safe in every natural case, and at what price? Protocol and criteria: ../plan.toml (locked).

    python run_y_confirm.py --data PAIRS --work DIR --output DIR             everything (macOS for the embedding)
    python run_y_confirm.py --profiles FILE --output DIR                     only the policies that need ranks (policies.json), from the stored profiles.npz
    ... --explore                                                            Abt-Buy and the second half of DBLP-Scholar only; no lock needed

Refuses to run if the plan differs from its lock.
"""
from __future__ import annotations

import argparse, hashlib, json, math, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import beta, hypergeom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "x_confirm/code"))
import run_x_confirm as x  # noqa: E402
from b_policies import COEF, supg_count  # noqa: E402

v = x.v
CONFIRM, EXPLORE = ("Amazon-Google", "DBLP-ACM", "DBLP-Scholar", "Abt-Buy"), ("DBLP-Scholar, second half", "Abt-Buy")
v.TEACHER["DBLP-Scholar"] = "DBLP-ACM"
GOALS, REPS, SUPG_REPS, BLOCKS, SEED = (.90, .95, .97), 2000, 200, 4, 1701
LARGE = 5_000_000                       # candidates; above this (the embedding on DBLP-Scholar) SUPG labels millions of pairs per run, and we make 40 runs instead of 200
FLOOR = {"learned": (.01, .011)}        # every other score keeps z0 = .10, theta = .11


# ---------------------------------------------------------------- data
def candidates(job):
    """profile of one score as in experiment 12, and the scores of the candidates of every residual query (best first) for both keys"""
    root, case, score, vecs, folder = job; v.Z0, v.THETA = FLOOR.get(score, (.10, .11)); v.SCORES = (score,); prof = v.profile((root, case, vecs)); left, right, partners, *_ = v.load(root, case); vl, vr = vecs[case]; sc = v.Scorer(left, vl)
    index, by_key = {}, {}; model = v.teach(root, v.TEACHER[case], vecs) if score == "learned" else None; pos = {r[0]: i for i, r in enumerate(left)}; out = {k: [] for k in v.KEYS}
    for i, r in enumerate(left):
        by_key.setdefault(r[1], []).append(i)
        for t in r[2]:
            index.setdefault(t, []).append(i)
    for a in range(0, len(right), v.CHUNK):
        part = right[a:a + v.CHUNK]; s, c = sc.base(part, vr[a:a + v.CHUNK])
        if model is not None:
            y = np.zeros(c.shape); keep = s["trigram"] >= .02; y[keep] = model.predict_proba(sc.features(part, s, c)[keep])[:, 1] if keep.any() else 0; s["learned"] = np.round(y, 9)
        for i, r in enumerate(part):
            if r[1] is not None and len(by_key.get(r[1], [])) == 1:
                continue
            own = {pos[t] for t in partners.get(r[0], ())}
            for key in v.KEYS:
                asked, found = [], False
                for j in v.proposals(r[2], index) if key == "rare" else ():
                    asked.append(j); found = j in own
                    if found:
                        break
                if not found:
                    k = np.flatnonzero(s[score][i] >= v.Z0); k = np.setdiff1d(k, asked) if asked else k; out[key].append(-np.sort(-s[score][i][k]))
    for key, z in out.items():
        assert np.array_equal([len(t) for t in z], prof[f"{case}|{key}|{score}|n0"][~prof[f"{case}|{key}|exact"]]); np.save(Path(folder) / f"{case}_{key}_{score}.npy", np.concatenate(z))
    return prof


# ---------------------------------------------------------------- the formula of the paper
def shortfall(n, need, N, misses, goal):
    """probability that the user receives less than goal of the N partners: some limit passes although its misses outside the sample exceed (1 - goal) N.
    misses: partners missed by each limit, from the largest limit to the smallest; the test tolerates n - need failures."""
    c = n - need
    if c < 0:
        return 0.
    h = np.arange(c + 1); state, before, risk = np.r_[1., np.zeros(c)], 0, 0.      # state[h]: h failures so far and no bad limit has passed; beyond c failures nothing passes any more
    for b in misses:
        new = np.zeros(c + 1)
        for g in np.flatnonzero(state):
            new[g:] += state[g] * hypergeom.pmf(h[:c + 1 - g], N - before, b - before, n - g)
        bad = b - h > (1 - goal) * N + 1e-9; risk += float(new[bad].sum()); new[bad] = 0; state, before = new, b
    return risk


# ---------------------------------------------------------------- policies on the ranks
def policies(job):
    p, case, key, score, i = job; c = x.Case(p, case, key, score, FLOOR.get(score, (0, .11))[1])
    out = {"workload": case, "key": key, "score": score, "partners": c.N, "below_z0": c.below, "right": c.right, "pi": c.pi, "rho": {str(k): r for k, r in c.rho.items()}, "scan": int(c.scan.sum()) + c.key_calls,
           "fixed3": {"recall": c.rho[3], "calls": int(c.calls[3].sum()) + c.key_calls}, "windows": [c.window(g) for g in GOALS]}
    if c.N <= 100:
        return out | {"status": "exhaustive"}
    cache, memo, rng = {}, {}, np.random.default_rng([SEED, i]); miss = [c.N - int(c.hit[k].sum()) for k in v.LADDER]
    names = [(f"residual{g}", g, "residual", 1) for g in GOALS] + [(f"overall{g}", g, "overall", 1) for g in (*GOALS, .98, .99)] + [("overall0.95, sample x3", .95, "overall", 3)]; rows = {z[0]: [] for z in names}
    for _ in range(REPS):
        order = rng.permutation(c.W); seen = np.cumsum(c.has[order]); m = int(np.searchsorted(seen, 100)) + 1; n1 = max(100, math.ceil(c.W * 99 / (m - 1) / 40))
        for f in (1, 3):
            n = n1 * f
            if n >= c.N:                       # the sample would hold every partner: the policy scans
                for z in names:
                    if z[3] == f:
                        rows[z[0]].append((1., out["scan"], 0.))
                continue
            drawn = order[:int(np.searchsorted(seen, n)) + 1]; s = drawn[c.has[drawn]]; vis = np.zeros(c.W, bool); vis[drawn] = True; ok = {k: c.hit[k][s] for k in v.LADDER}; M = len(drawn); up = min(c.W, c.W * beta.ppf(.975, n, M - n + 1)) if M > n else c.W
            for name, goal, kind, mult in names:
                if mult != f:
                    continue
                target, conf = (goal, .95) if kind == "residual" else (max(0., goal - (1 - goal) * c.right / up), .975); t = x.table(cache, n, conf); need = int(np.argmax(t >= target)) if (t >= target).any() else n + 1
                seek = goal if goal in GOALS else .95
                if (n, need, seek) not in memo:
                    memo[n, need, seek] = shortfall(n, need, c.N, miss, seek)
                k = v.select(ok, target, t); pred = memo[n, need, seek]
                rows[name].append((np.nan, np.nan, pred) if k is None else ((c.has & (c.hit[k] | vis)).sum() / c.N, c.scan[vis].sum() + c.calls[k][~vis].sum() + c.key_calls, pred))
    out["policies"] = {}
    for name, goal, *_ in names:
        z = np.array(rows[name], float); seek = goal if goal in GOALS else .95; g = ~np.isnan(z[:, 0]); r = z[g, 0]
        out["policies"][name] = {"certified": float(g.mean()), "low": float((r < seek).sum() / len(z)), "predicted_low": float(z[:, 2].mean())} | ({"recall": float(r.mean()), "p05": float(np.percentile(r, 5)), "calls": float(z[g, 1].mean())} if len(r) else {})
    return out | {"status": "sampled"}


# ---------------------------------------------------------------- SUPG with the similarity as proxy
class Whole:
    """SUPG on the exact links (proxy 1) and the candidates of the residual, with everything that does not change between runs computed once.
    Gives the same draws and results as supg_sample, supg_count and verify_selected of experiment 3 (test_y_confirm.py)."""

    def __init__(self, size, rank, sim, right, extra):
        self.W, self.ne, self.right = len(size), right + extra, right; ex = np.zeros(self.ne, bool); ex[:right] = True; self.size, self.start = size, np.cumsum(size) - size; self.has = rank >= 0
        q = np.repeat(np.arange(self.W), size); j = np.arange(len(q)) - self.start[q]; first = np.where(self.has, rank, x.NEVER); lab = j == first[q]; self.full = np.r_[ex, lab]; a = np.r_[np.ones(self.ne), sim]
        o = np.argsort(-a, kind="stable"); self.a, self.o = a[o], o; self.pos = np.empty(len(o), np.int64); self.pos[o] = np.arange(len(o)); useful = np.r_[np.zeros(self.ne, bool), j <= first[q]]; self.useful, self.q = useful, q
        self.before = np.r_[0, np.cumsum(useful[o])]                                   # pairs worth a question among the first m
        self.partner = np.full(self.W, len(o), np.int64); self.partner[self.has] = self.pos[self.ne + self.start[self.has] + rank[self.has]]
        w = np.sqrt(self.a); w = .9 * w / w.sum() + .1 / len(w); self.w = w; c = w.cumsum(); self.cdf = c / c[-1]

    def sample(self, s, rng):
        S = self.cdf.searchsorted(rng.random(s), side="right"); return S, (1 / len(self.w)) / self.w[S]

    def verify(self, m, pick):
        """the first m pairs are selected, the pairs pick are labelled: (partner delivered per query, further calls, labelled candidates, queries that calibration has finished)"""
        known = np.unique(pick); known = known[known >= self.ne]; done = np.zeros(self.W, bool); done[self.q[known[self.full[known]] - self.ne]] = True
        drop = [self.ne + np.arange(self.start[i], self.start[i] + self.size[i]) for i in np.flatnonzero(done)]; drop = np.unique(np.concatenate([known, *drop])) if len(known) else known
        ask = int(self.before[m]) - int((self.useful[drop] & (self.pos[drop] < m)).sum()); return done | (self.partner < m), ask, len(known), done


def supg_block(job):
    """a quarter of the runs of one case, as rows (recall on the residual, recall on the whole, calls, selected everything?)"""
    p, case, key, score, i, folder, block = job; c = x.Case(p, case, key, score, FLOOR.get(score, (0, .11))[1]); out = {"workload": case, "key": key, "score": score, "partners": c.N, "pi": c.pi, "scan": int(c.scan.sum()) + c.key_calls}
    if c.N <= 100:
        return out | {"status": "exhaustive"}
    sim = np.load(Path(folder) / f"{case}_{key}_{score}.npy"); wrong = int((p[f"{case}|{key}|exact"] & ~p[f"{case}|{key}|right"]).sum()); rng = np.random.default_rng([SEED, 50, i, block]); budget = []
    while len(budget) < (SUPG_REPS if len(sim) <= LARGE else SUPG_REPS // 5) // BLOCKS:
        d = c.draw(rng); budget.append(int(c.scan[d[1]].sum())) if d else None
    for name, right, extra in (("overall", c.right, wrong), ("residual", 0, 0)):
        u = Whole(c.n0, c.rank, sim, right, extra)
        for z in COEF:
            out[f"{name}, {'formulas' if z == 'paper' else 'public code'}"] = []
        for s in budget:
            S, mass = u.sample(s, rng); pick = u.o[S]
            for z, coef in COEF.items():
                m = supg_count(u.a, u.full[pick], S, mass, coef, .95, public=z == "official"); got, ask, labels, done = u.verify(m, pick); g = int(got[c.has].sum())
                out[f"{name}, {'formulas' if z == 'paper' else 'public code'}"].append((g / c.N, (min(m, right) if m <= u.ne else right) + g if right else 0, labels + ask + int(c.asked[~done].sum()) + c.key_calls, m == len(u.a)))
        if right:                                                             # correct exact links among the first m, counted exactly
            for k in [k for k in out if k.startswith(name + ", ")]:
                out[k] = [(r, t / (right + c.N), n, e) for r, t, n, e in out[k]]
        else:
            for k in [k for k in out if k.startswith(name + ", ")]:
                out[k] = [(r, np.nan, n, e) for r, _, n, e in out[k]]
    return out | {"status": "sampled", "budget": float(np.mean(budget))}


def merge(blocks):
    out = {k: y for k, y in blocks[0].items() if ", " not in k}
    if out["status"] == "sampled":
        out["budget"] = float(np.mean([b["budget"] for b in blocks]))
        for name in (k for k in blocks[0] if ", " in k):
            y = np.array([r for b in blocks for r in b[name]], float)
            out[name] = {"runs": len(y), "recall": float(y[:, 0].mean()), "p05": float(np.percentile(y[:, 0], 5)), "low": float((y[:, 0] < .95).mean()), "calls": float(y[:, 2].mean()), "all_pairs": float(y[:, 3].mean())} | (
                {"overall": float(y[:, 1].mean()), "overall_missed": float((y[:, 1] < .95).mean())} if name.startswith("overall") else {})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path); ap.add_argument("--work", type=Path); ap.add_argument("--profiles", type=Path); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--explore", action="store_true"); a = ap.parse_args(); t0 = time.time()
    h = None if a.explore else hashlib.sha256((HERE.parent / "plan.toml").read_bytes()).hexdigest()
    if a.output.exists():
        sys.exit("--output must not exist yet")
    if h and h != json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]:
        sys.exit("plan.toml differs from the lock")
    cases = EXPLORE if a.explore else CONFIRM; a.output.mkdir(parents=True); meta = {"plan_sha256": h, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}; save = lambda name, z: (a.output / name).write_text(json.dumps(meta | z, indent=1))
    if a.data:
        a.work.mkdir(parents=True, exist_ok=True); program = a.work / "embed"; subprocess.run(["swiftc", "-O", str(HERE.parents[1] / "v_confirm/code/embed.swift"), "-o", str(program)], check=True, stderr=subprocess.DEVNULL); vecs = {}
        for c in dict.fromkeys((*cases, *(v.TEACHER[c] for c in cases))):
            *_, tl, tr = v.load(a.data, c); tag = c.replace(" ", "").replace(",", "_"); vecs[c] = v.embed(program, tl, a.work / f"{tag}_L"), v.embed(program, tr, a.work / f"{tag}_R")
        print("embedded", round(time.time() - t0), "s", flush=True)
        with ProcessPoolExecutor(6) as ex:
            p = {k: y for z in ex.map(candidates, [(a.data, c, s, {t: vecs[t] for t in (c, v.TEACHER[c])}, a.work) for c in cases for s in ("jaccard", "tfidf", "trigram", "neural", "learned")]) for k, y in z.items()}
        np.savez_compressed(a.output / "profiles.npz", **p); print("profiles", round(time.time() - t0), "s", flush=True)
    else:
        p = dict(np.load(a.profiles))
    jobs = [(c, k, s) for c in cases for k in v.KEYS for s in ("jaccard", "tfidf", "trigram", "neural", "learned")]; part = lambda c, k: {n: y for n, y in p.items() if n.startswith(f"{c}|{k}|")}
    with ProcessPoolExecutor(8) as ex:
        save("policies.json", {"samples": REPS, "rows": list(ex.map(policies, [(part(c, k), c, k, s, i) for i, (c, k, s) in enumerate(jobs)]))}); print("policies", round(time.time() - t0), "s", flush=True)
    if a.data:
        with ProcessPoolExecutor(10) as ex:
            r = list(ex.map(supg_block, [(part(c, k), c, k, s, i, a.work, b) for i, (c, k, s) in enumerate(jobs) for b in range(BLOCKS)]))
        save("supg.json", {"samples": SUPG_REPS, "rows": [merge(r[i:i + BLOCKS]) for i in range(0, len(r), BLOCKS)]})
    print("saved", a.output, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
