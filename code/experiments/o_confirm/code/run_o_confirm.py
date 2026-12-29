#!/usr/bin/env python3
"""o_confirm (experiment 19): one score keeps the lists of candidates short, another orders the pairs. Protocol and criteria: ../plan.toml (locked).

    python run_o_confirm.py prepare --data PAIRS --vectors WORK --free WORK17 --profiles P14 --free-profiles P17 --output DIR     the candidates of the learned score with four more scores (pairs_*.npz)
    python run_o_confirm.py simulate --output DIR                                                                                all policies from these files (orders.json); a few minutes

WORK: the folder that run_y_confirm.py --data writes; WORK17: the one of run_h_confirm.py; P14, P17: their profiles.npz. The candidates are stored, so that the last step gives the same numbers everywhere.
"""
from __future__ import annotations

import argparse, hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / f"{e}_confirm/code") for e in "lhqzyxvb"]
import run_l_confirm as lm  # noqa: E402
import dense_z_confirm as dz  # noqa: E402

h, q, z, y, x, v = lm.h, lm.q, lm.z, lm.y, lm.x, lm.v
CASES = {"scholar_free_half": (h.HALF, "free"), "scholar_free": (h.ALL, "free"), "google_first": ("Amazon-Google", "name"), "google_further": ("Amazon-Google", "rare"), "acm_first": ("DBLP-ACM", "name"),
         "scholar_first": (h.ALL, "name"), "scholar_further": (h.ALL, "rare"), "abt_first": ("Abt-Buy", "name"), "abt_further": ("Abt-Buy", "rare")}
OTHER, SEED, REPS, METHOD_REPS = ("jaccard", "tfidf", "trigram", "neural"), 2301, 2000, 200


# ---------------------------------------------------------------- candidates
def prepare(job):
    """the candidates of the learned score for every residual query, best first as in experiments 14 and 17, with the other scores of the same pairs"""
    a, tag = job; case, key = CASES[tag]; p = np.load(a.free_profiles if key == "free" else a.profiles); g = lambda f: p[f"{case}|{key}|{f}"]; left, right, partners, *_ = v.load(a.data, case); res = np.flatnonzero(~g("exact")); n0 = g("learned|n0")[res]
    sim = np.load((a.free if key == "free" else a.vectors) / f"{case}_{key}_learned.npy"); known = np.load(a.free / f"{case}_{key}_learned_left.npy") if key == "free" else None; own_vectors = lambda c, t, n: h.vectors(a.vectors, f"{c}_{t}", n)
    vl, vr = own_vectors(case.split(",")[0], "L", len(left)), own_vectors(case.split(",")[0], "R", len(v.load(a.data, case.split(",")[0])[1])); sc = v.Scorer(left, vl); pos = {r[0]: i for i, r in enumerate(left)}
    if "half" in case:
        at = {r[0]: i for i, r in enumerate(v.load(a.data, case.split(",")[0])[1])}; vr = vr[[at[r[0]] for r in right]]
    if known is None:
        t = v.TEACHER[case]; l, r, *_ = v.load(a.data, t); full = v.load(a.data, t.split(",")[0])[1]; w = own_vectors(t.split(",")[0], "R", len(full)); at = {r[0]: i for i, r in enumerate(full)}
        model = v.teach(a.data, t, {t: (own_vectors(t.split(",")[0], "L", len(l)), w[[at[u[0]] for u in r]])}); index = {}
        for i, r in enumerate(left):
            for w in r[2]:
                index.setdefault(w, []).append(i)
    start = np.cumsum(n0) - n0; who, out = np.zeros(len(sim), np.int32), {s: np.zeros(len(sim)) for s in OTHER}; todo = np.arange(len(res)) if known is None else np.flatnonzero(n0 > 0)
    for b in range(0, len(todo), v.CHUNK):
        K = todo[b:b + v.CHUNK]; part = [right[res[k]] for k in K]; s, c = sc.base(part, vr[res[K]])
        if known is None:
            f = np.zeros(c.shape); keep = s["trigram"] >= .02; f[keep] = model.predict_proba(sc.features(part, s, c)[keep])[:, 1] if keep.any() else 0; f = np.round(f, 9)
        for j, k in enumerate(K):
            w = slice(start[k], start[k] + n0[k])
            if known is None:                                                               # the further key has asked about some candidates already
                i = np.flatnonzero(f[j] >= y.FLOOR["learned"][0]); own = v.proposals(part[j][2], index)[:g("asked")[res[k]]] if key == "rare" else []; i = np.setdiff1d(i, own) if own else i; i = i[np.lexsort((i, -f[j][i]))]
                assert np.array_equal(f[j][i], sim[w]), (tag, k); who[w] = i
            else:
                who[w] = known[w]
            for n in OTHER:
                out[n][w] = s[n][j][who[w]]
    query = np.repeat(np.arange(len(res)), n0); truth = np.array([left[i][0] in partners.get(right[res[k]][0], ()) for i, k in zip(who, query)]); rank = np.full(len(res), -1); at = np.flatnonzero(truth); rank[query[at][::-1]] = (at - start[query[at]])[::-1]; assert np.array_equal(rank, g("learned|rank")[res])
    np.savez_compressed(a.output / f"pairs_{tag}.npz", n0=n0, left=who, residual=res, partner=truth, similarity=sim, asked=g("asked")[res], key_calls=int(g("asked")[g("exact")].sum()), exact_right=int((g("exact") & g("right")).sum()), exact_wrong=int((g("exact") & ~g("right")).sum()), **out)
    return f"{tag}: {len(sim)} pairs, {len(res)} residual queries, {int((rank >= 0).sum())} partners"


# ---------------------------------------------------------------- policies
def simulate(job):
    out, tag = job; Q = dict(np.load(out / f"pairs_{tag}.npz")); i = list(CASES).index(tag); m = len(Q["similarity"]); Q["easy"] = np.zeros(m, bool); base = Q["similarity"]
    c0 = lm.Residual(Q, base); rng = np.random.default_rng([SEED, i, 0]); D = [c0.draw(rng) for _ in range(REPS)]; assert None not in D
    res = {"case": tag, "workload": CASES[tag][0], "key": CASES[tag][1], "partners": c0.N, "pi": c0.pi, "pairs": m, "scan": int(c0.scan.sum()) + c0.key_calls, "key_questions": int(c0.asked.sum()) + c0.key_calls, "sample": float(np.mean([n for n, _ in D])), "one cut": {}, "published": {}}

    def one_cut(score, root=True):
        c = lm.Residual(Q, score)
        if root:
            value = lm.spread(c, base)
        else:                                                                               # the score alone, without the square root of the place
            o = np.lexsort((np.arange(m), -base[c.order], -c.sim)); value = np.empty(m); value[o] = np.arange(m, 0, -1.)
        O, r, cal = lm.Cut(c, value), [], []
        for n, drawn in D:
            s = drawn[c.has[drawn]]; vis = np.zeros(c.W, bool); vis[drawn] = True; r.append(O.deliver("mixed", q.cut(O.partner["mixed"][s], n), vis)); cal.append(int(c.scan[drawn].sum()))
        return lm.told(r) | {"scan": int(c.scan.sum()) + c.key_calls, "calibration": float(np.mean(cal)), "selected_low": float(np.mean([t[2] < q.GOAL for t in r]))}
    for name, score, root in (("learned", base, True), ("trigram", Q["trigram"], True), ("trigram, score alone", Q["trigram"], False), ("tfidf", Q["tfidf"], True), ("jaccard", Q["jaccard"], True), ("neural", Q["neural"], True), ("three strings", Q["jaccard"] + Q["tfidf"] + Q["trigram"], True)):
        res["one cut"][name] = one_cut(score, root)
    c = lm.Residual(Q, Q["trigram"]); s1 = int(round(res["one cut"]["trigram"]["calibration"])); res["budget"] = s1; rng = np.random.default_rng([SEED, i, 1])
    for goal, right, extra in (("overall", c.right, int(Q["exact_wrong"])), ("residual", 0, 0)):
        u = y.Whole(c.n0, c.rank, np.maximum(c.sim, 0), right, extra); L = len(u.a); r = {"BARGAIN-U": [], "BARGAIN-A": [], "SUPG": []}; whole = {k: 0 for k in r}; place = np.sort(u.partner[c.has]); inside = []

        def note(name, m, pick):
            got, ask, lab, done = u.verify(m, pick); r[name].append((got[c.has].mean(), lab + ask + int(c.asked[~done].sum()) + c.key_calls)); whole[name] += m == L
        for _ in range(METHOD_REPS):
            S = np.sort(rng.integers(0, L, s1)); pick = u.o[S]; t = z.threshold(rng.permutation(S[u.full[pick]])) if u.full[pick].any() else None; note("BARGAIN-U", L if t is None else t + 1, pick)
            s = dz.Search(L, lambda t: u.full[u.o[t]].astype(float), s1, rng, z.ALPHA); d, a = s.region(); S = rng.integers(0, d, s1 - len(s.seen)); pos = S[u.full[u.o[S]]]; t = z.threshold(pos, alpha=z.ALPHA / 2 + a) if len(pos) else None
            note("BARGAIN-A", d if t is None else t + 1, u.o[np.r_[S, np.fromiter(s.seen, int, len(s.seen))]]); inside.append(np.searchsorted(place, d) / c.N)
            S, mass = u.sample(s1, rng); pick = u.o[S]; note("SUPG", y.supg_count(u.a, u.full[pick], S, mass, z.COEF["official"], q.GOAL, public=True), pick)
        for name, t in r.items():
            b = lm.told(t); res["published"][f"{name}, {goal}"] = b | {"overall": (c.right + b["recall"] * c.N) / (c.right + c.N), "all_pairs": whole[name] / METHOD_REPS} | ({"partners_in_region": float(np.mean(inside))} if name == "BARGAIN-A" else {})
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("step", choices=("prepare", "simulate")); ap.add_argument("--output", type=Path, required=True)
    for o in ("data", "vectors", "free", "profiles", "free-profiles"):
        ap.add_argument(f"--{o}", type=Path)
    ap.add_argument("--processes", type=int, default=4); a = ap.parse_args(); d = hashlib.sha256((HERE.parent / "plan.toml").read_bytes()).hexdigest()
    if d != json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]:
        sys.exit("plan.toml differs from the lock")
    a.output.mkdir(parents=True, exist_ok=True); now = lambda: datetime.now().astimezone().isoformat(timespec="seconds"); start = now()
    with ProcessPoolExecutor(a.processes) as ex:
        if a.step == "prepare":
            for t in ex.map(prepare, [(a, t) for t in CASES]):
                print(t, flush=True)
        else:
            rows = list(ex.map(simulate, [(a.output, t) for t in CASES])); (a.output / "orders.json").write_text(json.dumps({"plan_sha256": d, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "started": start, "ended": now(), "rows": rows}, indent=1)); print("saved")


if __name__ == "__main__":
    main()
