#!/usr/bin/env python3
"""v_confirm (experiment 12): do better keys make the remaining records harder? Protocol and criteria: ../plan.toml (locked).

    python run_v_confirm.py --data DIR --work DIR --profiles profiles.npz --output natural.json     all steps (the neural score needs macOS)
    python run_v_confirm.py --profiles profiles.npz --output natural.json                           only the policies, from the stored ranks
Refuses to run if the plan differs from its lock.
"""
from __future__ import annotations

import argparse, collections, hashlib, json, math, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "n_confirm/code"))
import run_n_confirm as rn  # noqa: E402
from confirm_policies import cp_table, slack_target  # noqa: E402
from k_policies import LADDER, in_top  # noqa: E402

Z0, THETA, GOAL, REPS, SEED, SPLIT, CHUNK = .10, .11, .95, 2000, 1501, 1401, 1000
SCORES, KEYS = ("jaccard", "tfidf", "trigram", "neural", "learned"), ("name", "rare")
CASES = ("Amazon-Google", "DBLP-ACM", "DBLP-Scholar, second half", "Abt-Buy")
TEACHER = {"Amazon-Google": "Abt-Buy", "Abt-Buy": "Amazon-Google", "DBLP-ACM": "DBLP-Scholar, first half", "DBLP-Scholar, second half": "DBLP-ACM"}


# ---------------------------------------------------------------- records
def load(root, case):
    """(left, right, partners, texts of left, texts of right); records are (id, exact key, words)"""
    name = case.split(",")[0]; left, right, partners = rn.load(root, name)
    folder = Path(root) / rn.PAIRS[name][0]; folder = folder if (folder / "tableA.csv").exists() else folder / "raw"
    text = [{r["id"]: " ".join(((r.get("title") or r.get("name") or "") + " " + (r.get("authors") or "")).split()) for r in rn.read(folder / f"table{x}.csv")} for x in "AB"]
    if "half" in case:
        rng = np.random.default_rng(SPLIT); c = sorted({min(v) for v in partners.values()}); own = set(rng.permutation(c)[:len(c) // 2].tolist())
        free = [r[0] for r in right if r[0] not in partners]; other = set(rng.permutation(free)[:len(free) // 2].tolist()); first = "first" in case
        right = [r for r in right if ((min(partners[r[0]]) in own) if r[0] in partners else r[0] in other) == first]
    return left, right, partners, [text[0][r[0]] for r in left], [text[1][r[0]] for r in right]


def embed(program, lines, base):
    """vectors of the transformer embedding, computed in up to four processes"""
    parts = [lines[i:i + 8000] for i in range(0, len(lines), 8000)]; run = []
    for i, p in enumerate(parts):
        Path(f"{base}.{i}.txt").write_text("".join(t + "\n" for t in p), encoding="utf-8"); run.append([str(program), f"{base}.{i}.txt", f"{base}.{i}.f32"])
    for i in range(0, len(run), 4):
        for q in [subprocess.Popen(c, stdout=subprocess.DEVNULL) for c in run[i:i + 4]]:
            if q.wait():
                sys.exit("the embedding failed (macOS 14 or later with the English model is needed)")
    v = np.concatenate([np.fromfile(c[2], np.float32).reshape(-1, 512) for c in run]); assert len(v) == len(lines)
    return v


# ---------------------------------------------------------------- scores
class Scorer:
    """similarity of a chunk of queries to all left records"""

    def __init__(self, left, vec_left):
        self.words = [r[2] for r in left]; self.n = len(left); self.kinds = {}
        self.mean = vec_left[np.linalg.norm(vec_left, axis=1) > 0].mean(0); self.vec = self.centre(vec_left)
        for kind, w in (("jaccard", self.words), ("tfidf", self.words), ("trigram", [self.grams(x) for x in self.words]), ("digits", [self.digits(x) for x in self.words])):
            vocab = {t: i for i, t in enumerate(sorted(set().union(*w)))}; df = np.zeros(len(vocab))
            for x in w:
                df[[vocab[t] for t in x]] += 1
            idf = np.ones(len(vocab)) if kind == "jaccard" else np.log((1 + self.n) / (1 + df)) + 1
            self.kinds[kind] = vocab, idf, 1. if kind == "jaccard" else np.log(1 + self.n) + 1
            self.kinds[kind] += (self.matrix(kind, w).T.tocsc(), np.array([len(x) for x in w]))

    grams = staticmethod(lambda words: {f" {w} "[i:i + 3] for w in words for i in range(len(w))})
    digits = staticmethod(lambda words: {w for w in words if any(c.isdigit() for c in w)})

    def centre(self, v):
        x = v - self.mean
        return np.where(np.linalg.norm(v, axis=1, keepdims=True) > 0, x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9), 0)

    def matrix(self, kind, rows):
        vocab, idf, unseen = self.kinds[kind][:3]; ij = [(i, vocab[t]) for i, x in enumerate(rows) for t in x if t in vocab]
        i, j = map(np.array, zip(*ij)) if ij else (np.zeros(0, int), np.zeros(0, int))
        norm = np.array([np.sqrt(sum(idf[vocab[t]] ** 2 if t in vocab else unseen ** 2 for t in sorted(x))) or 1. for x in rows])
        return sparse.csr_matrix((np.ones(len(i)) if kind == "jaccard" else idf[j] / norm[i], (i, j)), shape=(len(rows), len(vocab)))

    def cosine(self, kind, rows):
        return np.round(np.asarray((self.matrix(kind, rows) @ self.kinds[kind][3]).todense()), 12)

    def base(self, part, vec):
        """jaccard, tfidf, trigram, neural and the shared words"""
        w = [r[2] for r in part]; a = np.array([len(x) for x in w])[:, None]; b = self.kinds["jaccard"][4]; common = self.cosine("jaccard", w)
        return {"jaccard": np.round(common / np.maximum(a + b - common, 1), 12), "tfidf": self.cosine("tfidf", w), "trigram": self.cosine("trigram", [self.grams(x) for x in w]),
                "neural": np.round(self.centre(vec) @ self.vec.T, 6)}, common / np.maximum(np.minimum(a, b), 1)

    def features(self, part, s, contained):
        f = [s["jaccard"], s["tfidf"], s["trigram"], s["neural"], self.cosine("digits", [self.digits(r[2]) for r in part]), contained]
        return np.stack(f + [x - x.max(1, keepdims=True) for x in f[1:4]], -1).astype(np.float32)


def teach(root, case, vecs):
    """the learned score: trained on one pair, applied to another"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    left, right, partners, *_ = load(root, case); vl, vr = vecs[case]; pos = {r[0]: i for i, r in enumerate(left)}; sc = Scorer(left, vl)
    none = np.array([i for i, r in enumerate(right) if r[0] not in partners]); some = [i for i, r in enumerate(right) if r[0] in partners]
    use = sorted(some + np.random.default_rng(0).permutation(none)[:3000].tolist()); X, y = [], []
    for a in range(0, len(use), CHUNK):
        rows = use[a:a + CHUNK]; part = [right[i] for i in rows]; s, c = sc.base(part, vr[rows]); own = np.zeros(c.shape, bool)
        for i, r in enumerate(part):
            own[i, [pos[x] for x in partners.get(r[0], ())]] = True
        keep = (s["trigram"] >= .05) | own; X.append(sc.features(part, s, c)[keep]); y.append(own[keep])
    return HistGradientBoostingClassifier(random_state=0, class_weight="balanced", max_iter=200).fit(np.concatenate(X), np.concatenate(y))


# ---------------------------------------------------------------- exact stage and ranks
def proposals(words, index):
    """records that share a word which at most three left records contain, from the rarest word on, at most three"""
    out = []
    for t in sorted((t for t in words if 0 < len(index.get(t, ())) <= 3), key=lambda t: (len(index[t]), -len(t), t)):
        out += [i for i in index[t] if i not in out]
    return out[:3]


def profile(job):
    """per query, key and score: exact?, exact link right?, has a partner?, key questions, rank and score of the partner, candidates above z0 and theta"""
    root, case, vecs = job; left, right, partners, *_ = load(root, case); vl, vr = vecs[case]; model = teach(root, TEACHER[case], vecs); sc = Scorer(left, vl)
    pos = {r[0]: i for i, r in enumerate(left)}; index, by_key = collections.defaultdict(list), collections.defaultdict(list); out = collections.defaultdict(list)
    for i, r in enumerate(left):
        if r[1] is not None:
            by_key[r[1]].append(i)
        for t in r[2]:
            index[t].append(i)
    for a in range(0, len(right), CHUNK):
        part = right[a:a + CHUNK]; s, c = sc.base(part, vr[a:a + CHUNK]); learned = np.zeros(c.shape); keep = s["trigram"] >= .02
        if keep.any():
            learned[keep] = model.predict_proba(sc.features(part, s, c)[keep])[:, 1]
        s["learned"] = np.round(learned, 9)
        for i, r in enumerate(part):
            own = {pos[x] for x in partners.get(r[0], ())}; hit = by_key.get(r[1], []) if r[1] is not None else []; strict = len(hit) == 1
            for key in KEYS:
                asked, found = [], False
                if not strict and key == "rare":
                    for j in proposals(r[2], index):
                        asked.append(j)
                        if j in own:
                            found = True; break
                out[case, key, "exact"].append(strict or found); out[case, key, "right"].append(found or strict and hit[0] in own)
                out[case, key, "positive"].append(bool(own)); out[case, key, "asked"].append(len(asked))
                for name in SCORES:
                    row = s[name][i]; rank, truth, n0, n1 = -1, np.nan, 0, 0
                    if not (strict or found):
                        k = np.flatnonzero(row >= Z0); k = np.setdiff1d(k, asked) if asked else k; k = k[np.lexsort((k, -row[k]))]; n0, n1 = len(k), int((row[k] >= THETA).sum())
                        at = np.flatnonzero(np.isin(k, list(own))) if own else ()
                        if len(at):
                            rank, truth = int(at[0]), float(row[k[at[0]]])
                    for f, v in (("rank", rank), ("truth", truth), ("n0", n0), ("n1", n1)):
                        out[case, key, name, f].append(v)
    return {"|".join(k): np.array(v, dtype=bool if k[2] in ("exact", "right", "positive") else np.float64 if k[-1] == "truth" else np.int32) for k, v in out.items()}


# ---------------------------------------------------------------- policies
def select(ok, goal, table):
    kept = None
    for k in LADDER:
        if table[int(ok[k].sum())] < goal:
            break
        kept = k
    return kept


def evaluate(job):
    p, case, key, score, i = job; t0 = time.time(); g = lambda f: p[f"{case}|{key}|{f}"]; q = lambda f: p[f"{case}|{key}|{score}|{f}"]
    ex = g("exact"); res = ~ex; asked, rank, n0, n1 = g("asked")[res], q("rank")[res], q("n0")[res], q("n1")[res]; truth = np.nan_to_num(q("truth")[res], nan=-1.); has = rank >= 0
    key_calls = int(g("asked")[ex].sum()); scan = asked + np.where(has, rank + 1, n0); N, W = int(has.sum()), int(res.sum()); alive = has & (truth >= THETA)
    hit = {k: alive & in_top(rank, k) for k in LADDER}; calls = {k: asked + np.where(hit[k], rank + 1, n1 if k == 0 else np.minimum(k, n1)) for k in LADDER}
    goals = {"ahr": GOAL} | {f"all{int(100 * x)}": slack_target(int(ex.sum()), W, x) for x in (.95, .98, .99)}
    pos = g("positive"); out = {"workload": case, "key": key, "score": score, "queries": len(ex), "matchable": int(pos.sum()), "exact": int(ex.sum()), "wrong_exact": int((ex & ~g("right")).sum()),
           "exact_share": float((ex & pos).sum() / pos.sum()), "key_calls": key_calls + int(asked.sum()), "residual": W, "partners": N, "below_z0": int((pos & res).sum()) - N,
           "below_theta": int((has & ~alive).sum()), "first": float((rank[has] < 1).mean()) if N else None, "top3": float((rank[has] < 3).mean()) if N else None, "goals": goals,
           "scan": int(scan.sum()) + key_calls, "fixed": {str(k): [float(hit[k][has].mean()), int(calls[k].sum()) + key_calls] for k in LADDER} if N else None}
    if N <= 100:
        return out | {"status": "exhaustive"}
    rng = np.random.default_rng([SEED, i]); tables, rows, pairs = {}, {k: [] for k in goals}, []
    for _ in range(REPS):
        order = rng.permutation(W); seen = np.cumsum(has[order]); m = int(np.searchsorted(seen, 100)) + 1; n = max(100, math.ceil(W * 99 / (m - 1) / 40))
        if n >= N:
            for r in rows.values():
                r.append((1., out["scan"], 0.))
            continue
        drawn = order[:int(np.searchsorted(seen, n)) + 1]; s = drawn[has[drawn]]; vis = np.zeros(W, bool); vis[drawn] = True; ok = {k: hit[k][s] for k in LADDER}; table = tables.setdefault(n, cp_table(n, .95)); two = {}
        for name, goal in goals.items():
            k = select(ok, goal, table)
            if k is None:
                rows[name].append(None); continue
            two[name] = float((has & (hit[k] | vis)).sum() / N), int(scan[vis].sum() + calls[k][~vis].sum()) + key_calls, float(hit[k][has].mean() < goal); rows[name].append(two[name])
        if "ahr" in two and "all95" in two:
            pairs.append((two["ahr"][0] - two["all95"][0], two["ahr"][1], two["all95"][1]))
    for name, v in rows.items():
        x = np.array([r for r in v if r]); out[name] = {"certified": len(x) / REPS, "low": float((x[:, 0] < GOAL).sum() / REPS) if len(x) else 0., "wrong": float(x[:, 2].sum() / REPS) if len(x) else 0.}
        if len(x):
            out[name] |= {"recall": float(x[:, 0].mean()), "calls": float(x[:, 1].mean()), "calls_sd": float(x[:, 1].std(ddof=1)), "calls_p10_p90": np.percentile(x[:, 1], (10, 90)).tolist()}
    z = np.array(pairs).reshape(-1, 3); mean = lambda x: [float(x.mean()), float(x.std(ddof=1))]
    out["paired"] = {"both_accept": len(z)} | ({"gap": mean(z[:, 0]), "partners": mean(z[:, 0] * N), "more_calls": mean(z[:, 1] - z[:, 2]), "ratio": mean(z[:, 1] / z[:, 2])} if len(z) > 1 else {})
    return out | {"status": "sampled", "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path); ap.add_argument("--work", type=Path); ap.add_argument("--profiles", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    h = hashlib.sha256((HERE.parent / "plan.toml").read_bytes()).hexdigest()
    if a.output.exists() or (a.data and a.profiles.exists()):
        sys.exit("the outputs must not exist yet")
    if h != json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]:
        sys.exit("plan.toml differs from the lock")
    if a.data:
        a.work.mkdir(parents=True, exist_ok=True); program = a.work / "embed"; subprocess.run(["swiftc", "-O", str(HERE / "embed.swift"), "-o", str(program)], check=True, stderr=subprocess.DEVNULL); vecs = {}
        for c in (*CASES, "DBLP-Scholar, first half"):
            *_, tl, tr = load(a.data, c); tag = c.replace(" ", "").replace(",", "_"); vecs[c] = embed(program, tl, a.work / f"{tag}_L"), embed(program, tr, a.work / f"{tag}_R"); print("embedded", c, flush=True)
        with ProcessPoolExecutor(4) as ex:
            arrays = {k: v for part in ex.map(profile, [(a.data, c, {x: vecs[x] for x in (c, TEACHER[c])}) for c in CASES]) for k, v in part.items()}
        a.profiles.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(a.profiles, **arrays); print("profiles saved", flush=True)
    p = dict(np.load(a.profiles)); jobs = [(c, k, s) for c in CASES for k in KEYS for s in SCORES]
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(evaluate, [({x: v for x, v in p.items() if x.startswith(f"{c}|{k}|")}, c, k, s, i) for i, (c, k, s) in enumerate(jobs)]))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"plan_sha256": h, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "samples": REPS, "rows": rows}, indent=1)); print("saved", a.output)


if __name__ == "__main__":
    main()
