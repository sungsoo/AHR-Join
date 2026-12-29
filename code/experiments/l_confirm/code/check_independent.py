"""Independent check of experiment 18: one cut with a model as the verifier and as the order. Written from the text of the paper; imports nothing of this project.

    python check_independent.py RESULTS_FOLDER [OUTPUT.json]        (questions_*.npz, answers_*.npz and models.json of experiment 18; under a minute)

It repeats both joins with other random samples and prints them next to the stored values. With --ties-by-similarity, candidates whose "yes" is stored as 0 keep
the order of the similarity instead of that of their places; the difference shows how much the limit of ten stored words matters.
"""
import json, sys
from pathlib import Path

import numpy as np
from scipy import stats

TIES = "--ties-by-similarity" in sys.argv; sys.argv = [a for a in sys.argv if a != "--ties-by-similarity"]; D = Path(sys.argv[1]); RUNS = 500; FILES = {"qwen2.5:7b-instruct": "qwen2.5_7b-instruct", "llama3.1:8b": "llama3.1_8b"}


def tolerated(n):
    """largest number of failures at which the one-sided 95% Clopper-Pearson bound for n draws still reaches .95; -1 if none"""
    k = -1
    while k + 1 < n and stats.beta.ppf(.05, n - k - 1, k + 2) >= .95:
        k += 1
    return k


def join(query, score, tie, yes, true, extra, seed, target=.95):
    """query: number of the residual query of every pair; score: the order; yes: what the verifier answers; true: reference; extra: questions for the links of a key"""
    W = len(extra); o = np.lexsort((np.arange(len(query)), -tie, -score, query)); query, score, yes, true, tie = query[o], score[o], yes[o], true[o], tie[o]; start = np.searchsorted(query, np.arange(W + 1)); place = np.arange(len(query)) - start[query] + 1
    first = np.full(W, -1); ending = np.diff(start).copy(); good = np.zeros(W, bool)
    for w in range(W):
        k = np.flatnonzero(yes[start[w]:start[w + 1]])
        if len(k):
            first[w] = start[w] + k[0]; ending[w] = k[0] + 1; good[w] = true[first[w]]
    has = np.zeros(W, bool); has[query[true]] = True; N = has.sum(); found = first >= 0; mixed = score / np.sqrt(place); global_ = np.lexsort((place, -tie, -mixed)); position = np.empty(len(query), int); position[global_] = np.arange(len(query)); at = np.where(found, position[first], -1); rng = np.random.default_rng(seed); out = []
    cache = {}
    for _ in range(RUNS):
        r = rng.permutation(W); f = np.cumsum(found[r]); m = int(np.searchsorted(f, 100)) + 1 if f[-1] >= 100 else W; n = max(100, int(np.ceil(99 * W / (m - 1) / 40))); m = int(np.searchsorted(f, n)) + 1 if f[-1] >= n else W; S = r[:m]; hit = S[found[S]]; rest = np.ones(W, bool); rest[S] = False
        if m == W and f[-1] < n or len(hit) == 0:
            returned = found; asked = ending.sum()
        else:
            c = cache.setdefault(len(hit), tolerated(len(hit))); cut = np.sort(at[hit])[::-1][c]; selected = np.bincount(query[position <= cut], minlength=W); inside = found & (at <= cut); returned = np.where(rest, inside, found); asked = ending[S].sum() + np.where(inside, ending, selected)[rest].sum()
        right = (returned & good).sum(); out.append((right / N, asked + extra.sum(), (returned.sum() - right) / max(1, returned.sum())))
    a = np.array(out); return {"runs": RUNS, "low": float(np.mean(a[:, 0] < target - 1e-12)), "recall": float(a[:, 0].mean()), "calls": float(a[:, 1].mean()), "wrong": float(a[:, 2].mean())}


if __name__ == "__main__":
    rows = []
    for z in json.loads((D / "models.json").read_text())["rows"]:
        Q = np.load(D / f"questions_{z['case']}.npz"); m = ~Q["easy"]; query = np.searchsorted(Q["residual"], Q["query"][m]); sim, true = Q["similarity"][m], Q["partner"][m]; extra = np.r_[Q["asked"][:1] + int(Q["key_calls"]), Q["asked"][1:]]      # questions for the links of the further key, also of the queries that it resolves
        for i, (name, file) in enumerate(FILES.items()):
            p = np.load(D / f"answers_{file}_{z['case']}.npz")["p"][m]; yes = p[:, 0] > p[:, 1]; share = (p[:, 0] + 1e-12) / (p.sum(1) + 2e-12)      # an answer outside the ten most likely first words is stored as 0 and counts as 1e-12
            share = p[:, 0] / np.maximum(p.sum(1), 1e-300) if TIES else share
            for role, new, old in (("verifier", join(query, sim, sim, yes, true, extra, [5, i]), z["models"][name]["verifier"]), ("order", join(query, share, sim, true, true, extra, [6, i]), z["models"][name]["order"])):
                rows.append({"case": z["case"], "model": name, "role": role, "here": new, "stored": {k: old.get(k) for k in new}}); print(z["case"], name, role, *(f"{k} {new[k]:.4g} / {old.get(k, float('nan')):.4g}" for k in ("low", "recall", "calls", "wrong")), sep=" | ", flush=True)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps({"ties by similarity": TIES, "rows": rows}, indent=1))
