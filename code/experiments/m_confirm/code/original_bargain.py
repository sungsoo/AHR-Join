#!/usr/bin/env python3
"""The public code of BARGAIN (ucbepic/BARGAIN, commit 3502b1a4, MIT) beside our version, on the stored candidates of experiments 19 and 20.

    python original_bargain.py --code CLONE --pairs DIR --output FILE [--case scholar_free ...] [--runs 200]      CLONE: the folder that contains BARGAIN/ and LICENSE; DIR: pairs_*.npz

(1) beta = 0: the class BARGAIN_R and our function get the same random draws and an order without ties; do they select the same pairs?
(2) beta = 0 and beta = .02 as released, with their own draws and the score itself as proxy: share of runs that fall short, recall and questions, beside our versions.
The code of the authors runs unchanged. Only the two interfaces that a user must write anyway (Proxy, Oracle) are ours, and "openai", which the package imports but these classes do not use, is replaced by an empty module.
"""
from __future__ import annotations

import argparse, json, signal, sys, types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / "o_confirm/code"))
import run_o_confirm as o  # noqa: E402

lm, dz, q, z, y, v = o.lm, o.dz, o.q, o.z, o.y, o.v; SEED, LIMIT = 2402, 60


def released(folder):
    """the class BARGAIN_R of the public code"""
    for name, parts in (("openai", {"OpenAI": object}), ("tqdm", None), ("pydantic", {"BaseModel": object})):
        try:
            __import__(name)
        except ImportError:
            m = types.ModuleType(name); m.__dict__.update(parts or {"tqdm": lambda i, **k: i}); sys.modules[name] = m
    sys.path.insert(0, str(folder)); from BARGAIN import BARGAIN_R, Oracle, Proxy

    class Score(Proxy):
        def __init__(self, s):
            super().__init__(verbose=False); self.s = s

        def get_preds_and_scores(self, indxs, data_records):
            return np.ones(len(indxs)), self.s[data_records]

    class Truth(Oracle):
        def __init__(self, t):
            super().__init__(verbose=False); self.t = t

        def get_pred(self, data_records, indxs=None):
            r = np.asarray(data_records).astype(int); self.preds_dict.update(dict.fromkeys(r.tolist(), 1)); return self.t[r]
    return BARGAIN_R, Score, Truth


def literal(z01, m, alpha):
    """our betting test with the variance as the public code computes it: around the last mean and not around the mean of each step"""
    n = len(z01); i = np.arange(1, n + 1); s = np.cumsum(z01); mu = (.5 + s) / (i + 1); var = (.25 + s - 2 * mu * s + i * mu ** 2) / (i + 1); prev = np.r_[.25, var[:-1]]      # z01 holds zeros and ones
    return bool(np.cumsum(np.log1p(np.minimum(np.sqrt(2 * np.log(2 / alpha) / (n * prev)), .75 / m) * (z01 - m))).max() >= np.log(1 / alpha))


def late(*_):
    raise TimeoutError


def one(job):
    code, folder, tag, runs = job; BARGAIN_R, Score, Truth = released(code); Q = dict(np.load(folder / f"pairs_{tag}.npz")); Q["easy"] = np.zeros(len(Q["similarity"]), bool); c = lm.Residual(Q, Q["trigram"]); rng = np.random.default_rng([SEED, 0]); b = [int(c.scan[c.draw(rng)[1]].sum()) for _ in range(200)]; s1 = int(np.mean(b))
    out = {"case": tag, "partners": c.N, "pairs": len(c.sim), "budget": s1, "runs": runs}; signal.signal(signal.SIGALRM, late)
    for goal, right, extra in (("overall", c.right, int(Q["exact_wrong"])), ("residual", 0, 0)):
        u = y.Whole(c.n0, c.rank, np.maximum(c.sim, 0), right, extra); L = len(u.a); label = u.full[u.o]; row = {}
        # (1) the same draws: place p in our order (0 = best) is index L - 1 - p in the ascending order of the public code
        same = exact = everything = 0; rising = np.arange(L, 0, -1.)
        for i in range(runs):
            a = BARGAIN_R(Score(rising), Truth(label), delta=z.ALPHA, target=q.GOAL, budget=s1, seed=i); got = np.sort(np.array(a.process(np.arange(L)), int)); np.random.seed(i); S = L - 1 - np.random.choice(L, s1, replace=True); pos = S[label[S]]; t = z.threshold(pos) if len(pos) else None; m = L if t is None else t + 1
            same += np.array_equal(got, np.union1d(np.arange(m), pos)); everything += m == L; t = z.threshold(pos, test=literal) if len(pos) else None; exact += np.array_equal(got, np.union1d(np.arange(L if t is None else t + 1), pos))
        row["same draws"] = {"equal": same, "equal with the variance of the public code": exact, "every pair": everything, "of": runs}
        # (2) as released; a record is a place in the order of falling scores
        for beta in (0, dz.BETA):
            r, stuck, whole = [], 0, 0
            for i in range(runs):
                truth = Truth(label); a = BARGAIN_R(Score(u.a), truth, delta=z.ALPHA, target=q.GOAL, budget=s1, beta=beta, r=dz.R, seed=10_000 + i); signal.alarm(LIMIT)
                try:
                    got = np.array(a.process(np.arange(L)), int); signal.alarm(0)
                except TimeoutError:
                    stuck += 1; continue
                pick = u.o[np.fromiter(truth.preds_dict, int)]; inside = np.zeros(L, bool); inside[got] = True; m = L if inside.all() else int(np.argmin(inside)); found, ask, lab, done = u.verify(m, pick); r.append((found[c.has].mean(), lab + ask + int(c.asked[~done].sum()) + c.key_calls)); whole += m == L
            row[f"released, beta = {beta:g}"] = lm.told(r) | {"did not end": stuck, "every pair": whole}
        ours = {"0": [], "0.02": []}; rng = np.random.default_rng([SEED, 1])
        for _ in range(runs):
            S = rng.integers(0, L, s1); t = z.threshold(S[label[S]]) if label[S].any() else None; found, ask, lab, done = u.verify(L if t is None else t + 1, u.o[S]); ours["0"].append((found[c.has].mean(), lab + ask + int(c.asked[~done].sum()) + c.key_calls))
            s = dz.Search(L, lambda t: label[t].astype(float), s1, rng, z.ALPHA); d, a = s.region(); S = rng.integers(0, d, s1 - len(s.seen)); pos = S[label[S]]; t = z.threshold(pos, alpha=z.ALPHA / 2 + a) if len(pos) else None
            found, ask, lab, done = u.verify(d if t is None else t + 1, u.o[np.r_[S, np.fromiter(s.seen, int, len(s.seen))]]); ours["0.02"].append((found[c.has].mean(), lab + ask + int(c.asked[~done].sum()) + c.key_calls))
        row |= {f"ours, beta = {k}": lm.told(r) for k, r in ours.items()}; out[goal] = row
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--code", type=Path, required=True); ap.add_argument("--pairs", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--case", nargs="*", default=[c for c in o.CASES if "half" not in c]); ap.add_argument("--runs", type=int, default=200); ap.add_argument("--processes", type=int, default=6); a = ap.parse_args()
    with ProcessPoolExecutor(a.processes) as ex:
        rows = []
        for r in ex.map(one, [(a.code, a.pairs, t, a.runs) for t in a.case]):
            rows.append(r); print(json.dumps(r), flush=True)
    a.output.write_text(json.dumps({"seed": SEED, "limit_seconds": LIMIT, "commit": "3502b1a4ffa33ae5e5e99edecada8a127f222a58", "rows": rows}, indent=1) + "\n")
