#!/usr/bin/env python3
"""Description only, after the verdicts of experiment 15: BARGAIN with beta = .02 and r = 150, the adaptive variant for recall targets (BARGAIN_R-A).

    python dense_z_confirm.py --profiles PROFILES --work WORK --output DIR            writes DIR/dense.json

Half of the labels search for the end of the dense region: windows of r pairs at the distances 2r, 4r, 8r, ... from the top of the order are sampled without replacement
until a window is certified to hold less than beta partners per pair. A binary search moves the end up if the other half of the labels is too few for the region. The rest of
the labels is drawn uniformly with replacement from the region, and the threshold is chosen as with beta = 0. Without a certified threshold the whole region is selected.
The guarantee covers the partners in the dense region only. Written from the public code (ucbepic/BARGAIN, BARGAIN_R.py); differences: the mean of the test without replacement
uses the number of pairs that are left (the code is off by one), the binary search ends when a window cannot shrink any more (the code would not end),
the bet of the test without replacement is limited with the mean of each step (the code uses the last mean for all steps),
and the partners found while searching are delivered as well. Budgets, scopes and accounting are those of run_z_confirm.py.
"""
import argparse, json, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_z_confirm as z  # noqa: E402

BETA, R, SEED = .02, 150, 1803


def below(obs, m, alpha, N):
    """anytime betting test, without replacement from N: is the mean certified to be below m?"""
    n = len(obs); i = np.arange(1, n + 1); mu = (.5 + np.cumsum(obs)) / (i + 1); var = (.25 + np.cumsum((obs - mu) ** 2)) / (i + 1); prev = np.r_[.25, var[:-1]]
    mi = np.clip((N * m - np.r_[0, np.cumsum(obs)[:-1]]) / (N - i + 1), 0, 1); lam = np.minimum(np.sqrt(2 * math.log(2 / alpha) / (i * np.log(i + 1) * prev)), .75 / (1 - mi).clip(1e-12))
    return bool(np.cumsum(np.log((1 - lam * (obs - mi)).clip(1e-300))).max() >= math.log(1 / alpha))


class Search:
    """places run from 0 (highest score); lab(places) gives the labels"""

    def __init__(self, n, lab, budget, rng, alpha):
        self.n, self.lab, self.budget, self.rng, self.alpha, self.seen = n, lab, budget, rng, alpha, set()

    def sparse(self, d, a, limit):
        """is the window of R pairs that ends at distance d from the top certified to be sparse?"""
        w = self.rng.permutation(np.arange(max(0, d - R), d)); obs = np.zeros(0)
        for s in range(0, len(w), 10):
            left = limit - len(self.seen)
            if left <= 0:
                return False
            new = w[s:s + min(10, left)]; self.seen.update(new.tolist()); obs = np.r_[obs, self.lab(new)]
            if obs.mean() > 2 * BETA:
                return False
            if len(obs) >= len(w):
                return obs.mean() < BETA
            if below(obs, BETA, a, R):
                return True
        return obs.mean() < BETA

    def region(self):
        """(size of the region, error share left for the threshold)"""
        n, reg = self.n, self.budget // 2; est = self.budget - reg; E = self.alpha / 4; B = self.alpha / 8; d = 2 * R
        while d <= n - n // 2:
            E /= 2
            if self.sparse(d, E, reg):
                if reg - len(self.seen) + est >= d / 2:
                    return d, B
                last, e = d, d // 2
                while 0 < e < last and self.sparse(e, B, reg):
                    last, e = e, e // 2
                return last, 0.
            d *= 2
        return n, E + B


def block(job):
    p, case, key, score, i, folder = job; rng = np.random.default_rng([SEED, i]); c, sim, s1 = z.load(p, case, key, score, folder, rng)
    out = {"workload": case, "key": key, "score": score, "partners": c.N, "right": c.right, "pi": c.pi, "scan": int(c.scan.sum()) + c.key_calls}
    if sim is None:
        return out | {"status": "exhaustive"}
    wrong = int((p[f"{case}|{key}|exact"] & ~p[f"{case}|{key}|right"]).sum()); reps = z.REPS if len(sim) <= z.LARGE else z.REPS // 5; rows = {}
    for goal, right, extra in (("overall", c.right, wrong), ("residual", 0, 0)):
        T = right + c.N; u = z.y.Whole(c.n0, c.rank, sim, right, extra); L = len(u.a); place = np.sort(u.partner[c.has]); r = []; own = np.sort(np.r_[np.flatnonzero(u.full[u.o])]) if L else None
        for _ in range(reps):
            q = Search(L, lambda t: u.full[u.o[t]].astype(float), s1, rng, z.ALPHA); d, a = q.region(); S = rng.integers(0, d, s1 - len(q.seen)); pos = S[u.full[u.o[S]]]
            t = z.threshold(pos, alpha=z.ALPHA / 2 + a) if len(pos) else None; m = d if t is None else t + 1; pick = u.o[np.r_[S, np.fromiter(q.seen, int, len(q.seen))]]
            got, ask, labels, done = u.verify(m, pick); g = int(got[c.has].sum()); inside = int(np.searchsorted(own, d))
            r.append((g / c.N, ((min(m, right) if m <= u.ne else right) + g) / T, labels + ask + int(c.asked[~done].sum()) + c.key_calls, d == L, np.searchsorted(place, d) / c.N, np.searchsorted(own, m) / max(1, inside)))
        v = np.array(r, float); rows[goal] = {"runs": len(v), "recall": v[:, 0].mean(), "p05": float(np.percentile(v[:, 0], 5)), "low": float((v[:, 0] < z.GOAL).mean()), "overall": v[:, 1].mean(), "overall_missed": float((v[:, 1] < z.GOAL).mean()), "calls": v[:, 2].mean(),
                                              "whole_region": v[:, 3].mean(), "partners_in_region": v[:, 4].mean(), "short_in_region": float((v[:, 5] < z.GOAL).mean())}
    return out | {"status": "sampled", "budget": s1, "pairs": len(sim), "rows": rows}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--profiles", type=Path, required=True); ap.add_argument("--work", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--processes", type=int, default=4); a = ap.parse_args(); t0 = time.time()
    if (a.output / "dense.json").exists():
        sys.exit("dense.json exists")
    a.output.mkdir(parents=True, exist_ok=True); p = dict(np.load(a.profiles)); jobs = [(c, k, s) for c in z.CASES for k in z.v.KEYS for s in z.SCORES]
    jobs = [({n: q for n, q in p.items() if n.startswith(f"{c}|")}, c, k, s, i, a.work) for i, (c, k, s) in enumerate(jobs)]; rows = []
    with ProcessPoolExecutor(a.processes) as ex:
        for j, r in zip(jobs, ex.map(block, jobs)):
            rows.append(r); print(*j[1:4], r["status"], *([round(r["rows"][g][f], 3) for g in ("overall", "residual") for f in ("low", "short_in_region", "partners_in_region")] + [round(r["rows"]["residual"]["calls"] / r["scan"], 3)] if r["status"] == "sampled" else []), round(time.time() - t0), "s", flush=True)
    (a.output / "dense.json").write_text(json.dumps({"seed": SEED, "beta": BETA, "r": R, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
