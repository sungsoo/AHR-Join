#!/usr/bin/env python3
"""Description only, after the verdicts of all plans (asked for by simulated reviews of round 38): settings of the published methods that the plans did not contain.
(1) BARGAIN with beta = .02, the variant that its authors propose (code: dense_z_confirm.py), for both targets, five scores and the perfect score, behind the free keys of experiment 17 with 1%, 10%
    and all of the label budget of AHR-Join and for the natural combinations of experiment 16 with 10% and all of it;
(2) SUPG (public rules) aimed at the residual with a quarter to four times the labels, for the same cases.

    python variants.py --profiles PROFILES_12 --work WORK_16 --free-profiles PROFILES_17 --free-work WORK_17 --output DIR [--processes 4]          writes DIR/variants.json
"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_h_confirm as h  # noqa: E402
import dense_z_confirm as dz  # noqa: E402

q, x, y, z = h.q, h.x, h.y, h.z; SEED, REPS, GOAL = 2202, 200, .95


def dense(c, sim, right, extra, s1, reps, rng):
    """as in dense_z_confirm.py; also the labels that are paid (every pair once)"""
    T = right + c.N; u = y.Whole(c.n0, c.rank, sim, right, extra); L = len(u.a); place = np.sort(u.partner[c.has]); own = np.flatnonzero(u.full[u.o]); r = []
    for _ in range(reps):
        s = dz.Search(L, lambda t: u.full[u.o[t]].astype(float), s1, rng, z.ALPHA); d, a = s.region(); S = rng.integers(0, d, s1 - len(s.seen)); pos = S[u.full[u.o[S]]]; t = z.threshold(pos, alpha=z.ALPHA / 2 + a) if len(pos) else None
        m = d if t is None else t + 1; pick = u.o[np.r_[S, np.fromiter(s.seen, int, len(s.seen))]]; got, ask, labels, done = u.verify(m, pick); g = int(got[c.has].sum())
        r.append((g / c.N, ((min(m, right) if m <= u.ne else right) + g) / T, labels + ask + int(c.asked[~done].sum()) + c.key_calls, labels, d == L, np.searchsorted(place, d) / c.N, np.searchsorted(own, m) / max(1, np.searchsorted(own, d))))
    v = np.array(r, float); f = lambda i: float(v[:, i].mean())
    return {"runs": reps, "low": float((v[:, 0] < GOAL).mean()), "recall": f(0), "p05": float(np.percentile(v[:, 0], 5)), "overall": f(1), "overall_missed": float((v[:, 1] < GOAL).mean()), "calls": f(2), "labels_paid": f(3), "whole_region": f(4), "partners_in_region": f(5), "short_in_region": float((v[:, 6] < GOAL).mean())}


def block(job):
    p, case, key, score, i, folder = job; base = "jaccard" if score == "perfect" else score; rng = np.random.default_rng([SEED, i]); c = x.Case(p, case, key, base, y.FLOOR.get(base, (0, .11))[1])
    out = {"workload": case, "key": key, "score": score, "partners": c.N, "pi": c.pi, "scan": int(c.scan.sum()) + c.key_calls}
    if c.N <= 100:
        return out | {"status": "exhaustive"}
    sim = np.load(Path(folder) / f"{case}_{key}_{base}.npy"); reps = REPS // (5 if len(sim) > min(h.HUGE, z.LARGE if key != "free" else h.HUGE) else 1); b = []
    while len(b) < 50:
        d = c.draw(rng); b.append(int(c.scan[d[1]].sum()) if d else int(c.scan.sum()))
    s1 = int(np.mean(b)); rows = {}; wrong = int((p[f"{case}|{key}|exact"] & ~p[f"{case}|{key}|right"]).sum())
    if score == "perfect":
        start = np.cumsum(c.n0) - c.n0; sim = .5 * sim.astype(float); at = start[c.has] + c.rank[c.has]; sim[at] = .6 + .4 * rng.random(len(at))
    for f in (.01, .1, 1) if key == "free" else (.1, 1):
        rows[f"BARGAIN .02, overall, x{f:g}"] = dense(c, sim, c.right, wrong, max(20, int(s1 * f)), reps, rng); rows[f"BARGAIN .02, residual, x{f:g}"] = dense(c, sim, 0, 0, max(20, int(s1 * f)), reps, rng)
    u = y.Whole(c.n0, c.rank, sim, 0, 0); L = len(u.a)
    for f in h.FACTORS:
        r = []
        for _ in range(reps):
            S, mass = u.sample(max(1, int(s1 * f)), rng); pick = u.o[S]; m = y.supg_count(u.a, u.full[pick], S, mass, z.COEF["official"], GOAL, public=True); got, ask, lab, done = u.verify(m, pick); r.append((got[c.has].mean(), lab + ask + int(c.asked[~done].sum()) + c.key_calls, m == L))
        v = np.array(r, float); rows[f"SUPG, residual, x{f:g}"] = {"runs": reps, "low": float((v[:, 0] < GOAL).mean()), "recall": float(v[:, 0].mean()), "calls": float(v[:, 1].mean()), "all_pairs": float(v[:, 2].mean())}
    return out | {"status": "sampled", "budget": s1, "pairs": len(sim), "rows": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for o in ("profiles", "work", "free-profiles", "free-work", "output"):
        ap.add_argument(f"--{o}", type=Path, required=True)
    ap.add_argument("--processes", type=int, default=4); a = ap.parse_args(); t0 = time.time(); f = a.output / "variants.json"
    if f.exists():
        sys.exit(f"{f} exists")
    P, F = dict(np.load(a.profiles)), dict(np.load(a.free_profiles)); cut = lambda p, c, k: {n: w for n, w in p.items() if n.startswith(f"{c}|{k}|")}
    todo = [(F, c, h.KEY, s, a.free_work) for c in (h.ALL, h.HALF) for s in (*h.SCORES, "perfect")] + [(P, c, k, s, a.work) for c in y.CONFIRM for k in q.v.KEYS for s in (*h.SCORES, "perfect")]; jobs = [(cut(p, c, k), c, k, s, i, w) for i, (p, c, k, s, w) in enumerate(todo)]; rows = []
    with ProcessPoolExecutor(a.processes) as ex:
        for r in ex.map(block, jobs[::-1]):                                    # the small cases first
            rows.insert(0, r); print(r["workload"], r["key"], r["score"], r["status"], {n.replace("BARGAIN .02", "B").replace("overall", "ov").replace("residual", "re"): (round(v["low"], 3), round(v["calls"] / r["scan"], 3)) for n, v in r.get("rows", {}).items()}, round(time.time() - t0), "s", flush=True)
    f.write_text(json.dumps({"seed": SEED, "beta": dz.BETA, "r": dz.R, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
