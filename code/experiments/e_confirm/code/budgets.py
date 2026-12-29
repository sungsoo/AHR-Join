#!/usr/bin/env python3
"""After the verdicts, descriptive: SUPG and BARGAIN-U with two scores and other label budgets, on all nine tasks. In the planned comparison both get as many labels as AHR-Join asks questions for calibration.

    python budgets.py --results ../../../../results --output budgets.json

Seed 2704, 200 runs per cell. Uses the policies of run_o_confirm.py; one cut with 2,000 fresh samples stands beside them."""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / "o_confirm/code"))
import run_o_confirm as o  # noqa: E402

lm, y, z, q = o.lm, o.y, o.z, o.q
FACTORS, REPS, CUTS, SEED = (.5, 1, 1.5, 2, 3, 4), 200, 2000, 2704
TASKS = ("movies",) + tuple(o.CASES)


def job(x):
    root, tag = x; Z = np.load(root / ("m_confirm/pairs_movies.npz" if tag == "movies" else f"o_confirm/pairs_{tag}.npz")); Q = {k: Z[k] if Z[k].ndim else Z[k].item() for k in Z.files}; m = len(Q["similarity"]); Q["easy"] = np.zeros(m, bool)
    if tag == "movies":
        Q |= {"asked": np.zeros(len(Q["n0"]), int), "key_calls": 0}
    base = Q["similarity"]; c0, c = lm.Residual(Q, base), lm.Residual(Q, Q["trigram"]); rng = np.random.default_rng([SEED, TASKS.index(tag)]); O = lm.Cut(c, lm.spread(c, base)); r, cal = [], []
    for _ in range(CUTS):
        n, drawn = c0.draw(rng); vis = np.zeros(c.W, bool); vis[drawn] = True; r.append(O.deliver("mixed", q.cut(O.partner["mixed"][drawn[c.has[drawn]]], n), vis)); cal.append(int(c.scan[drawn].sum()))
    s0 = float(np.mean(cal)); out = {"case": tag, "partners": c.N, "one cut": lm.told(r), "labels of one cut": s0, "pairs": m, "rows": {}}
    for goal, right, extra in (("overall", c.right, int(Q["exact_wrong"])), ("residual", 0, 0)):
        u = y.Whole(c.n0, c.rank, np.maximum(c.sim, 0), right, extra); L = len(u.a)
        for f in FACTORS:
            s1 = int(round(f * s0)); R = {"BARGAIN-U": [], "SUPG": []}; every = dict.fromkeys(R, 0)

            def note(name, k, pick):
                got, ask, lab, done = u.verify(k, pick); R[name].append((got[c.has].mean(), lab + ask + int(c.asked[~done].sum()) + c.key_calls)); every[name] += k == L
            for _ in range(REPS):
                S = np.sort(rng.integers(0, L, s1)); pick = u.o[S]; t = z.threshold(rng.permutation(S[u.full[pick]])) if u.full[pick].any() else None; note("BARGAIN-U", L if t is None else t + 1, pick)
                S, mass = u.sample(s1, rng); pick = u.o[S]; note("SUPG", y.supg_count(u.a, u.full[pick], S, mass, z.COEF["official"], q.GOAL, public=True), pick)
            for name, t in R.items():
                out["rows"][f"{name}, {goal}, x{f}"] = lm.told(t) | {"all_pairs": every[name] / REPS}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--results", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    with ProcessPoolExecutor(3) as ex:
        rows = list(ex.map(job, [(a.results, t) for t in TASKS]))
    a.output.write_text(json.dumps({"note": __doc__, "runs": REPS, "factors": FACTORS, "rows": rows}, indent=1) + "\n")
    for r in rows:
        print(r["case"], "| one cut", round(r["one cut"]["calls"]), f"short {r['one cut']['low']:.3f}")
        for g in ("overall", "residual"):
            for n in ("BARGAIN-U", "SUPG"):
                print(f"   {n:9s} {g:8s}", " | ".join(f"x{f}: {v['calls'] / r['one cut']['calls']:.2f} short {v['low']:.3f} rec {v['recall']:.3f} all {v['all_pairs']:.2f}" for f in FACTORS for v in [r["rows"][f"{n}, {g}, x{f}"]]))
