#!/usr/bin/env python3
"""Description only, after the verdicts of all plans: how do policies behind the FIRST key treat the partners that the FURTHER key also leaves?
Percentages of short runs behind the two keys refer to different sets of partners. This script puts them on the same set.

    python same_records.py --profiles PROFILES --work WORK --output DIR            writes DIR/same.json

H is the set of residual partners above the floor that the further key leaves. For every natural pair and score with a sampled residual behind the first key we run SUPG (public code) and BARGAIN (beta = 0)
with the overall and the residual target, and one cut (order s / sqrt i), all behind the first key, and record the recall on H. Budgets and numbers of runs as in experiments 14 to 16; new seeds.
"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_q_confirm as q  # noqa: E402

z, y, x = q.z, q.y, q.x
SEED, CUTS, GOAL = 1904, 2000, .95


def describe(r):
    a = np.array(r, float); return {"runs": len(a), "low": float((a[:, 0] < GOAL).mean()), "recall": float(a[:, 0].mean()), "low_hard": float((a[:, 1] < GOAL).mean()), "recall_hard": float(a[:, 1].mean()), "calls": float(a[:, 2].mean())}


def block(job):
    p, case, score, i, folder = job; theta = y.FLOOR.get(score, (0, .11))[1]; c, r = (x.Case(p, case, k, score, theta) for k in ("name", "rare"))
    res = {k: ~p[f"{case}|{k}|exact"] for k in ("name", "rare")}; left = np.zeros(len(res["name"]), bool); left[np.flatnonzero(res["rare"])[r.has]] = True; H = left[res["name"]]; assert not (H & ~c.has).any() and H.sum() == r.N
    out = {"workload": case, "score": score, "partners_first": c.N, "partners_further": r.N, "pi_first": c.pi, "scan": int(c.scan.sum()) + c.key_calls}
    if c.N <= 100 or not H.any():
        return out | {"status": "exhaustive"}
    rng = np.random.default_rng([SEED, i]); sim = np.load(Path(folder) / f"{case}_name_{score}.npy"); O = q.Orders(c, sim); rows, b = {}, []
    note = lambda name, got, calls: rows.setdefault(name, []).append((got[c.has].mean(), got[H].mean(), calls))
    for _ in range(CUTS):
        d = c.draw(rng)
        if d is None:
            note("one cut", c.has, out["scan"]); continue
        n, drawn = d; vis = np.zeros(c.W, bool); vis[drawn] = True; b.append(int(c.scan[drawn].sum())); value = q.cut(O.partner["mixed"][drawn[c.has[drawn]]], n)
        note("one cut", c.has & ((O.partner["mixed"] >= value) | vis), O.deliver("mixed", value, vis)[1])
    s, reps = int(np.mean(b)), z.REPS if len(sim) <= z.LARGE else z.REPS // 5; wrong = int((p[f"{case}|name|exact"] & ~p[f"{case}|name|right"]).sum())
    for goal, right, extra in (("overall", c.right, wrong), ("residual", 0, 0)):
        u = y.Whole(c.n0, c.rank, sim, right, extra); L = len(u.a)
        for _ in range(reps):
            S = u.cdf.searchsorted(np.sort(rng.random(s)), side="right"); pick = u.o[S]; m = z.supg_count(u.a, u.full[pick], S, (1 / L) / u.w[S], z.COEF["official"], GOAL, public=True)
            got, ask, lab, done = u.verify(m, pick); note(f"SUPG, {goal}", got & c.has, lab + ask + int(c.asked[~done].sum()) + c.key_calls)
            S = np.sort(rng.integers(0, L, s)); pick = u.o[S]; t = z.threshold(rng.permutation(S[u.full[pick]])); got, ask, lab, done = u.verify(L if t is None else t + 1, pick); note(f"BARGAIN, {goal}", got & c.has, lab + ask + int(c.asked[~done].sum()) + c.key_calls)
    return out | {"status": "sampled", "rows": {n: describe(r) for n, r in rows.items()}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--profiles", type=Path, required=True); ap.add_argument("--work", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--processes", type=int, default=4); a = ap.parse_args(); t0 = time.time()
    if (a.output / "same.json").exists():
        sys.exit("same.json exists")
    a.output.mkdir(parents=True, exist_ok=True); p = dict(np.load(a.profiles)); jobs = [({n: v for n, v in p.items() if n.startswith(f"{c}|")}, c, s, i, a.work) for i, (c, s) in enumerate((c, s) for c in y.CONFIRM for s in q.SCORES)]; rows = []
    with ProcessPoolExecutor(a.processes) as ex:
        for j, r in zip(jobs, ex.map(block, jobs)):
            rows.append(r); print(*j[1:3], r["status"], round(time.time() - t0), "s", flush=True)
    (a.output / "same.json").write_text(json.dumps({"seed": SEED, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
