#!/usr/bin/env python3
"""Compares our re-implementation of the conventions of the public SUPG code with the original program (stanford-futuredata/supg, commit cff4e7eb, unchanged) on the natural pairs.

    python check_supg_natural.py --supg SUPG_SOURCE --profiles PROFILES --work WORK --output FILE

Both get the same proxy scores, labels and samples; compared is the number of pairs above the threshold. Every case of experiment 14 with at most five million candidate pairs, both scopes, 20 samples each.
"""
import argparse, json, sys, types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_z_confirm as z  # noqa: E402
from gate_supg import official_count  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--supg", required=True); ap.add_argument("--profiles", type=Path, required=True); ap.add_argument("--work", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    sys.path.insert(0, a.supg); sys.modules.setdefault("feather", types.ModuleType("feather")); p = dict(np.load(a.profiles)); rows = []; rng = np.random.default_rng(1804)
    for case in z.CASES:
        for key in z.v.KEYS:
            for score in z.SCORES[:-1]:
                q = {n: v for n, v in p.items() if n.startswith(f"{case}|{key}|")}; c, sim, s = z.load(q, case, key, score, a.work, rng)
                if sim is None or len(sim) > z.LARGE:
                    continue
                wrong = int((p[f"{case}|{key}|exact"] & ~p[f"{case}|{key}|right"]).sum())
                for goal, right, extra in (("overall", c.right, wrong), ("residual", 0, 0)):
                    u = z.y.Whole(c.n0, c.rank, sim, right, extra); lab = u.full[u.o]; same = every = 0
                    for _ in range(20):
                        S = np.sort(u.cdf.searchsorted(rng.random(s), side="right")); mine = z.supg_count(u.a, lab[S], S, (1 / len(u.a)) / u.w[S], z.COEF["official"], z.GOAL, public=True); its = official_count(u.a, lab, S, z.GOAL, .05); same += mine == its; every += its == len(u.a)
                    rows.append(dict(workload=case, key=key, score=score, scope=goal, samples=20, same=same, selects_all=every))
    n, k = sum(r["samples"] for r in rows), sum(r["same"] for r in rows); a.output.write_text(json.dumps({"samples": n, "same": k, "rows": rows}, indent=1)); print(n, k, [r for r in rows if r["same"] < r["samples"]][:5])
