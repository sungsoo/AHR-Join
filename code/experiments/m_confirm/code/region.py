#!/usr/bin/env python3
"""Why the released BARGAIN with beta = .02 falls short on one natural case where our version does not.

    python region.py --code CLONE --pairs DIR --output FILE          CLONE and DIR as in original_bargain.py

The search of the released code tests the same window twice. The second test continues with the pairs that the first one did not draw, so partners that the first test saw are missing from it.
We count the regions it selects as released, and after clearing its memory of drawn pairs before the second search (one line; nothing else is changed).
"""
import argparse, collections, json
from pathlib import Path

import numpy as np

import original_bargain as b

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--code", type=Path, required=True); ap.add_argument("--pairs", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--case", default="abt_further"); ap.add_argument("--runs", type=int, default=200); a = ap.parse_args()
    R, Score, Truth = b.released(a.code); Q = dict(np.load(a.pairs / f"pairs_{a.case}.npz")); Q["easy"] = np.zeros(len(Q["similarity"]), bool); c = b.lm.Residual(Q, Q["trigram"]); rng = np.random.default_rng([b.SEED, 0]); s1 = int(np.mean([int(c.scan[c.draw(rng)[1]].sum()) for _ in range(200)]))
    u = b.y.Whole(c.n0, c.rank, np.maximum(c.sim, 0), 0, 0); L = len(u.a); label = u.full[u.o]; first, second = (f"_BARGAIN_R__find_sample_region_{k}_search" for k in ("exp", "binary")); outer, inner = getattr(R, first), getattr(R, second); seen = []

    def spy(self, data_idxs, *rest):
        r = outer(self, data_idxs, *rest); seen.append(len(data_idxs) - r[0]); return r

    def afresh(self, *rest):
        self.sampler.sampled_at_threshs = {}; return inner(self, *rest)
    setattr(R, first, spy); out = {"case": a.case, "goal": "residual", "beta": b.dz.BETA, "budget": s1, "pairs": L, "partners": c.N, "runs": a.runs, "rows": []}
    for name, f in (("as released", inner), ("second search draws afresh", afresh)):
        setattr(R, second, f); seen.clear()
        for i in range(a.runs):
            R(Score(u.a), Truth(label), delta=b.z.ALPHA, target=b.q.GOAL, budget=s1, beta=b.dz.BETA, r=b.dz.R, seed=10_000 + i).process(np.arange(L))
        out["rows"].append({"search": name, "regions": [{"pairs": int(d), "runs": n, "partners": int(label[:d].sum()), "partners in the last window": int(label[max(0, d - b.dz.R):d].sum())} for d, n in sorted(collections.Counter(seen).items())]})
    a.output.write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out))
