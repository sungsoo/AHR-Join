#!/usr/bin/env python3
"""A description made after the verdicts of experiment 20: what shows a user that a score leaves many partners below its floor?

    python coverage.py --work WORK --output coverage.json          (some seconds)

(1) the share of the residual queries for which calibration finds a partner, per selecting score;
(2) a pilot: M random residual queries, each searched down to the floor of the learned score and down to the floor of the trigram similarity. How often does a one-sided sign test at level .05 show that the trigrams cover more partners, and how many questions does the pilot ask?
(3) K random residual queries with a partner, searched in full: how often does the exact test at level .05 show that more than 5% of all residual partners lie below the floor?
(4) the residual queries that one cut opens (at least one question) beside a scan, with the samples of run_m_confirm.py, for the learned score alone and for the two scores.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import run_m_confirm as m  # noqa: E402

SEED, RUNS, SIZES = 2403, 20000, (20, 40, 80)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--work", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args(); has, scan = {}, {}
    for s in m.SCORES:
        Q, _, facts = m.questions(a.work, s); c = m.lm.Residual(Q, Q["similarity"]); has[s], scan[s] = c.has, c.scan
    W, every = facts["residual queries"], facts["residual partners, all"]; rng = np.random.default_rng(SEED); t, l = has["trigram"], has["learned"]; both = scan["trigram"] + scan["learned"]; out = {"seed": SEED, "runs": RUNS, "residual queries": W, "residual partners, all": every, "share of residual queries with a partner above the floor": {s: float(h.mean()) for s, h in has.items()}}
    out["only trigrams, only learned, both"] = [int((t & ~l).sum()), int((l & ~t).sum()), int((t & l).sum())]; out["pilot"] = {}
    for M in SIZES:
        shown, ask = 0, 0.
        for _ in range(RUNS):
            i = rng.choice(W, M, replace=False); x, y = int((t[i] & ~l[i]).sum()), int((l[i] & ~t[i]).sum()); shown += x + y > 0 and binom.sf(x - 1, x + y, .5) <= .05; ask += both[i].sum()
        out["pilot"][str(M)] = {"shown": shown / RUNS, "questions": ask / RUNS}
    out["full searches"] = {}
    for K in SIZES:
        need = next(x for x in range(K + 1) if binom.sf(x - 1, K, .05) <= .05); out["full searches"][str(K)] = {"partners needed below the floor": need, "queries searched": K * W / every, "shown": {s: float(binom.sf(need - 1, K, 1 - h.sum() / every)) for s, h in has.items()}}
    out["queries opened"] = {}; Q, C, _ = m.questions(a.work, "learned"); base = Q["similarity"]; c0 = m.lm.Residual(Q, base); r = np.random.default_rng([m.SEED, m.SCORES.index("learned"), 0]); D = [c0.draw(r) for _ in range(m.REPS)]
    for order in ("learned", "trigram"):
        c = m.lm.Residual(Q, C[order]); O = m.lm.Cut(c, m.lm.spread(c, base)); best = np.full(c.W, -np.inf); np.maximum.at(best, O.q, O.sel["mixed"]); n, ask = [], []
        for size, drawn in D:
            vis = np.zeros(c.W, bool); vis[drawn] = True; level = m.q.cut(O.partner["mixed"][drawn[c.has[drawn]]], size); ask.append(O.deliver("mixed", level, vis)[1]); n.append(int(((vis & (c.n0 > 0)) | (best >= level)).sum()))
        out["queries opened"][order] = {"one cut": float(np.mean(n)), "scan": int((c.n0 > 0).sum()), "questions": float(np.mean(ask))}
    a.output.write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out, indent=1))
