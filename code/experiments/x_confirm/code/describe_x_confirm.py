#!/usr/bin/env python3
"""After the verdicts of experiment 13 (descriptive): SUPG with an overall target and the similarity itself as proxy.

    python describe_x_confirm.py --profiles PROFILES --data PAIRS --output FILE

The planned runs use 1/(1+rank) as proxy, which gives all first candidates the same value; the public code then cuts among equal values. The similarity has few ties.
Same samples of partners, label budgets, target and verification as in run_x_confirm.py; 200 runs. The lexical scores only: the learned one needs the embedding.
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_x_confirm as x  # noqa: E402

v = x.v; RUNS = 200


def candidates(root, case, key, score):
    """scores of the candidates of every residual query, best first, as in run_v_confirm.profile()"""
    left, right, partners, *_ = v.load(root, case); sc = v.Scorer(left, np.ones((len(left), 2), np.float32)); index, by_key = {}, {}
    for i, r in enumerate(left):
        by_key.setdefault(r[1], []).append(i)
        for t in r[2]:
            index.setdefault(t, []).append(i)
    pos = {r[0]: i for i, r in enumerate(left)}; out = []
    for a in range(0, len(right), v.CHUNK):
        part = right[a:a + v.CHUNK]; w = [r[2] for r in part]
        if score == "jaccard":
            common = sc.cosine("jaccard", w); s = np.round(common / np.maximum(np.array([len(t) for t in w])[:, None] + sc.kinds["jaccard"][4] - common, 1), 12)
        else:
            s = sc.cosine(score, [sc.grams(t) for t in w] if score == "trigram" else w)
        for i, r in enumerate(part):
            own = {pos[t] for t in partners.get(r[0], ())}; asked, found = [], False
            if r[1] is not None and len(by_key.get(r[1], [])) == 1:
                continue
            for j in v.proposals(r[2], index) if key == "rare" else ():
                asked.append(j); found = j in own
                if found:
                    break
            if not found:
                k = np.flatnonzero(s[i] >= v.Z0); k = np.setdiff1d(k, asked) if asked else k; out.append(-np.sort(-s[i][k]))
    return out


def run(job):
    root, p, case, key, score, i = job; c = x.Case(p, case, key, score); lists = candidates(root, case, key, score); assert np.array_equal([len(s) for s in lists], c.n0)
    rng = np.random.default_rng([x.SEED, 70, i]); wrong = int((p[f"{case}|{key}|exact"] & ~p[f"{case}|{key}|right"]).sum()); draws = []; flat = np.concatenate(lists)
    while len(draws) < RUNS:
        d = c.draw(rng)
        if d:
            draws.append(int(c.scan[d[1]].sum()))
    return {"workload": case, "key": key, "score": score, "partners": c.N, "scan": int(c.scan.sum()) + c.key_calls, **x.supg_whole(c.n0, c.rank, c.right, wrong, {"similarity": lambda j: flat}, draws, rng, c.key_calls, c.asked)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--profiles", type=Path, required=True); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args(); p = dict(np.load(a.profiles))
    jobs = [(a.data, {k: y for k, y in p.items() if k.startswith(f"{c}|{k2}|")}, c, k2, s, i) for i, (c, k2, s) in enumerate(z for z in x.SUPG_CASES if z[2] != "learned")]
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(run, jobs))
    a.output.write_text(json.dumps({"status": "descriptive, after the verdicts", "goal": x.SUPG_GOAL, "samples": RUNS, "rows": rows}, indent=1))
    for r in rows:
        print(r["workload"][:14], r["key"], r["score"], *[f"{k.split(', ')[1][:6]}: res {z['recall']:.3f} low {z['low']:.3f} over {z['overall']:.3f} miss {z['overall_missed']:.3f} calls {z['calls']:.0f} all {z['all_pairs']:.2f} |" for k, z in r.items() if ", " in k])
