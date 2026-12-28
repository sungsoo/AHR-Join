#!/usr/bin/env python3
"""Runs the released engine with one cut on complete natural pairs (first key, Jaccard similarity) and compares it, call for call, with a literal loop written from the text of the paper.

    python check_engine_cut.py --data DIR --output engine_check.json                    (about a minute)
"""
import argparse, json, math, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "n_confirm/code"), str(HERE.parents[2] / "src"), str(HERE.parents[1])]
from check_engine import TokenCanonicalizer  # noqa: E402
from run_n_confirm import load  # noqa: E402
from scipy.stats import binom  # noqa: E402
from txagentrag.join.cut import OneCutJoinEngine  # noqa: E402
from txagentrag.join.models import JoinRecord  # noqa: E402
from txagentrag.join.presets import residual_contract  # noqa: E402

FLOOR, GOAL, ALPHA = .10, .95, .05


def reference(left, right, partners, seed):
    """the join as Sections 3.7 and 4 describe it, without any code of the engine or the runners"""
    index, out, W = {}, {}, []
    for i, r in enumerate(left):
        if r[1]:
            index.setdefault(json.dumps(r[1]), []).append(i)
    for q, r in enumerate(right):
        same = index.get(json.dumps(r[1]), []) if r[1] else []
        out.update({q: same[0]}) if len(same) == 1 else W.append(q)
    exact, post, lists = len(out), {}, {}
    for i, r in enumerate(left):
        for t in set(r[2]):
            post.setdefault(t, []).append(i)
    size = [len(set(r[2])) for r in left]
    for q in W:
        toks, common = set(right[q][2]), {}
        for t in toks:
            for i in post.get(t, ()):
                common[i] = common.get(i, 0) + 1
        s = [(c / (size[i] + len(toks) - c), i) for i, c in common.items()]; lists[q] = sorted((x for x in s if x[0] >= FLOOR), key=lambda x: (-x[0], x[1]))
    truth = lambda q, i: left[i][0] in partners.get(right[q][0], ())
    pool, inside = list(range(len(right))), set(W); random.Random(seed).shuffle(pool); n, seen, calls, values, visited = 10 ** 9, 0, 0, [], set()
    for q in pool:
        if q not in inside:
            continue
        seen += 1; visited.add(q)
        for place, (s, i) in enumerate(lists[q], 1):
            calls += 1
            if truth(q, i):
                out[q] = i; values.append(s / math.sqrt(place)); break
        if len(values) == 100 and q in out and n == 10 ** 9:
            n = max(100, math.ceil(len(W) * 99 / (seen - 1) / 40))
        if len(values) >= n:
            break
    c = max(k for k in range(n) if binom.cdf(k, n, 1 - GOAL) <= ALPHA); level = sorted(values)[c]; more = 0
    for q in W:
        if q not in visited:
            for place, (s, i) in enumerate(lists[q], 1):
                if s / math.sqrt(place) >= level:
                    more += 1
                    if truth(q, i):
                        out[q] = i; break
    return dict(n=n, calibration=calls, execution=more, exact=exact, matches=len(out), correct=sum(truth(q, i) for q, i in out.items()), cut=round(level, 12))


def compare(root, name, seed):
    left, right, partners = load(root, name); rec = lambda side, i, r: JoinRecord(f"{side}{i:06d}", json.dumps([side + r[0], r[1], sorted(r[2])]), {"block": "all"}, payload={"id": r[0]})
    L, R = [rec("L", i, r) for i, r in enumerate(left)], [rec("R", i, r) for i, r in enumerate(right)]
    contract = residual_contract(qualifier_keys=("block",), qualifier_weight=0.0, connectivity_tier="off", random_seed=seed, max_limit=0, sample_divisor=40, sample_basis="partners")
    e = OneCutJoinEngine(contract, canonicalizer=TokenCanonicalizer()); res = e.join(L, R, oracle=lambda a, b: a.payload["id"] in partners.get(b.payload["id"], ())); t, m = res.trace, res.mapping()
    mine = dict(n=t.calibration_target, calibration=t.calibration_oracle_calls, execution=t.execution_oracle_calls, exact=t.exact_raw_matches + t.exact_canonical_matches, matches=len(m),
                correct=sum(L[int(a[1:])].payload["id"] in partners.get(R[int(b[1:])].payload["id"], ()) for b, a in m.items()), cut=round(e.cut, 12)); ref = reference(left, right, partners, seed)
    return dict(pair=name, seed=seed, match=mine == ref, engine=mine, reference=ref)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    out = [compare(a.data, p, s) for p in ("DBLP-ACM", "Abt-Buy", "Amazon-Google") for s in (17, 29, 43)]; a.output.write_text(json.dumps({"all_match": all(r["match"] for r in out), "runs": out}, indent=1))
    for r in out:
        print(r["pair"], r["seed"], "match" if r["match"] else "DIFFERENT", r["engine"], "" if r["match"] else r["reference"])
