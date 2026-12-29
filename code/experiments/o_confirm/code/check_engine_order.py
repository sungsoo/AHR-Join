#!/usr/bin/env python3
"""Complete runs of the released engine with one cut and two scores, compared call for call with a literal loop: the learned score with its floor of .01 decides which pairs are candidates, the trigram similarity orders them.

    python check_engine_order.py --data PAIRS --pairs OUTPUT_OF_PREPARE --output engine_check.json          (some minutes)

DBLP-Scholar behind the free keys (all queries) and three pairs with the first key. The scores come from pairs_*.npz. The free keys run before the engine, as in ../../h_confirm/code/check_engine_free.py.
"""
import argparse, json, math, random, resource, sys, time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "q_confirm/code")]
import run_o_confirm as o  # noqa: E402
import check_engine_cut as c  # noqa: E402

FLOOR = .01


class Stored:
    """identity = the exact key, similarity = the stored learned score (0 for a pair that it does not keep)"""
    fingerprint_family, config_label, policy = "learned score", "stored", SimpleNamespace(label="stored")

    def __init__(self, table):
        self.table = table

    def canonicalize(self, text):
        rid, key = json.loads(text); return SimpleNamespace(raw=f"record\t{rid}", inchikey=json.dumps(key) if key else None, canonical_smiles=None, fingerprint=rid)

    def tanimoto(self, a, b):
        return self.table.get(b.fingerprint, {}).get(a.fingerprint, 0.)

    def bulk_tanimoto(self, items, query):
        own = self.table.get(query.fingerprint, {}); return [own.get(a.fingerprint, 0.) for a in items]


def reference(lists, exact, truth, W, queries, seed):
    pool = list(range(queries)); random.Random(seed).shuffle(pool); inside = set(W); out, values, visited, calls, n, seen = dict(exact), [], set(), 0, 10 ** 9, 0
    for q in pool:
        if q not in inside:
            continue
        seen += 1; visited.add(q)
        for place, (t, s, i) in enumerate(lists.get(q, ()), 1):
            calls += 1
            if truth(q, i):
                out[q] = i; values.append(t / math.sqrt(place)); break
        if len(values) == 100 and q in out and n == 10 ** 9:
            n = max(100, math.ceil(len(W) * 99 / (seen - 1) / 40))
        if len(values) >= n:
            break
    k = max(k for k in range(n) if c.binom.cdf(k, n, 1 - c.GOAL) <= c.ALPHA); level = sorted(values)[k]; more = 0
    for q in W:
        if q not in visited:
            for place, (t, s, i) in enumerate(lists.get(q, ()), 1):
                if t / math.sqrt(place) < level:
                    break
                more += 1
                if truth(q, i):
                    out[q] = i; break
    return dict(n=n, calibration=calls, execution=more, matches=len(out), correct=sum(truth(q, i) for q, i in out.items()), cut=round(level, 12))


def job(x):
    data, pairs, tag, seed = x; case, key = o.CASES[tag]; left, right, partners, *_ = o.v.load(data, case); Z = np.load(pairs / f"pairs_{tag}.npz"); identity = None
    if key == "free":
        link = o.h.links(left, right, *o.h.records(data, case))[:, 0]; identity = [f"L{i}" for i in range(len(left))], [f"L{k}" if k >= 0 else None for k in link]
    table, order, lists = {}, {}, {}
    for q, l, s, t in zip(np.repeat(Z["residual"], Z["n0"]).tolist(), Z["left"].tolist(), Z["similarity"].tolist(), Z["trigram"].tolist()):
        table.setdefault(f"R{q}", {})[f"L{l}"] = s; order[f"L{l:06d}", f"R{q:06d}"] = t; lists.setdefault(q, []).append((t, s, l))
    for v in lists.values():
        v.sort(key=lambda a: (-a[0], -a[1], a[2]))
    keys = identity or ([r[1] for r in left], [r[1] for r in right]); L, R = [[c.JoinRecord(f"{side}{i:06d}", json.dumps([f"{side}{i}", k]), {"block": "all"}, payload={"id": r[0]}) for i, (r, k) in enumerate(zip(rows, ks))] for side, rows, ks in (("L", left, keys[0]), ("R", right, keys[1]))]
    contract = c.residual_contract(qualifier_keys=("block",), qualifier_weight=0.0, connectivity_tier="off", random_seed=seed, max_limit=0, sample_divisor=40, sample_basis="partners", floor=FLOOR, threshold=FLOOR + .001)
    e = c.OneCutJoinEngine(contract, order=lambda a, b: order[a.key, b.key], order_name="cosine of TF-IDF vectors of character trigrams", canonicalizer=Stored(table)); t0 = time.time()
    res = e.join(L, R, oracle=lambda a, b: a.payload["id"] in partners.get(b.payload["id"], ())); took = time.time() - t0; t, m = res.trace, res.mapping(); truth = lambda q, i: left[i][0] in partners.get(right[q][0], ())
    mine = dict(n=t.calibration_target, calibration=t.calibration_oracle_calls, execution=t.execution_oracle_calls, matches=len(m), correct=sum(truth(int(b[1:]), int(a[1:])) for b, a in m.items()), cut=round(e.cut, 12)); where = {}
    for i, k in enumerate(keys[0]):
        where.setdefault(json.dumps(k), []).append(i)
    exact = {q: where[json.dumps(k)][0] for q, k in enumerate(keys[1]) if k and len(where.get(json.dumps(k), ())) == 1}; W = [q for q in range(len(right)) if q not in exact]; assert W == Z["residual"].tolist()
    ref = reference(lists, exact, truth, W, len(right), seed); return dict(case=tag, seed=seed, queries=len(right), match=mine == ref, join_seconds=round(took, 1), peak_memory_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30, 2), status=t.certificate_status, engine=mine, reference=ref)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--data", required=True); ap.add_argument("--pairs", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args(); start = datetime.now().isoformat(timespec="seconds")
    with ProcessPoolExecutor(3, max_tasks_per_child=1) as ex:
        out = list(ex.map(job, [(a.data, a.pairs, t, s) for t, s in (("scholar_free", 17), ("acm_first", 17), ("abt_first", 17), ("google_first", 17), ("acm_first", 29), ("abt_first", 29), ("google_first", 29))]))
    a.output.write_text(json.dumps({"started": start, "ended": datetime.now().isoformat(timespec="seconds"), "all_match": all(r["match"] for r in out), "runs": out}, indent=1))
    for r in out:
        print(r["case"], r["seed"], "match" if r["match"] else "DIFFERENT", r["join_seconds"], "s", r["engine"], "" if r["match"] else r["reference"])
