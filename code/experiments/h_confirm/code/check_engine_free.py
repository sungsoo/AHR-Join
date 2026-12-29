#!/usr/bin/env python3
"""Complete runs of the released engine with one cut on DBLP-Scholar (all queries, Jaccard similarity), with the first key and with the free keys of experiment 17,
compared call for call with a literal loop written from the text of the paper (reference() in ../../q_confirm/code/check_engine_cut.py). Description only, made after the verdicts.

    python check_engine_free.py --data PAIRS --output engine_large.json                 (some minutes)

The chain of free keys runs before the engine: a query that the chain links to a DBLP record gets the identity of this record, all other queries get none.
"""
import argparse, json, resource, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "q_confirm/code")]
import run_h_confirm as h  # noqa: E402
import check_engine_cut as c  # noqa: E402


def job(x):
    data, keys, seed = x; left, right, partners, *_ = h.v.load(data, h.ALL)
    if keys == "free":
        link = h.links(left, right, *h.records(data, h.ALL))[:, 0]; left = [(r[0], [f"L{i}"], r[2]) for i, r in enumerate(left)]; right = [(r[0], [f"L{k}"] if k >= 0 else None, r[2]) for r, k in zip(right, link)]
    rec = lambda side, i, r: c.JoinRecord(f"{side}{i:06d}", json.dumps([side + r[0], r[1], sorted(r[2])]), {"block": "all"}, payload={"id": r[0]}); L, R = [rec("L", i, r) for i, r in enumerate(left)], [rec("R", i, r) for i, r in enumerate(right)]; truth = lambda a, b: a.payload["id"] in partners.get(b.payload["id"], ())
    e = c.OneCutJoinEngine(c.residual_contract(qualifier_keys=("block",), qualifier_weight=0.0, connectivity_tier="off", random_seed=seed, max_limit=0, sample_divisor=40, sample_basis="partners"), canonicalizer=c.TokenCanonicalizer())
    t0 = time.time(); res = e.join(L, R, oracle=truth); took = time.time() - t0; peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30; t, m = res.trace, res.mapping()
    mine = dict(n=t.calibration_target, calibration=t.calibration_oracle_calls, execution=t.execution_oracle_calls, exact=t.exact_raw_matches + t.exact_canonical_matches, matches=len(m), correct=sum(L[int(a[1:])].payload["id"] in partners.get(R[int(b[1:])].payload["id"], ()) for b, a in m.items()), cut=round(e.cut, 12)); ref = c.reference(left, right, partners, seed)
    return dict(pair=h.ALL, keys=keys, seed=seed, queries=len(right), match=mine == ref, join_seconds=round(took, 1), peak_memory_gb=round(peak, 2), engine=mine, reference=ref)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--data", required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    if a.output.exists():
        sys.exit(f"{a.output} exists")
    from datetime import datetime
    start = datetime.now().isoformat(timespec="seconds")
    with ProcessPoolExecutor(2) as ex:
        out = list(ex.map(job, [(a.data, "free", 17), (a.data, "first", 17)]))
    a.output.write_text(json.dumps({"started": start, "ended": datetime.now().isoformat(timespec="seconds"), "all_match": all(r["match"] for r in out), "runs": out}, indent=1)); print(json.dumps(out, indent=1))
