#!/usr/bin/env python3
"""Complete runs of the released engine on the two tables of movies with the similarity by fields (floor .5, one cut), compared call for call with the literal loop of ../../o_confirm/code/check_engine_order.py.

    python check_engine.py --work WORK20 --pairs DIR --output engine_check.json          (some minutes; DIR holds pairs_fields.npz)
"""
import argparse, csv, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[1] / "m_confirm/code"), str(HERE.parents[1] / "o_confirm/code")]
import run_m_confirm as m  # noqa: E402
import check_engine_order as e  # noqa: E402

c, FLOOR = e.c, .5


def job(x):
    work, pairs, seed = x; (left, right), _ = m.tables(work); own = {}
    for r in csv.DictReader(open(work / "reference.csv", encoding="utf-8"), delimiter="|"):
        own.setdefault(int(r["D1"]), set()).add(int(r["D2"]))
    link = np.load(work / "links.npz")["link"][:, 0].tolist(); Z = np.load(pairs / "pairs_fields.npz"); table, order, lists = {}, {}, {}
    for q, l, s in zip(np.repeat(Z["residual"], Z["n0"]).tolist(), Z["left"].tolist(), Z["similarity"].tolist()):
        if s >= FLOOR:
            table.setdefault(f"R{q}", {})[f"L{l}"] = s; order[f"L{l:06d}", f"R{q:06d}"] = s; lists.setdefault(q, []).append((s, s, l))
    for v in lists.values():
        v.sort(key=lambda a: (-a[0], -a[1], a[2]))
    rec = lambda side, i, k: c.JoinRecord(f"{side}{i:06d}", json.dumps([f"{side}{i}", k]), {"block": "all"}, payload={"at": i}); L = [rec("L", i, [f"L{i}"]) for i in range(len(left))]; R = [rec("R", i, [f"L{k}"] if k >= 0 else None) for i, k in enumerate(link)]; truth = lambda q, l: l in own.get(q, ())
    contract = c.residual_contract(qualifier_keys=("block",), qualifier_weight=0.0, connectivity_tier="off", random_seed=seed, max_limit=0, sample_divisor=40, sample_basis="partners", floor=FLOOR, threshold=FLOOR + .001); engine = c.OneCutJoinEngine(contract, order=lambda a, b: order[a.key, b.key], order_name="similarity by fields", canonicalizer=e.Stored(table))
    t0 = time.time(); res = engine.join(L, R, oracle=lambda a, b: truth(b.payload["at"], a.payload["at"])); took = time.time() - t0; t, found = res.trace, res.mapping()
    mine = dict(n=t.calibration_target, calibration=t.calibration_oracle_calls, execution=t.execution_oracle_calls, matches=len(found), correct=sum(truth(int(b[1:]), int(a[1:])) for b, a in found.items()), cut=round(engine.cut, 12)); exact = {q: k for q, k in enumerate(link) if k >= 0}; ref = e.reference(lists, exact, truth, [q for q, k in enumerate(link) if k < 0], len(right), seed)
    return dict(case="movies, by fields", seed=seed, queries=len(right), match=mine == ref, join_seconds=round(took, 1), status=t.certificate_status, engine=mine, reference=ref)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--work", type=Path, required=True); ap.add_argument("--pairs", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args(); start = datetime.now().isoformat(timespec="seconds")
    with ProcessPoolExecutor(3) as ex:
        out = list(ex.map(job, [(a.work, a.pairs, s) for s in (17, 29, 43)]))
    a.output.write_text(json.dumps({"started": start, "ended": datetime.now().isoformat(timespec="seconds"), "all_match": all(r["match"] for r in out), "runs": out}, indent=1) + "\n"); print(json.dumps(out, indent=1))
