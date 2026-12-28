#!/usr/bin/env python3
"""Runs the released engine on DBLP-ACM and Abt-Buy and compares it, call for call, with the counts of the experiment runner.

    python check_engine.py --data DIR --output engine_check.json
The engine samples from the batch itself with the contract of ``residual_contract``; the runner then receives the same sample.
"""
from __future__ import annotations

import argparse, json, math, random, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "src"), str(HERE.parents[1])]
from run_n_confirm import GOAL, T0, KWorkload, load, profile, select  # noqa: E402
from source_hash import source_hash  # noqa: E402
from txagentrag.join.engine import AHRJoinEngine  # noqa: E402
from txagentrag.join.models import JoinRecord  # noqa: E402
from txagentrag.join.presets import residual_contract  # noqa: E402


class TokenCanonicalizer:
    """identity = the exact key of plan.toml, similarity = Jaccard similarity of the tokens"""
    fingerprint_family, config_label, policy = "token_jaccard", "tokens=v1", SimpleNamespace(label="tokens")

    def canonicalize(self, text):
        rid, key, toks = json.loads(text)
        return SimpleNamespace(raw=f"record\t{rid}", inchikey=json.dumps(key) if key else None, canonical_smiles=None, fingerprint=frozenset(toks))

    @staticmethod
    def tanimoto(a, b):
        x = len(a.fingerprint & b.fingerprint)
        return x / (len(a.fingerprint) + len(b.fingerprint) - x) if x else 0.0

    def bulk_tanimoto(self, items, query):
        return [self.tanimoto(a, query) for a in items]


def compare(root, name, seed, cap=0, divisor=40, basis="queries"):
    left, right, partners = load(root, name); w = KWorkload(profile(left, right, partners))
    rec = lambda side, i, r: JoinRecord(f"{side}{i:06d}", json.dumps([side + r[0], r[1], sorted(r[2])]), {"block": "all"}, payload={"id": r[0]})
    L, R = [rec("L", i, r) for i, r in enumerate(left)], [rec("R", i, r) for i, r in enumerate(right)]
    contract = residual_contract(qualifier_keys=("block",), qualifier_weight=0.0, connectivity_tier="off", random_seed=seed,
                                 max_limit=cap, sample_divisor=divisor, sample_basis=basis)
    res = AHRJoinEngine(contract, canonicalizer=TokenCanonicalizer()).join(L, R, oracle=lambda a, b: a.payload["id"] in partners.get(b.payload["id"], ()))
    tr, n = res.trace, max(100, math.ceil(w.n_res / divisor)) if basis == "queries" else 10**9
    pool = list(range(len(R))); random.Random(seed).shuffle(pool)                 # the order in which the engine draws
    where, order, got = {int(q): i for i, q in enumerate(w.res)}, [], 0
    for i in pool:
        if i in where:
            order.append(where[i]); got += bool(w.has[where[i]])
            if basis == "partners" and got == 100 and w.has[where[i]]:
                n = max(100, math.ceil(w.n_res * 99 / (len(order) - 1) / divisor))
            if got == n:
                break
    drawn = np.array(order); q = drawn[w.has[drawn]]; k = select(w.truth[q], w.rank[q], GOAL, cap)
    rest = np.ones(w.n_res, bool); rest[drawn] = False; hit, calls = w.at_k(T0, k or 0)
    if k is None:
        hit, calls = np.zeros(w.n_res, bool), np.zeros(w.n_res, int)
    mine = dict(met=k is not None, n=n, limit=k or 0, calibration=int(w.scan[drawn].sum()), execution=int(calls[rest].sum()), exact=w.n_exact,
                correct=w.ex_ok + int(hit[rest].sum()) + int(w.has[drawn].sum()))
    good = sum(L[int(a[1:])].payload["id"] in partners.get(R[int(b[1:])].payload["id"], ()) for b, a in res.mapping().items())
    eng = dict(met=tr.contract_met, n=tr.calibration_target, limit=tr.selected_verify_limit if tr.contract_met else 0, calibration=tr.calibration_oracle_calls,
               execution=tr.execution_oracle_calls, exact=tr.exact_raw_matches + tr.exact_canonical_matches, correct=good)
    return dict(pair=name, seed=seed, cap=cap, divisor=divisor, basis=basis, match=mine == eng, runner=mine, engine=eng)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    out = [compare(a.data, p, s) for p in ("DBLP-ACM", "Abt-Buy") for s in (17, 29, 43)]
    out += [compare(a.data, p, 17, *x) for p, d in (("DBLP-ACM", 2), ("Abt-Buy", 4)) for x in ((0, d), (10, 40), (5, 40), (3, d))]
    out += [compare(a.data, p, s, 0, d, "partners") for p, d in (("DBLP-ACM", 2), ("Abt-Buy", 4)) for s in (17, 29)]
    import run_n_confirm
    a.output.write_text(json.dumps(source_hash(__file__, run_n_confirm.__file__) | {"all_match": all(r["match"] for r in out), "runs": out}, indent=1))
    for r in out:
        print(r["pair"], r["seed"], r["cap"], r["engine"]["n"], r["engine"]["met"], "match" if r["match"] else (r["runner"], r["engine"]))
