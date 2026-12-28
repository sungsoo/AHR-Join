#!/usr/bin/env python3
"""Identity keys under the engine's own rule: a unique raw-string or InChIKey match is accepted, every other proposed
link (collisions, connectivity key, tautomer key) needs the oracle. Same data and seeds as run_key_baselines.py."""
from __future__ import annotations

import argparse, json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import run_key_baselines as kb


def run(job):
    data, seed, tiers, name = job
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    import run_c1_confirm as c1
    from run_v2_mixed_benchmark import build_mixed
    from txagentrag.join.canonicalize import MoleculeCanonicalizer
    left, right, _ = build_mixed(c1.load_rows(data, "A", seed), seed, .12)
    can = MoleculeCanonicalizer()
    fn = {"raw": lambda s: s, "inchikey": lambda s: can.canonicalize(s).inchikey,
          "connectivity": lambda s: (can.canonicalize(s).inchikey or "").split("-")[0], "tautomer": can.tautomer_key}
    idx = defaultdict(list)
    for l in left:
        for t in tiers:
            if k := fn[t](l.representation):
                idx[l.qualifiers["target"], t, k].append(l)
    out, calls = {}, 0
    for r in right:
        seen = set()
        for t in tiers:
            c = [l for l in idx.get((r.qualifiers["target"], t, fn[t](r.representation)), []) if l.key not in seen]
            if t in ("raw", "inchikey") and len(c) == 1:
                out[r.key] = c[0].key; break
            hit = None
            for l in sorted(c, key=lambda x: x.key):
                calls += 1; seen.add(l.key)
                if l.truth_key == r.truth_key:
                    hit = l; break
            if hit:
                out[r.key] = hit.key; break
    return seed, name, kb.score(out, left, right) | {"calls": calls}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        sys.exit("--output must not exist yet")
    T = {"connectivity_loose_verified": ("raw", "inchikey", "connectivity"),
         "tautomer_loose_verified": ("raw", "inchikey", "connectivity", "tautomer")}
    per = defaultdict(dict)
    with ProcessPoolExecutor(2) as ex:
        for s, n, r in ex.map(run, [(str(a.data), s, t, n) for s in kb.SEEDS for n, t in T.items()]):
            per[n][s] = r
    a.output.write_text(json.dumps({"seeds": list(kb.SEEDS), "methods": per}, indent=1))
    for n, v in per.items():
        print(n, {k: round(float(np.mean([x[k] for x in v.values()])), 4) for k in ("recall", "tautomer_recall", "wrong_links", "calls")})
