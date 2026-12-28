#!/usr/bin/env python3
"""Table 2 of the paper: the released preset, and the skeleton key and similarity of experiment 10. Same data and seeds as run_key_baselines.py; descriptive.

    python run_engine_rows.py --data BindingDB_Kd.csv --output engine_rows.json

  ahr_*          one run of residual_contract() per seed: standard keys, + tautomer key, + skeleton key, standard keys with the skeleton similarity
  top3_*         three candidates per query after the exact stage, no certificate
  skeleton_rule  exact stage alone with the skeleton key, its links confirmed (rule of run_key_rules.py)
  largest_group  how many left records of one target share a value of the skeleton key
"""
from __future__ import annotations

import argparse, json, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "s_confirm/code")]
import run_key_baselines as kb  # noqa: E402  (also sets the import path)
import run_s_confirm as sc  # noqa: E402
from source_hash import source_hash  # noqa: E402

ROWS = {"standard": ("paper", "standard"), "tautomer": ("paper", "tautomer"), "skeleton": ("paper", "skeleton"), "skeleton_similarity": ("skeleton", "standard")}


def skeleton_rule(left, right):
    from txagentrag.join.canonicalize import MoleculeCanonicalizer
    can = MoleculeCanonicalizer(); ik = lambda s: can.canonicalize(s).inchikey
    fn = {"raw": lambda s: s, "inchikey": ik, "connectivity": lambda s: (ik(s) or "").split("-")[0], "skeleton": sc.skeleton}; idx = defaultdict(list)
    for l in left:
        for t in fn:
            if k := fn[t](l.representation):
                idx[l.qualifiers["target"], t, k].append(l)
    out, calls = {}, 0
    for r in right:
        seen = set()
        for t in fn:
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
    sizes = Counter(len(v) for (_, t, _), v in idx.items() if t == "skeleton")
    return kb.score(out, left, right) | {"calls": calls, "groups": {str(k): v for k, v in sorted(sizes.items())}}


def run(job):
    data, seed, name = job
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    import run_c1_confirm as c1
    from run_v2_mixed_benchmark import build_mixed
    from txagentrag.join.engine import AHRJoinEngine
    from txagentrag.join.presets import residual_contract
    left, right, _ = build_mixed(c1.load_rows(data, "A", seed), seed, .12)
    if name == "skeleton_rule":
        return name, seed, skeleton_rule(left, right)
    kind, row = name.split("_", 1); sim, key = ROWS[row]
    with sc.setting(sim, key):
        contract = residual_contract(random_seed=seed, tautomer_key=key != "standard")
        if kind == "top3":
            contract = replace(contract, verify_limit_ladder=(), approx_verify_limit=3)
        res = AHRJoinEngine(contract).join(left, right, oracle=lambda a, b: a.truth_key == b.truth_key, calibrate=kind == "ahr"); t = res.trace
    return name, seed, kb.score(res.mapping(), left, right) | dict(calls=t.calibration_oracle_calls + t.execution_oracle_calls, status=t.certificate_status, limit=t.selected_verify_limit, n=t.calibration_target)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--jobs", type=int, default=6); a = ap.parse_args()
    if a.output.exists():
        sys.exit("--output must not exist yet")
    names = [f"{k}_{r}" for k in ("ahr", "top3") for r in ROWS] + ["skeleton_rule"]; per = defaultdict(dict)
    with ProcessPoolExecutor(a.jobs) as ex:
        for n, s, r in ex.map(run, [(str(a.data), s, n) for s in kb.SEEDS for n in names]):
            per[n][s] = r
    a.output.write_text(json.dumps(source_hash(__file__, sc.__file__, kb.__file__) | {"status": "descriptive, asked for in review", "seeds": list(kb.SEEDS), "methods": per}, indent=1))
    for n, v in per.items():
        g = lambda q: sum(x[q] for x in v.values()) / len(v)
        print(f"{n:26s} {g('recall'):.4f} {g('tautomer_recall'):.3f} {g('wrong_links'):.1f} {g('calls'):.0f}", {x.get("status") for x in v.values()}, {x.get("limit") for x in v.values()})
