#!/usr/bin/env python3
"""v2 (D3): stereo-insensitive canonical-key baselines and the stereo-ambiguity set.

Reviewer R4 asked whether the main benchmark's residual (stereo-stripped aliases) is solved by a simple
connectivity key: InChIKey first block (stereo-insensitive) + target block + oracle only on collisions.
For each main seed this script evaluates, on the same residual-calibration split as the main experiment:
  conn_key_unique  : match when exactly one left record shares (connectivity key, target); no oracle
  conn_key_first   : naive collision handling, first candidate in key order (exposes enantiomer merges)
  conn_key_oracle  : unique -> match; collision -> oracle over up to K candidates (fail closed otherwise)
  AHR-Join         : the main contract (residual fixed-sequence calibration)
and reports the stereo-ambiguity set: evaluation queries whose connectivity key matches >=2 left records of
the same target (stereoisomers or unspecified-stereo siblings coexist), with per-method metrics on it.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from rdkit import Chem

from run_bindingdb_ahr_join import (build_records, canonical_exact, load_benchmark, match_metrics, raw_exact,
                                    stratified_calibration_split)
from txagentrag.join.canonicalize import MoleculeCanonicalizer
from txagentrag.join.engine import AHRJoinEngine
from txagentrag.join.models import JoinContract

TH = (0.99, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20)


def conn_key(smiles: str, cache: dict) -> str | None:
    if smiles not in cache:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            cache[smiles] = None
        else:
            ik = Chem.MolToInchiKey(m) or ""
            cache[smiles] = ik.split("-")[0] if ik else Chem.MolToSmiles(m, isomericSmiles=False)
    return cache[smiles]


def run_seed(data: Path, seed: int, k: int = 3):
    df = load_benchmark(data, top_targets=20, per_target=50, seed=seed)
    left, right_all, _ = build_records(df, seed)
    cal, ev = stratified_calibration_split(right_all, 10, seed, left=left, residual_total=150)
    cache: dict = {}
    by = defaultdict(list)
    for l in left:
        by[(conn_key(l.representation, cache), l.qualifiers["target"])].append(l)
    for v in by.values():
        v.sort(key=lambda x: x.key)
    oracle = lambda l, r: l.truth_key == r.truth_key
    maps = {"conn_key_unique": {}, "conn_key_first": {}, "conn_key_oracle": {}}
    oracle_calls = 0
    ambiguous = set()
    for r in ev:
        cand = by.get((conn_key(r.representation, cache), r.qualifiers["target"]), [])
        if len(cand) >= 2:
            ambiguous.add(r.key)
        if len(cand) == 1:
            for m in maps.values():
                m[r.key] = cand[0].key
        elif len(cand) >= 2:
            maps["conn_key_first"][r.key] = cand[0].key
            for l in cand[:k]:
                oracle_calls += 1
                if oracle(l, r):
                    maps["conn_key_oracle"][r.key] = l.key
                    break
    canon = MoleculeCanonicalizer()
    c = JoinContract(target_recall=.95, confidence=.95, sample_size=len(cal), thresholds=TH, uncertain_margin=.025,
                     max_oracle_candidates=3, use_qualifier_blocking=True, random_seed=seed)
    t0 = time.perf_counter()
    res = AHRJoinEngine(c).join(left, ev, oracle=oracle, calibrate=True, calibration_right=cal)
    ahr_s = time.perf_counter() - t0
    maps["AHR-Join"] = res.mapping()
    maps["raw_exact"] = raw_exact(left, ev)
    maps["canonical_exact"] = canonical_exact(left, ev, canon)
    amb = [r for r in ev if r.key in ambiguous]
    rest = [r for r in ev if r.key not in ambiguous]
    lt = {l.key: l for l in left}
    rows = []
    for name, m in maps.items():
        row = {"name": name, **match_metrics(m, left, ev),
               "ambiguous": match_metrics({k_: v for k_, v in m.items() if k_ in ambiguous}, left, amb),
               "non_ambiguous": match_metrics({k_: v for k_, v in m.items() if k_ not in ambiguous}, left, rest)}
        # false merges that land on a stereo sibling (same connectivity key, different truth)
        sib = 0; fp = 0
        rt = {r.key: r for r in ev}
        for rk, lk in m.items():
            if lt[lk].truth_key != rt[rk].truth_key:
                fp += 1
                sib += int(conn_key(lt[lk].representation, cache) == conn_key(rt[rk].representation, cache))
        row["false_merges"] = fp
        row["false_merges_on_stereo_sibling"] = sib
        if name == "conn_key_oracle":
            row["oracle_calls"] = oracle_calls
        if name == "AHR-Join":
            row["oracle_calls"] = res.trace.total_oracle_calls
            row["execution_oracle_calls"] = res.trace.execution_oracle_calls
            row["calibration_oracle_calls"] = res.trace.calibration_oracle_calls
            row["contract_met"] = res.trace.contract_met
            row["elapsed_s"] = ahr_s
        rows.append(row)
    modes = defaultdict(int)
    for r in amb:
        modes[r.payload.get("mode")] += 1
    return {"seed": seed, "evaluation_rows": len(ev), "ambiguous_rows": len(amb), "ambiguous_modes": dict(modes), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 17, 23, 31, 47])
    a = ap.parse_args()
    per = [run_seed(a.data, s) for s in a.seeds]
    names = [r["name"] for r in per[0]["rows"]]
    summary = {}
    for n in names:
        rs = [next(x for x in p["rows"] if x["name"] == n) for p in per]
        mean = lambda f: sum(f(x) for x in rs) / len(rs)
        summary[n] = {"precision": mean(lambda x: x["precision"]), "recall": mean(lambda x: x["recall"]),
                      "f1": mean(lambda x: x["f1"]),
                      "ambiguous_precision": mean(lambda x: x["ambiguous"]["precision"]),
                      "ambiguous_recall": mean(lambda x: x["ambiguous"]["recall"]),
                      "false_merges_mean": mean(lambda x: x["false_merges"]),
                      "false_merges_on_stereo_sibling_mean": mean(lambda x: x["false_merges_on_stereo_sibling"]),
                      "oracle_calls_mean": mean(lambda x: x.get("oracle_calls", 0))}
    out = {"version": "v2-D3", "seeds": a.seeds,
           "ambiguous_rows_mean": sum(p["ambiguous_rows"] for p in per) / len(per),
           "evaluation_rows": per[0]["evaluation_rows"], "summary": summary, "per_seed": per}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2))
    print(json.dumps({"ambiguous_rows_mean": out["ambiguous_rows_mean"], "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
