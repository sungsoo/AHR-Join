from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

from txagentrag.join import AHRJoinEngine, JoinContract, JoinRecord, MoleculeCanonicalizer
from run_bindingdb_ahr_join import canonical_exact, match_metrics, raw_exact, stratified_calibration_split


def seqhash(seq: str) -> str:
    return hashlib.sha1(str(seq).encode("utf-8")).hexdigest()[:20]


def add_keys(df: pd.DataFrame, canon: MoleculeCanonicalizer) -> pd.DataFrame:
    out = df.dropna(subset=["Drug_ID", "Drug", "Target_ID", "Target", "Y"]).copy()
    smiles = out["Drug"].astype(str)
    cache = {}
    for smi in smiles.unique():
        c = canon.canonicalize(smi)
        cache[smi] = c.inchikey or c.canonical_smiles
    out["IK"] = smiles.map(cache)
    out["SEQHASH"] = out["Target"].astype(str).map(seqhash)
    out = out.dropna(subset=["IK"])
    return out


def harmonize(df: pd.DataFrame) -> pd.DataFrame:
    # Both sources report Kd; keep the strongest value for duplicate molecule-target observations.
    return df.sort_values("Y", kind="mergesort").drop_duplicates(["IK", "SEQHASH"], keep="first")


def build_cross_source(bindingdb: Path, davis: Path, *, top_targets: int, per_target: int, seed: int):
    canon = MoleculeCanonicalizer()
    b = pd.read_csv(bindingdb, usecols=["Drug_ID", "Drug", "Target_ID", "Target", "Y"])
    d = pd.read_csv(davis, usecols=["Drug_ID", "Drug", "Target_ID", "Target", "Y"])
    b = harmonize(add_keys(b, canon))
    d = harmonize(add_keys(d, canon))
    bkeys = set(zip(b.IK, b.SEQHASH))
    dkeys = set(zip(d.IK, d.SEQHASH))
    overlap = bkeys & dkeys
    b = b[b.apply(lambda r: (r.IK, r.SEQHASH) in overlap, axis=1)]
    d = d[d.apply(lambda r: (r.IK, r.SEQHASH) in overlap, axis=1)]
    counts = d.groupby("SEQHASH").size().sort_values(ascending=False, kind="mergesort")  # v2: stable sort (numpy's default sort is not stable and its tie order can differ across CPU builds)
    targets = list(counts.head(top_targets).index)
    rng = random.Random(seed)
    picked = []
    for t in targets:
        g = d[d.SEQHASH == t]
        idx = list(g.index)
        rng.shuffle(idx)
        picked.append(g.loc[idx[: min(per_target, len(idx))]])
    dsel = pd.concat(picked, ignore_index=True)
    wanted = set(zip(dsel.IK, dsel.SEQHASH))
    bsel = b[b.apply(lambda r: (r.IK, r.SEQHASH) in wanted, axis=1)].copy()
    # One-to-one by canonical molecule + exact protein sequence hash.
    bmap = {(r.IK, r.SEQHASH): r for _, r in bsel.iterrows()}
    left, right = [], []
    source_id_equal = 0
    raw_repr_equal = 0
    for i, r in dsel.iterrows():
        key = (r.IK, r.SEQHASH)
        lb = bmap[key]
        truth = f"{r.IK}|{r.SEQHASH}"
        if str(lb.Drug_ID) == str(r.Drug_ID) and str(lb.Target_ID) == str(r.Target_ID):
            source_id_equal += 1
        if str(lb.Drug) == str(r.Drug):
            raw_repr_equal += 1
        q = {"target": str(r.SEQHASH), "measurement": "Kd"}
        left.append(JoinRecord(
            key=f"B:{i}:{lb.Drug_ID}:{lb.Target_ID}", representation=str(lb.Drug), qualifiers=q,
            payload={"Y": float(lb.Y), "source_drug_id": str(lb.Drug_ID), "source_target_id": str(lb.Target_ID)},
            truth_key=truth,
        ))
        right.append(JoinRecord(
            key=f"D:{i}:{r.Drug_ID}:{r.Target_ID}", representation=str(r.Drug), qualifiers=q,
            payload={"Y": float(r.Y), "source_drug_id": str(r.Drug_ID), "source_target_id": str(r.Target_ID)},
            truth_key=truth,
        ))
    rng.shuffle(right)
    meta = {
        "bindingdb_unique_pairs": len(b), "davis_unique_pairs": len(d), "natural_overlap_pairs": len(overlap),
        "selected_pairs": len(right), "selected_targets": len(targets),
        "source_local_id_equal_pairs": source_id_equal, "raw_smiles_equal_pairs": raw_repr_equal,
    }
    return left, right, meta


def source_local_id_exact(left, right):
    by = defaultdict(list)
    for l in left:
        by[(l.payload["source_drug_id"], l.payload["source_target_id"])].append(l)
    out = {}
    for r in right:
        c = by.get((r.payload["source_drug_id"], r.payload["source_target_id"]), [])
        if len(c) == 1:
            out[r.key] = c[0].key
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bindingdb", type=Path, required=True)
    ap.add_argument("--davis", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("results/davis_bindingdb_cross_source.json"))
    ap.add_argument("--top-targets", type=int, default=20)
    ap.add_argument("--per-target", type=int, default=40)
    ap.add_argument("--calibration-per-target", type=int, default=5)
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()
    t0 = time.perf_counter()
    left, all_right, meta = build_cross_source(
        a.bindingdb, a.davis, top_targets=a.top_targets, per_target=a.per_target, seed=a.seed
    )
    cal, ev = stratified_calibration_split(all_right, a.calibration_per_target, a.seed)
    canon = MoleculeCanonicalizer()
    oracle = lambda l, r: l.truth_key == r.truth_key
    rows = []
    for name, fn in [
        ("source_local_id_exact", lambda: source_local_id_exact(left, ev)),
        ("raw_smiles_plus_sequence_exact", lambda: raw_exact(left, ev)),
        ("canonical_molecule_plus_sequence_exact", lambda: canonical_exact(left, ev, canon)),
    ]:
        s = time.perf_counter(); mapping = fn(); elapsed = time.perf_counter() - s
        rows.append({"name": name, **match_metrics(mapping, left, ev), "elapsed_s": elapsed})
    contract = JoinContract(
        target_recall=.95, confidence=.95, sample_size=len(cal),
        thresholds=(.99,.95,.90,.85,.80,.70,.60,.50,.40,.30,.20),
        uncertain_margin=.025, max_oracle_candidates=3, use_qualifier_blocking=True,
        qualifier_keys=("target","measurement"), random_seed=a.seed,
    )
    s = time.perf_counter(); res = AHRJoinEngine(contract).join(left, ev, oracle=oracle, calibration_right=cal); elapsed = time.perf_counter() - s
    tr = res.trace
    rows.append({
        "name":"AHR-Join", **match_metrics(res.mapping(), left, ev), "elapsed_s": elapsed,
        "selected_threshold":tr.selected_threshold, "contract_met":tr.contract_met,
        "calibration_oracle_calls":tr.calibration_oracle_calls,
        "execution_oracle_calls":tr.execution_oracle_calls,
        "total_oracle_calls":tr.total_oracle_calls,
        "calibration_scored_pairs":tr.calibration_scored_pairs,
        "execution_scored_pairs":tr.execution_scored_pairs,
        "end_to_end_scored_pairs":tr.end_to_end_scored_pairs,
        "end_to_end_oracle_reduction_vs_scored_pairs":tr.end_to_end_oracle_reduction_vs_scored_pairs,
        "pair_evaluation_reduction_ratio":tr.pair_evaluation_reduction_ratio,
        "policy_steps":[vars(x) for x in tr.policy_steps],
    })
    payload = {
        "dataset":"Natural DAVIS-BindingDB_Kd cross-dataset overlap",
        "ground_truth":"same InChIKey + exact protein-sequence hash; source IDs are not used for scoring",
        "seed":a.seed, "calibration_rows":len(cal), "evaluation_rows":len(ev),
        "prep_and_eval_s":time.perf_counter()-t0, "meta":meta, "results":rows,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))

if __name__ == "__main__":
    main()
