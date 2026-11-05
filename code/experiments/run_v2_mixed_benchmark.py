#!/usr/bin/env python3
"""v2 (D3): mixed representation-perturbation benchmark with negative queries.

Right-side aliases are drawn per molecule from the applicable families {randomized SMILES, salt form,
stereo loss, formal-charge variant, InChI-distinct tautomer}; a fraction of queries are negatives whose true
left record is removed (any emitted match is a false merge).  Methods share one residual-calibration split.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from run_bindingdb_ahr_join import (canonical_exact, fixed_fp, load_benchmark, raw_exact,
                                    stratified_calibration_split)
from txagentrag.join.canonicalize import MoleculeCanonicalizer
from txagentrag.join.engine import AHRJoinEngine
from txagentrag.join.models import JoinContract, JoinRecord
from txagentrag.join.workload import mixed_alias, records_sha256

TH = (0.99, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20)
TH_EXT = TH + (0.15, 0.10)  # v9: extended family (precommitted) to test whether the .20 floor binds


def build_mixed(df, seed, neg_frac):
    rng = random.Random(seed + 4242)
    left, right, fam = [], [], defaultdict(int)
    for i, row in df.iterrows():
        q = {"target": str(row["Target_ID"]), "measurement": "Kd"}
        smi = str(row["Drug"])
        alias, f = mixed_alias(smi, rng)
        negative = rng.random() < neg_frac
        fam["negative" if negative else f] += 1
        if not negative:
            left.append(JoinRecord(key=f"L:{i}", representation=smi, qualifiers=q,
                                   payload={"Y": float(row["Y"]), "drug_id": str(row["Drug_ID"])}, truth_key=f"pair:{i}"))
        right.append(JoinRecord(key=f"R:{i}", representation=alias, qualifiers=q,
                                payload={"Y": float(row["Y"]), "family": f, "negative": negative}, truth_key=f"pair:{i}"))
    rng.shuffle(right)
    return left, right, dict(fam)


def conn_key_baseline(left, right, oracle, k=3):
    can = MoleculeCanonicalizer()
    lc = {l.key: can.canonicalize(l.representation) for l in left}
    idx = defaultdict(list)
    for l in left:
        c = lc[l.key]; t = l.qualifiers["target"]
        for kk in (("raw", l.representation), ("ik", c.inchikey), ("can", c.canonical_smiles),
                   ("conn", c.inchikey.split("-")[0] if c.inchikey else None)):
            if kk[1]:
                idx[(t,) + kk].append(l)
    out, calls = {}, 0
    for r in right:
        c = can.canonicalize(r.representation); t = r.qualifiers["target"]
        done = False
        for kk in (("raw", r.representation), ("ik", c.inchikey), ("can", c.canonical_smiles)):
            cand = idx.get((t,) + kk, []) if kk[1] else []
            if len(cand) == 1:
                out[r.key] = cand[0].key; done = True; break
        if done or not c.inchikey:
            continue
        cand = sorted(idx.get((t, "conn", c.inchikey.split("-")[0]), []), key=lambda x: x.key)
        if len(cand) == 1:
            out[r.key] = cand[0].key
        elif cand:
            for l in cand[:k]:
                calls += 1
                if oracle(l, r):
                    out[r.key] = l.key; break
    return out, calls


def metrics(mapping, left, right):
    lt = {l.key: l.truth_key for l in left}
    pos = [r for r in right if not r.payload["negative"]]
    neg = [r for r in right if r.payload["negative"]]
    correct = sum(1 for r in pos if r.key in mapping and lt.get(mapping[r.key]) == r.truth_key)
    pred = len(mapping)
    fm_neg = sum(1 for r in neg if r.key in mapping)
    prec = correct / pred if pred else 0.0
    rec = correct / len(pos) if pos else 0.0
    by_f = defaultdict(lambda: [0, 0])
    for r in pos:
        by_f[r.payload["family"]][1] += 1
        by_f[r.payload["family"]][0] += int(r.key in mapping and lt.get(mapping[r.key]) == r.truth_key)
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "predicted": pred, "correct": correct, "negatives": len(neg), "negative_false_merges": fm_neg,
            "negative_false_merge_rate": fm_neg / len(neg) if neg else 0.0,
            "family_recall": {f: (c / n if n else 0.0) for f, (c, n) in sorted(by_f.items())},
            "family_counts": {f: n for f, (c, n) in sorted(by_f.items())}}


def run_seed(data, seed, neg_frac, residual_total, per_target=50):
    df = load_benchmark(data, top_targets=20, per_target=per_target, seed=seed)
    left, right_all, fam = build_mixed(df, seed, neg_frac)
    cal, ev = stratified_calibration_split(right_all, 0, seed, left=left, residual_total=residual_total, connectivity=True)
    oracle = lambda l, r: l.truth_key == r.truth_key
    rows = []
    rows.append({"name": "raw_exact", **metrics(raw_exact(left, ev), left, ev)})
    rows.append({"name": "canonical_exact", **metrics(canonical_exact(left, ev, MoleculeCanonicalizer()), left, ev)})
    m, calls = conn_key_baseline(left, ev, oracle)
    rows.append({"name": "connectivity_key_oracle", **metrics(m, left, ev), "oracle_calls": calls})
    rows.append({"name": "qualifier_fp_fixed_0.90", **metrics(fixed_fp(left, ev, .90, qualifier_blocking=True).mapping(), left, ev)})
    for name, tier, vall in (("AHR-Join", "verify_collisions", False), ("AHR-Join verify-all", "verify_collisions", True),
                             ("AHR-Join (no connectivity tier)", "off", False)):
        c = JoinContract(target_recall=.95, confidence=.95, sample_size=len(cal), thresholds=TH, uncertain_margin=.025,
                         max_oracle_candidates=3, use_qualifier_blocking=True, random_seed=seed, connectivity_tier=tier,
                         verify_all_approximate=vall)
        t0 = time.perf_counter()
        res = AHRJoinEngine(c).join(left, ev, oracle=oracle, calibrate=True, calibration_right=cal)
        tr = res.trace
        steps = [s for s in tr.policy_steps if s.action != "SAMPLE"]
        rows.append({"name": name, **metrics(res.mapping(), left, ev), "oracle_calls": tr.total_oracle_calls,
                     "calibration_oracle_calls": tr.calibration_oracle_calls, "execution_oracle_calls": tr.execution_oracle_calls,
                     "contract_met": tr.contract_met, "selected_threshold": tr.selected_threshold,
                     "residual_lower_bound": steps[-1].recall_lower_bound if steps else None,
                     "calibration_residual_queries": tr.calibration_residual_queries, "calibration_no_truth": tr.calibration_no_truth,
                     "mixture_lower_bound": tr.mixture_lower_bound, "connectivity_matches": tr.exact_connectivity_matches,
                     "approximate_matches": tr.approximate_matches, "elapsed_s": time.perf_counter() - t0})
    # v9: verify-all with an extended threshold family, and qualifier-block sizes (for the ANN-blocking question)
    c_ext = JoinContract(target_recall=.95, confidence=.95, sample_size=len(cal), thresholds=TH_EXT, uncertain_margin=.025,
                         max_oracle_candidates=3, use_qualifier_blocking=True, random_seed=seed,
                         connectivity_tier="verify_collisions", verify_all_approximate=True)
    t0 = time.perf_counter()
    res = AHRJoinEngine(c_ext).join(left, ev, oracle=oracle, calibrate=True, calibration_right=cal)
    tr = res.trace
    steps = [s_ for s_ in tr.policy_steps if s_.action != "SAMPLE"]
    rows.append({"name": "AHR-Join verify-all, extended family", **metrics(res.mapping(), left, ev), "oracle_calls": tr.total_oracle_calls,
                 "calibration_oracle_calls": tr.calibration_oracle_calls, "execution_oracle_calls": tr.execution_oracle_calls,
                 "contract_met": tr.contract_met, "selected_threshold": tr.selected_threshold,
                 "residual_lower_bound": steps[-1].recall_lower_bound if steps else None,
                 "calibration_residual_queries": tr.calibration_residual_queries, "calibration_no_truth": tr.calibration_no_truth,
                 "mixture_lower_bound": tr.mixture_lower_bound, "connectivity_matches": tr.exact_connectivity_matches,
                 "approximate_matches": tr.approximate_matches, "elapsed_s": time.perf_counter() - t0})
    # v16: rank-capped calibration scans (reviewer question on calibration cost under unmatched queries)
    for cap_r, pol in ((10, "exclude"), (10, "fail"), (5, "exclude")):
        c_cap = JoinContract(target_recall=.95, confidence=.95, sample_size=len(cal), thresholds=TH, uncertain_margin=.025,
                             max_oracle_candidates=3, use_qualifier_blocking=True, random_seed=seed,
                             connectivity_tier="verify_collisions", verify_all_approximate=True,
                             calibration_scan_cap=cap_r, calibration_cap_policy=pol)
        t0 = time.perf_counter()
        res = AHRJoinEngine(c_cap).join(left, ev, oracle=oracle, calibrate=True, calibration_right=cal)
        tr = res.trace
        steps = [s_ for s_ in tr.policy_steps if s_.action != "SAMPLE"]
        rows.append({"name": f"AHR-Join verify-all, scan cap {cap_r} ({pol})", **metrics(res.mapping(), left, ev),
                     "oracle_calls": tr.total_oracle_calls, "calibration_oracle_calls": tr.calibration_oracle_calls,
                     "execution_oracle_calls": tr.execution_oracle_calls, "contract_met": tr.contract_met,
                     "selected_threshold": tr.selected_threshold,
                     "residual_lower_bound": steps[-1].recall_lower_bound if steps else None,
                     "calibration_residual_queries": tr.calibration_residual_queries, "calibration_no_truth": tr.calibration_no_truth,
                     "mixture_lower_bound": tr.mixture_lower_bound, "connectivity_matches": tr.exact_connectivity_matches,
                     "approximate_matches": tr.approximate_matches, "elapsed_s": time.perf_counter() - t0})
    blk = defaultdict(int)
    for l in left:
        blk[l.qualifiers["target"]] += 1
    bs = sorted(blk.values())
    block_stats = {"blocks": len(bs), "min": bs[0], "median": bs[len(bs) // 2], "max": bs[-1], "mean": sum(bs) / len(bs)}
    # v4: the same verify-all operator at the threshold calibration selected (.20) but without calibration.
    # It shows what the certificate costs and buys: identical matches are possible, but no recall guarantee
    # and no refusal when coverage cannot be shown.
    c_nc = JoinContract(target_recall=.95, confidence=.95, sample_size=0, thresholds=(TH[-1],), uncertain_margin=.025,
                        max_oracle_candidates=3, use_qualifier_blocking=True, random_seed=seed,
                        connectivity_tier="verify_collisions", verify_all_approximate=True)
    t0 = time.perf_counter()
    res = AHRJoinEngine(c_nc).join(left, ev, oracle=oracle, calibrate=False)
    tr = res.trace
    rows.append({"name": "AHR-Join verify-all, uncalibrated (fixed .20)", **metrics(res.mapping(), left, ev),
                 "oracle_calls": tr.total_oracle_calls, "calibration_oracle_calls": tr.calibration_oracle_calls,
                 "execution_oracle_calls": tr.execution_oracle_calls, "contract_met": None, "certified": False,
                 "selected_threshold": tr.selected_threshold, "residual_lower_bound": None,
                 "calibration_residual_queries": 0, "calibration_no_truth": 0, "mixture_lower_bound": None,
                 "connectivity_matches": tr.exact_connectivity_matches, "approximate_matches": tr.approximate_matches,
                 "elapsed_s": time.perf_counter() - t0})
    return {"seed": seed, "per_target": per_target, "block_sizes": block_stats, "negative_fraction": neg_frac, "families": fam, "calibration_rows": len(cal), "evaluation_rows": len(ev),
            "workload_sha256": records_sha256(left, right_all), "rows": rows}


def summarize(per, negative_fraction):
    names = [r["name"] for r in per[0]["rows"]]
    summ = {}
    for n in names:
        rs = [next(x for x in p["rows"] if x["name"] == n) for p in per]
        avg = lambda f: sum(f(x) for x in rs) / len(rs)
        fams = sorted({f for x in rs for f in x["family_recall"]})
        summ[n] = {"precision": avg(lambda x: x["precision"]), "recall": avg(lambda x: x["recall"]), "f1": avg(lambda x: x["f1"]),
                   "negative_false_merge_rate": avg(lambda x: x["negative_false_merge_rate"]),
                   "oracle_calls": avg(lambda x: x.get("oracle_calls", 0)),
                   "family_recall": {f: avg(lambda x, f=f: x["family_recall"].get(f, 0.0)) for f in fams}}
        if "contract_met" in rs[0] and rs[0]["contract_met"] is not None:
            for k in ["contract_met", "residual_lower_bound", "mixture_lower_bound", "calibration_residual_queries",
                      "calibration_oracle_calls", "execution_oracle_calls", "calibration_no_truth", "selected_threshold"]:
                summ[n][k + "s"] = [x[k] for x in rs]
    fams = sorted({f for p in per for f in p["families"]})
    return {"version": "v2-D3-mixed", "seeds": [p["seed"] for p in per], "negative_fraction": negative_fraction,
            "family_counts_mean": {f: sum(p["families"].get(f, 0) for p in per) / len(per) for f in fams},
            "summary": summ, "per_seed": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 17, 23, 31, 47])
    ap.add_argument("--negative-fraction", type=float, default=0.12)  # v3: keeps >=5% unmatched queries in evaluation
    ap.add_argument("--calibration-residual", type=int, default=180)
    ap.add_argument("--per-target", type=int, default=60)
    ap.add_argument("--merge-parts", type=Path, default=None, help="merge per-seed outputs (seed_*.json) into one summary")
    a = ap.parse_args()
    if a.merge_parts:
        per = sorted((json.loads(f.read_text())["per_seed"][0] for f in a.merge_parts.glob("seed_*.json")), key=lambda p: p["seed"])
    else:
        per = [run_seed(a.data, s, a.negative_fraction, a.calibration_residual, a.per_target) for s in a.seeds]
    out = summarize(per, a.negative_fraction)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2))
    print(json.dumps({"family_counts_mean": out["family_counts_mean"], "seeds": out["seeds"]}))


if __name__ == "__main__":
    main()
