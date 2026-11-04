from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
from txagentrag.join.workload import canonical_roundtrip_ok, records_sha256, seeded_random_smiles
from rdkit import Chem

from txagentrag.join import AHRJoinEngine, JoinContract, JoinRecord, MoleculeCanonicalizer


def randomized_or_stereo_stripped(smiles: str, rng: random.Random) -> tuple[str, str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles, "raw"
    chiral = bool(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    if chiral:
        m2 = Chem.Mol(mol)
        Chem.RemoveStereochemistry(m2)
        return Chem.MolToSmiles(m2, canonical=True, isomericSmiles=False), "stereo_stripped"
    # A non-canonical but chemically equivalent representation exercises the canonical exact path.
    # v2: seeded atom renumbering (platform independent); v1 used RDKit's uncontrolled doRandom RNG.
    return seeded_random_smiles(mol, rng), "randomized"


def load_benchmark(path: Path, *, top_targets: int, per_target: int, seed: int):
    df = pd.read_csv(path, usecols=["Drug_ID", "Drug", "Target_ID", "Target", "Y"])
    df = df.dropna(subset=["Drug_ID", "Drug", "Target_ID", "Y"]).copy()
    # BindingDB contains repeated assays. Harmonize to strongest Kd (lower is stronger), matching
    # TDC's documented recommendation that duplicated DTI affinities be harmonized.
    df["Drug_ID"] = df["Drug_ID"].astype(str)
    df["Target_ID"] = df["Target_ID"].astype(str)
    df = (
        df.sort_values("Y", kind="mergesort")  # v2: stable sort (numpy's default sort is not stable and its tie order can differ across CPU builds)
        .drop_duplicates(["Drug_ID", "Target_ID"], keep="first")
    )
    counts = df.groupby("Target_ID").size().sort_values(ascending=False, kind="mergesort")  # v2: stable sort (numpy's default sort is not stable and its tie order can differ across CPU builds)
    targets = list(counts.head(top_targets).index)
    rng = random.Random(seed)
    chosen = []
    for t in targets:
        g = df[df["Target_ID"] == t]
        idx = list(g.index)
        rng.shuffle(idx)
        chosen.append(g.loc[idx[: min(per_target, len(idx))]])
    bench = pd.concat(chosen, ignore_index=True)
    return bench


def build_records(df: pd.DataFrame, seed: int):
    rng = random.Random(seed)
    left, right = [], []
    modes = defaultdict(int)
    for i, row in df.iterrows():
        truth = f"pair:{i}"
        smi = str(row["Drug"])
        alias, mode = randomized_or_stereo_stripped(smi, rng)
        modes[mode] += 1
        if mode == "randomized" and not canonical_roundtrip_ok(smi, alias):
            modes["randomized_canonical_roundtrip_failures"] += 1
        q = {"target": str(row["Target_ID"]), "measurement": "Kd"}
        left.append(
            JoinRecord(
                key=f"L:{i}",
                representation=smi,
                qualifiers=q,
                payload={"Y": float(row["Y"]), "drug_id": str(row["Drug_ID"]), "mode": mode},
                truth_key=truth,
            )
        )
        right.append(
            JoinRecord(
                key=f"R:{i}",
                representation=alias,
                qualifiers=q,
                payload={"Y": float(row["Y"]), "drug_id": str(row["Drug_ID"]), "mode": mode},
                truth_key=truth,
            )
        )
    rng.shuffle(right)
    return left, right, dict(modes)


def raw_exact(left, right):
    by = defaultdict(list)
    for l in left:
        by[(l.representation, l.qualifiers.get("target"))].append(l)
    out = {}
    for r in right:
        cand = by.get((r.representation, r.qualifiers.get("target")), [])
        if len(cand) == 1:
            out[r.key] = cand[0].key
    return out


def canonical_exact(left, right, canonicalizer):
    by = defaultdict(list)
    for l in left:
        c = canonicalizer.canonicalize(l.representation)
        k = (c.inchikey or c.canonical_smiles, l.qualifiers.get("target"))
        by[k].append(l)
    out = {}
    for r in right:
        c = canonicalizer.canonicalize(r.representation)
        k = (c.inchikey or c.canonical_smiles, r.qualifiers.get("target"))
        cand = by.get(k, [])
        if len(cand) == 1:
            out[r.key] = cand[0].key
    return out


def fixed_fp(left, right, threshold: float, *, qualifier_blocking: bool):
    # v2 (D3): the v20 "global" row disabled blocking but still applied the hard target-compatibility
    # filter before scoring, so it returned exactly the qualifier row's matches.  A global baseline must
    # ignore qualifiers entirely; it may then join a molecule to the same compound measured on another target.
    c = JoinContract(
        thresholds=(threshold,),
        sample_size=0,
        use_qualifier_blocking=qualifier_blocking,
        qualifier_keys=(JoinContract().qualifier_keys if qualifier_blocking else ()),
        connectivity_tier="off",  # fixed-threshold fingerprint baselines exclude the v2 connectivity tier
        uncertain_margin=-1.0,
    )
    return AHRJoinEngine(c).join(left, right, oracle=None, calibrate=False)


def match_metrics(mapping: dict[str, str], left, right):
    lt = {x.key: x.truth_key for x in left}
    total = len(right)
    correct = sum(1 for r in right if r.key in mapping and lt.get(mapping[r.key]) == r.truth_key)
    predicted = len(mapping)
    precision = correct / predicted if predicted else 0.0
    recall = correct / total if total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "correct": correct, "predicted": predicted}


def decision_metrics(mapping: dict[str, str], left, right, k: int = 5):
    """Downstream ranking metrics, reported at multiple cutoffs.

    Exact ranking uses the public Kd value (smaller is stronger). The approximate
    ranking uses the matched left record's Kd. Recall@k therefore captures loss
    of exact top candidates, while NDCG@10 additionally penalizes rank changes
    and false correspondences. We intentionally avoid Kendall tau here because
    the rank order on the correctly matched intersection is often mechanically
    identical when the same measured Kd is carried across views.
    """
    left_by_key = {x.key: x for x in left}
    target_exact = defaultdict(list)
    target_approx = defaultdict(list)
    for r in right:
        target = r.qualifiers["target"]
        target_exact[target].append((float(r.payload["Y"]), r.truth_key))
        lk = mapping.get(r.key)
        if lk is not None and lk in left_by_key:
            l = left_by_key[lk]
            target_approx[target].append((float(l.payload["Y"]), l.truth_key))

    cutoffs = (1, 5, 10)
    recalls = {c: [] for c in cutoffs}
    jacc5 = []
    ndcg10 = []
    exact_targets = 0

    for t, vals in target_exact.items():
        exact_sorted = [truth for _, truth in sorted(vals)]
        # A false many-to-one join can map several right records to the same left
        # record. Ranking metrics operate on candidate identities, so collapse
        # duplicate approximate identities at their best (lowest-Kd) position.
        approx_sorted = []
        seen_approx = set()
        for _, truth in sorted(target_approx.get(t, [])):
            if truth not in seen_approx:
                approx_sorted.append(truth)
                seen_approx.add(truth)
        if len(exact_sorted) < 10:
            continue
        exact_targets += 1
        for c in cutoffs:
            e = set(exact_sorted[:c])
            a = set(approx_sorted[:c])
            recalls[c].append(len(e & a) / c)
        e5 = set(exact_sorted[:5])
        a5 = set(approx_sorted[:5])
        union = e5 | a5
        jacc5.append(len(e5 & a5) / len(union) if union else 1.0)

        # Graded relevance is determined only by the exact top-10 order.
        # The exact best item receives relevance 10, the tenth receives 1.
        rel = {truth: 10 - i for i, truth in enumerate(exact_sorted[:10])}
        dcg = 0.0
        for i, truth in enumerate(approx_sorted[:10]):
            gain = rel.get(truth, 0)
            dcg += (2.0 ** gain - 1.0) / math.log2(i + 2.0)
        idcg = sum((2.0 ** (10 - i) - 1.0) / math.log2(i + 2.0) for i in range(10))
        ndcg10.append(dcg / idcg if idcg else 0.0)

    def mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    return {
        "topk": k,
        "targets": exact_targets,
        "mean_jaccard": mean(jacc5),
        "mean_recall_at_k": mean(recalls[5]),
        "mean_recall_at_1": mean(recalls[1]),
        "mean_recall_at_5": mean(recalls[5]),
        "mean_recall_at_10": mean(recalls[10]),
        "mean_ndcg_at_10": mean(ndcg10),
    }


def evaluate(name, mapping, left, right, elapsed, extra=None):
    out = {"name": name, **match_metrics(mapping, left, right), **decision_metrics(mapping, left, right), "elapsed_s": elapsed}
    if extra:
        out.update(extra)
    return out



def stratified_calibration_split(right, calibration_per_target: int, seed: int, *, left=None, residual_total: int | None = None,
                                 connectivity: bool = False):
    """Split right-side queries into calibration and evaluation sets.

    v20 (left/residual_total unset): ``calibration_per_target`` random queries per target.
    v2  (left and residual_total set): calibration draws ``residual_total`` queries, round-robin over
    targets, only from queries that the label-free exact-identity preflight cannot resolve against
    ``left`` (no oracle or truth label is consulted).  Everything else is evaluation.
    """
    rng = random.Random(seed + 991)
    groups = defaultdict(list)
    for r in right:
        groups[r.qualifiers["target"]].append(r)
    calibration, evaluation = [], []
    if left is None or residual_total is None:
        for target in sorted(groups):
            items = list(groups[target])
            rng.shuffle(items)
            n = min(calibration_per_target, max(0, len(items) - 5))
            calibration.extend(items[:n])
            evaluation.extend(items[n:])
        rng.shuffle(calibration); rng.shuffle(evaluation)
        return calibration, evaluation
    from txagentrag.join.canonicalize import MoleculeCanonicalizer
    canon = MoleculeCanonicalizer()
    keys = set(); conn_count = defaultdict(int)
    for l in left:
        c = canon.canonicalize(l.representation); t = l.qualifiers.get("target")
        keys.update({(t, "raw", l.representation), (t, "ik", c.inchikey), (t, "can", c.canonical_smiles)})
        if c.inchikey:
            conn_count[(t, c.inchikey.split("-")[0])] += 1
    def resolved(r):
        # label-free exact-first chain: raw / InChIKey / canonical SMILES / unique connectivity key (v2 D3)
        c = canon.canonicalize(r.representation); t = r.qualifiers.get("target")
        return ((t, "raw", r.representation) in keys or (c.inchikey and (t, "ik", c.inchikey) in keys)
                or (c.canonical_smiles and (t, "can", c.canonical_smiles) in keys)
                or (connectivity and c.inchikey and conn_count.get((t, c.inchikey.split("-")[0]), 0) == 1))
    pools = {}
    for target in sorted(groups):
        items = list(groups[target]); rng.shuffle(items)
        pools[target] = [r for r in items if not resolved(r)]
    chosen = set()
    order = sorted(pools)
    while len(chosen) < residual_total and any(pools[t] for t in order):
        for t in order:
            if pools[t] and len(chosen) < residual_total:
                chosen.add(pools[t].pop().key)
    calibration = [r for r in right if r.key in chosen]
    evaluation = [r for r in right if r.key not in chosen]
    rng.shuffle(calibration); rng.shuffle(evaluation)
    return calibration, evaluation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("results/bindingdb_ahr_join.json"))
    ap.add_argument("--top-targets", type=int, default=32)
    ap.add_argument("--per-target", type=int, default=70)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--calibration-per-target", type=int, default=10)
    ap.add_argument("--calibration-residual", type=int, default=150,
                    help="v2: residual-scope calibration size (label-free); 0 restores the v20 per-target split")
    args = ap.parse_args()

    t0 = time.perf_counter()
    df = load_benchmark(args.data, top_targets=args.top_targets, per_target=args.per_target, seed=args.seed)
    left, right_all, modes = build_records(df, args.seed)
    if args.calibration_residual > 0:  # v2 default: residual-scope calibration (label-free)
        calibration_right, right = stratified_calibration_split(right_all, 0, args.seed, left=left, residual_total=args.calibration_residual)
    else:
        calibration_right, right = stratified_calibration_split(right_all, args.calibration_per_target, args.seed)
    prep_s = time.perf_counter() - t0
    canon = MoleculeCanonicalizer()
    oracle = lambda l, r: l.truth_key == r.truth_key
    rows = []

    s = time.perf_counter(); m = raw_exact(left, right); e = time.perf_counter() - s
    rows.append(evaluate("raw_exact", m, left, right, e))
    s = time.perf_counter(); m = canonical_exact(left, right, canon); e = time.perf_counter() - s
    rows.append(evaluate("canonical_exact", m, left, right, e))

    for threshold, qb, name in [
        (0.90, False, "fingerprint_global_fixed_0.90"),
        (0.90, True, "qualifier_fp_fixed_0.90"),
    ]:
        s = time.perf_counter(); res = fixed_fp(left, right, threshold, qualifier_blocking=qb); e = time.perf_counter() - s
        tr = res.trace
        rows.append(evaluate(name, res.mapping(), left, right, e, {
            "candidate_pairs": tr.candidate_pairs,
            "scored_pairs": tr.scored_pairs,
            "total_possible_pairs": tr.total_possible_pairs,
            "candidate_reduction_ratio": tr.candidate_reduction_ratio,
            "pair_evaluation_reduction_ratio": tr.pair_evaluation_reduction_ratio,
            "oracle_calls": tr.oracle_calls,
        }))

    contract = JoinContract(
        target_recall=0.95,
        confidence=0.95,
        sample_size=len(calibration_right),
        thresholds=(0.99, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20),
        uncertain_margin=0.025,
        max_oracle_candidates=3,
        use_qualifier_blocking=True,
        random_seed=args.seed,
    )
    # v2 (D4): the approximate path alone (connectivity tier off), reported next to the full operator
    import dataclasses as _dc
    c_off = _dc.replace(contract, connectivity_tier="off")
    s0 = time.perf_counter(); r_off = AHRJoinEngine(c_off).join(left, right, oracle=oracle, calibrate=True, calibration_right=calibration_right)
    e0 = time.perf_counter() - s0; t0_ = r_off.trace
    rows.append(evaluate("AHR-Join (approximate path only)", r_off.mapping(), left, right, e0, {
        "selected_threshold": t0_.selected_threshold, "contract_met": t0_.contract_met,
        "total_oracle_calls": t0_.total_oracle_calls, "calibration_oracle_calls": t0_.calibration_oracle_calls,
        "execution_oracle_calls": t0_.execution_oracle_calls, "end_to_end_scored_pairs": t0_.end_to_end_scored_pairs,
        "pair_evaluation_reduction_ratio": t0_.pair_evaluation_reduction_ratio,
        "end_to_end_oracle_reduction_vs_scored_pairs": t0_.end_to_end_oracle_reduction_vs_scored_pairs,
        "calibration_residual_queries": t0_.calibration_residual_queries, "mixture_lower_bound": t0_.mixture_lower_bound,
        "execution_exact_fraction": t0_.execution_exact_fraction,
        "residual_lower_bound": [x for x in t0_.policy_steps if x.action != "SAMPLE"][-1].recall_lower_bound,
        "approximate_matches": t0_.approximate_matches}))
    engine = AHRJoinEngine(contract)
    s = time.perf_counter(); res = engine.join(
        left, right, oracle=oracle, calibrate=True, calibration_right=calibration_right
    ); e = time.perf_counter() - s
    tr = res.trace
    rows.append(evaluate("AHR-Join", res.mapping(), left, right, e, {
        "selected_threshold": tr.selected_threshold,
        "calibration_queries": tr.calibration_queries,
        "contract_met": tr.contract_met,
        "candidate_pairs": tr.candidate_pairs,
        "scored_pairs": tr.scored_pairs,
        "total_possible_pairs": tr.total_possible_pairs,
        "candidate_reduction_ratio": tr.candidate_reduction_ratio,
        "pair_evaluation_reduction_ratio": tr.pair_evaluation_reduction_ratio,
        "oracle_calls": tr.oracle_calls,
        "execution_oracle_calls": tr.execution_oracle_calls,
        "calibration_oracle_calls": tr.calibration_oracle_calls,
        "total_oracle_calls": tr.total_oracle_calls,
        "calibration_scored_pairs": tr.calibration_scored_pairs,
        "execution_scored_pairs": tr.execution_scored_pairs,
        "end_to_end_scored_pairs": tr.end_to_end_scored_pairs,
        "oracle_call_ratio": tr.oracle_call_ratio,
        "oracle_reduction_vs_scored_pairs": tr.oracle_reduction_vs_scored_pairs,
        "end_to_end_oracle_reduction_vs_scored_pairs": tr.end_to_end_oracle_reduction_vs_scored_pairs,
        "policy_steps": [vars(x) for x in tr.policy_steps],
        "exact_raw_matches": tr.exact_raw_matches,
        "exact_canonical_matches": tr.exact_canonical_matches,
        "calibration_scope": tr.calibration_scope,
        "calibration_residual_queries": tr.calibration_residual_queries,
        "calibration_excluded_exact": tr.calibration_excluded_exact,
        "sample_rounds": tr.sample_rounds,
        "execution_exact_fraction": tr.execution_exact_fraction,
        "mixture_lower_bound": tr.mixture_lower_bound,
        "bound_method": tr.bound_method,
        "exact_connectivity_matches": tr.exact_connectivity_matches,
        "contract_vacuous": tr.contract_vacuous,
        "approximate_matches": tr.approximate_matches,
        "unmatched": tr.unmatched,
    }))

    payload = {
        "dataset": "TDC BindingDB_Kd public mirror",
        "dataset_rows_raw": 52274,
        "benchmark_rows": len(df),
        "calibration_rows": len(calibration_right),
        "evaluation_rows": len(right),
        "top_targets": args.top_targets,
        "per_target_cap": args.per_target,
        "representation_modes": modes,
        "workload_generator": "v2 seeded atom renumbering (python random.Random), platform independent",
        "workload_sha256": records_sha256(left, right_all),
        "seed": args.seed,
        "prep_s": prep_s,
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
