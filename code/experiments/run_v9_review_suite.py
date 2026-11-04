from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

from rdkit import Chem

try:
    import psutil
except Exception:  # optional measurement dependency
    psutil = None

from txagentrag.join import (
    AHRJoinEngine,
    JoinContract,
    JoinRecord,
    MoleculeCanonicalizer,
    USRCATProxy,
    SupervisedERLinker,
    TfidfSemanticJoin,
    FellegiSunterLinker,
    SQLiteBlockIndex,
    anytime_stopping_time,
    required_sample_size_for_expected_rate,
    semantic_join_baseline_registry,
)
from txagentrag.join.canonicalize import CanonicalizationPolicy
from txagentrag.join.learned_er import evaluate_ranker
from txagentrag.join.metrics import evaluate_match_safety
from txagentrag.join.shift import diagnose_feature_shift, recommend_shift_mitigation

try:
    from run_bindingdb_ahr_join import load_benchmark, build_records, stratified_calibration_split
    from run_v5_review_suite import BINDINGDB_EXCERPT, randomized_smiles
    from run_v6_review_suite import crossref_records
except Exception:
    from experiments.run_bindingdb_ahr_join import load_benchmark, build_records, stratified_calibration_split
    from experiments.run_v5_review_suite import BINDINGDB_EXCERPT, randomized_smiles
    from experiments.run_v6_review_suite import crossref_records


def _truth(l: JoinRecord, r: JoinRecord) -> bool:
    return bool(l.truth_key and r.truth_key and l.truth_key == r.truth_key)


def proxy_and_er_study(data: Path, seed: int = 17) -> dict:
    """Reduced public BindingDB proxy/ER robustness study.

    The subset is intentionally small enough for CPU-only multi-conformer 3D generation in the
    frozen artifact.  This study complements rather than replaces the full 5-seed 2D headline run.
    """
    df = load_benchmark(data, top_targets=4, per_target=12, seed=seed)
    left, right, modes = build_records(df, seed)
    cal, eva = stratified_calibration_split(right, calibration_per_target=3, seed=seed)
    by_key = {r.key: r for r in left}
    left_by_truth = {r.truth_key: r for r in left}

    # Labeled calibration pairs: all same-target pairs, giving both matches and hard negatives.
    pairs = []
    for r in cal:
        for l in left:
            if l.qualifiers.get("target") == r.qualifiers.get("target"):
                pairs.append((l, r, _truth(l, r)))
    er = SupervisedERLinker(random_state=seed).fit(pairs)
    fs = FellegiSunterLinker(fp_threshold=.70).fit(pairs)
    tfidf = TfidfSemanticJoin().fit(left)
    canon = MoleculeCanonicalizer()

    rows = []
    t = time.perf_counter()
    m2 = evaluate_ranker(
        "Morgan-2D",
        lambda l, r: canon.tanimoto(canon.canonicalize(l.representation), canon.canonicalize(r.representation)),
        left,
        eva,
    ).as_dict()
    m2["elapsed_s"] = time.perf_counter() - t
    rows.append(m2)

    for conf in (1, 4):
        p3 = USRCATProxy(n_conformers=conf, optimize=False, seed=seed)
        t = time.perf_counter()
        row = evaluate_ranker(
            f"USRCAT-{conf}conf",
            lambda l, r, p=p3: p.similarity(l.representation, r.representation),
            left,
            eva,
        ).as_dict()
        row["elapsed_s"] = time.perf_counter() - t
        rows.append(row)

    t = time.perf_counter()
    row = evaluate_ranker("Supervised-ER", er.score, left, eva).as_dict()
    row["elapsed_s"] = time.perf_counter() - t
    rows.append(row)
    t = time.perf_counter()
    row = evaluate_ranker("Fellegi-Sunter-local", fs.score, left, eva).as_dict()
    row["elapsed_s"] = time.perf_counter() - t
    rows.append(row)

    # The local semantic control ranks using its own sparse index; compute equivalent metrics.
    top1 = r5 = r10 = 0; rr = 0.0; scored = 0
    t = time.perf_counter()
    for r in eva:
        ranked = tfidf.rank(r, top_k=12, same_target=True)
        scored += len(ranked)
        ranks = [i for i, (_, l) in enumerate(ranked, start=1) if _truth(l, r)]
        if ranks:
            rank = min(ranks); top1 += rank <= 1; r5 += rank <= 5; r10 += rank <= 10; rr += 1.0/rank
    n = max(1, len(eva))
    rows.append({
        "name":"TFIDF-SemBench-style-local", "top1_accuracy":top1/n, "recall_at_5":r5/n,
        "recall_at_10":r10/n, "mrr":rr/n, "pairs_scored":scored,
        "elapsed_s":time.perf_counter()-t,
    })

    return {
        "public_dataset": "BindingDB_Kd",
        "rows_total": len(left), "calibration_queries": len(cal), "evaluation_queries": len(eva),
        "targets": len({r.qualifiers['target'] for r in right}), "alias_modes": modes,
        "rows": rows,
        "scope": (
            "CPU-only reduced public BindingDB proxy/ER robustness subset. Supervised-ER and TFIDF are local controls; "
            "they are not official Splink/Dedupe/LOTUS/SemBench reproductions."
        ),
    }


class _NoisyOracle:
    def __init__(self, noise: float, seed: int):
        self.noise = float(noise); self.rng = random.Random(seed)
    def __call__(self, l: JoinRecord, r: JoinRecord) -> bool:
        ans = _truth(l, r)
        return (not ans) if self.rng.random() < self.noise else ans


def noisy_oracle_study(seed: int = 17, reps: int = 16) -> dict:
    left, right, _ = crossref_records(variants_per_positive=4, negative_variants=15)
    rows=[]
    for noise in (0.0, .05, .10, .20):
        for votes in (1,3,5):
            metrics=[]; calls=[]; disagreements=[]
            for rep in range(reps):
                c=JoinContract(
                    thresholds=(.65,), sample_size=0, uncertain_margin=.05, max_oracle_candidates=10,
                    verify_all_approximate=True, qualifier_keys=('target',), fingerprint_weight=1.0,
                    qualifier_weight=0.0, oracle_repeats=votes, oracle_accept_fraction=.51,
                )
                res=AHRJoinEngine(c).join(left,right,oracle=_NoisyOracle(noise,seed+1009*rep+votes),calibrate=False)
                m=evaluate_match_safety(res,left,right)
                metrics.append((m.precision,m.recall,m.false_discovery_rate))
                calls.append(res.trace.execution_oracle_calls)
                disagreements.append(res.trace.oracle_vote_disagreements)
            rows.append({
                'noise':noise,'votes':votes,
                'precision_mean':mean(x[0] for x in metrics),'recall_mean':mean(x[1] for x in metrics),
                'fdr_mean':mean(x[2] for x in metrics),'atomic_oracle_calls_mean':mean(calls),
                'vote_disagreements_mean':mean(disagreements),
            })
    # Finite-budget fail-closed profile at a fixed noisy setting.
    budget_rows=[]
    for cap in (6,18,36,72,None):
        c=JoinContract(
            thresholds=(.65,),sample_size=0,uncertain_margin=.05,max_oracle_candidates=10,
            verify_all_approximate=True,qualifier_keys=('target',),fingerprint_weight=1.0,qualifier_weight=0.0,
            oracle_repeats=3,oracle_accept_fraction=.51,max_execution_oracle_calls=cap,
        )
        res=AHRJoinEngine(c).join(left,right,oracle=_NoisyOracle(.10,seed+999),calibrate=False)
        m=evaluate_match_safety(res,left,right)
        budget_rows.append({
            'cap':cap,'precision':m.precision,'recall':m.recall,'fdr':m.false_discovery_rate,
            'atomic_calls':res.trace.execution_oracle_calls,
            'budget_exhausted_queries':res.trace.oracle_budget_exhausted_queries,
            'unmatched':res.trace.unmatched,
        })
    # A small stereo-stripped workload makes the budget/recall trade-off explicit: exact raw
    # identities remain free, while four chiral queries require approximate verification.
    amb_left=[]; amb_right=[]
    for i,smi in enumerate(BINDINGDB_EXCERPT):
        mol=Chem.MolFromSmiles(smi)
        if mol is None or not Chem.FindMolChiralCenters(mol,includeUnassigned=True):
            continue
        truth=f"STEREO:{i}"
        amb_left.append(JoinRecord(f"SL{i}",smi,{'target':'STEREO'},truth_key=truth))
        m2=Chem.Mol(mol); Chem.RemoveStereochemistry(m2)
        alias=Chem.MolToSmiles(m2,canonical=True,isomericSmiles=False)
        amb_right.append(JoinRecord(f"SR{i}",alias,{'target':'STEREO'},truth_key=truth))
    forced_budget=[]
    for cap in (3,6,9,12,15,None):
        c=JoinContract(
            thresholds=(.70,),sample_size=0,verify_all_approximate=True,max_oracle_candidates=10,
            qualifier_keys=('target',),fingerprint_weight=1.0,qualifier_weight=0.0,
            oracle_repeats=3,oracle_accept_fraction=.51,max_execution_oracle_calls=cap,
        )
        res=AHRJoinEngine(c).join(amb_left,amb_right,oracle=_truth,calibrate=False)
        m=evaluate_match_safety(res,amb_left,amb_right)
        forced_budget.append({
            'cap':cap,'precision':m.precision,'recall':m.recall,'atomic_calls':res.trace.execution_oracle_calls,
            'budget_exhausted_queries':res.trace.oracle_budget_exhausted_queries,'unmatched':res.trace.unmatched,
        })
    return {
        'rows':rows,'budget_rows':budget_rows,'forced_ambiguous_budget_rows':forced_budget,
        'deployment_model':[
            'Curated cross-reference or expert adjudication: high precision, high unit cost.',
            'Model/ensemble verification: scalable, but correlated errors weaken repeated-vote gains.',
            'Experimental labels: strongest domain evidence but generally too slow for online join control.',
        ],
        'claim_boundary':'Injected oracle errors are independent Bernoulli flips. Majority voting does not protect against correlated or systematically biased oracle errors.',
    }


def anytime_calibration_study(seed: int = 17, reps: int = 48) -> dict:
    fixed = required_sample_size_for_expected_rate(.95,.99,confidence=.95,family_size=11,max_n=10000)
    all_stop,_=anytime_stopping_time([1]*max(250,fixed or 0),.95,confidence=.95,family_size=11,prior_mean=.99,prior_strength=100)
    rng=random.Random(seed)
    stops=[]
    max_n=400
    for _ in range(reps):
        seq=[1 if rng.random()<.99 else 0 for _ in range(max_n)]
        stop,_=anytime_stopping_time(seq,.95,confidence=.95,family_size=11,prior_mean=.99,prior_strength=100)
        stops.append(stop)
    finite=[x for x in stops if x is not None]
    return {
        'target_recall':.95,'confidence':.95,'threshold_family':11,
        'fixed_n_cp_anticipated_99pct':fixed,
        'beta_mixture_all_success_stop':all_stop,
        'all_success_sample_saving_fraction':(fixed-all_stop)/fixed if fixed and all_stop else None,
        'p99_monte_carlo_reps':reps,'max_n':max_n,'stopped_fraction':len(finite)/reps,
        'stop_median_if_stopped':median(finite) if finite else None,
        'stop_mean_if_stopped':mean(finite) if finite else None,
        'assumption':'Optional sequential mode uses an i.i.d. Bernoulli stream and precommitted beta-mixture betting parameters; default fixed-n CP remains the weaker-assumption certificate.',
    }


def canonicalization_conflict_study() -> dict:
    examples=[
        ('salt','CC(=O)[O-].[Na+]','CC(=O)O'),
        ('tautomer','O=c1[nH]cc[nH]1','Oc1ncc[nH]1'),
        ('stereo','C[C@H](O)C(=O)O','C[C@@H](O)C(=O)O'),
        ('multifragment','CCO.O','CCO'),
    ]
    policies={
        'conservative':CanonicalizationPolicy(),
        'neutralize':CanonicalizationPolicy(neutralize=True),
        'tautomer':CanonicalizationPolicy(canonicalize_tautomer=True),
        'stereo_insensitive':CanonicalizationPolicy(preserve_stereo=False),
        'reject_multifragment':CanonicalizationPolicy(fragment_policy='reject_multifragment'),
    }
    rows=[]
    for name,a,b in examples:
        for pname,policy in policies.items():
            c=MoleculeCanonicalizer(policy=policy); ca=c.canonicalize(a); cb=c.canonicalize(b)
            rows.append({
                'case':name,'policy':pname,'policy_label':policy.label,
                'same_inchikey':bool(ca.inchikey and cb.inchikey and ca.inchikey==cb.inchikey),
                'same_canonical':bool(ca.canonical_smiles and ca.canonical_smiles==cb.canonical_smiles),
                'warning_a':ca.warning,'warning_b':cb.warning,
            })
    return {
        'rows':rows,
        'provenance_fields':['canonicalization_policy','join_contract_hash','join_method','join_verified','oracle_consensus_checks','oracle_vote_disagreements'],
        'policy':'Canonicalization transformations are identity-policy choices. A materialized correspondence carries the policy label/hash so downstream retrieval can distinguish policy-sensitive links.',
    }


def natural_target_drift_study(data: Path, seed: int = 17, reps: int = 12) -> dict:
    df=load_benchmark(data,top_targets=8,per_target=60,seed=seed)
    left,right,modes=build_records(df,seed)
    groups=defaultdict(list)
    for r in right: groups[r.qualifiers['target']].append(r)
    # Source-intrinsic target strata: rank targets by fraction of controlled stereo-stripped aliases.
    difficulty=[]
    for t,rs in groups.items():
        frac=sum(r.payload.get('mode')=='stereo_stripped' for r in rs)/len(rs)
        difficulty.append((frac,t))
    difficulty.sort()
    easy={t for _,t in difficulty[:3]}; hard={t for _,t in difficulty[-3:]}
    cal=[r for r in right if r.qualifiers['target'] in easy]
    exe=[r for r in right if r.qualifiers['target'] in hard]
    drift=diagnose_feature_shift(left,cal,exe,alpha=.05,min_ks=.10)
    mitigation=recommend_shift_mitigation(drift)

    # False-warning rate under stratified random splits from the same target mixture.
    rng=random.Random(seed+771); fp=0; maxstats=[]
    for rep in range(reps):
        a=[]; b=[]
        for t,rs0 in groups.items():
            rs=list(rs0); rng.shuffle(rs); cut=len(rs)//2; a.extend(rs[:cut]); b.extend(rs[cut:])
        d=diagnose_feature_shift(left,a,b,alpha=.05,min_ks=.10)
        fp += int(d.warning); maxstats.append(max((x.ks_stat for x in d.stats),default=0.0))
    return {
        'alias_modes':modes,'target_difficulty':difficulty,
        'easy_targets':sorted(easy),'hard_targets':sorted(hard),
        'natural_stratum_warning':drift.warning,
        'stats':[{
            'feature':x.feature,'ks':x.ks_stat,'p':x.pvalue,'cal_mean':x.calibration_mean,'exec_mean':x.execution_mean,'warning':x.warning
        } for x in drift.stats],
        'recommended_mitigation':mitigation.__dict__,
        'same_mixture_false_warning_rate':fp/reps,
        'same_mixture_mean_max_ks':mean(maxstats),
        'scope':'Uses real BindingDB molecules/target composition; source-view aliasing remains controlled, so this is a natural-molecule/target drift stress rather than a fully natural multi-source gold standard.',
    }


def concurrency_profile(seed: int = 17) -> dict:
    rng=random.Random(seed)
    base=list(BINDINGDB_EXCERPT[:10])
    left=[]; right=[]
    targets=50; left_per_target=200; right_per_target=40
    for t in range(targets):
        target=f'T{t:02d}'
        for i in range(left_per_target):
            smi=base[(i+t)%len(base)]
            left.append(JoinRecord(f'L:{t}:{i}',smi,{'target':target}))
        for j in range(right_per_target):
            smi=base[(j*3+t)%len(base)]
            right.append(JoinRecord(f'R:{t}:{j}',randomized_smiles(smi,seed+t*1000+j),{'target':target}))
    rng.shuffle(right)
    tmp=Path(tempfile.gettempdir())/f'ahr_v9_{os.getpid()}.sqlite'
    idx=SQLiteBlockIndex(tmp)
    t=time.perf_counter(); idx.build(left); build_s=time.perf_counter()-t
    db_bytes=tmp.stat().st_size if tmp.exists() else 0
    plan=idx.explain_block_query('T00')

    # Concurrency benchmark: isolate DBMS B-tree lookup with one read-only connection per worker.
    # Mixing RDKit objects into Python thread pools was observed to have runtime-dependent behavior,
    # so the chemistry kernel is profiled separately below in a deterministic single-thread pass.
    tls=threading.local()
    def lookup(r: JoinRecord) -> int:
        if not hasattr(tls,'con'):
            tls.con=idx.connect()
        return len(idx.query_block(tls.con,r.qualifiers['target']))

    rows=[]
    for workers in (1,2,4,8):
        t=time.perf_counter()
        if workers==1:
            counts=[lookup(r) for r in right]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                counts=list(ex.map(lookup,right,chunksize=16))
        elapsed=time.perf_counter()-t
        rows.append({
            'workers':workers,'lookup_elapsed_s':elapsed,'lookup_queries_per_s':len(right)/elapsed,
            'candidate_rows_returned':sum(counts),'candidate_rows_per_s':sum(counts)/elapsed,
        })

    # Physical similarity kernel over the same 400K post-block pairs, deliberately outside the
    # thread pool.  Fingerprints are cached once, as they would be in a physical operator column.
    proc = psutil.Process(os.getpid()) if psutil is not None else None
    rss_before_cache = proc.memory_info().rss if proc is not None else None
    canon=MoleculeCanonicalizer()
    lcanon={r.key:canon.canonicalize(r.representation) for r in left}
    qcanon={r.key:canon.canonicalize(r.representation) for r in right}
    rss_after_cache = proc.memory_info().rss if proc is not None else None
    con=idx.connect(); kernel_pairs=0
    t=time.perf_counter()
    try:
        for r in right:
            dbrows=idx.query_block(con,r.qualifiers['target'])
            cs=[lcanon[k] for k,_ in dbrows]
            vals=canon.bulk_tanimoto(cs,qcanon[r.key])
            kernel_pairs += len(vals)
    finally:
        con.close()
    kernel_s=time.perf_counter()-t

    logical=len(left)*len(right)
    try: tmp.unlink()
    except OSError: pass
    return {
        'left_rows':len(left),'right_rows':len(right),'logical_pairs':logical,
        'physical_scored_pairs':left_per_target*len(right),
        'pair_reduction':1-(left_per_target*len(right))/logical,
        'sqlite_build_s':build_s,'sqlite_file_bytes':db_bytes,'query_plan':plan,
        'lookup_concurrency_rows':rows,
        'single_thread_bulk_kernel_s':kernel_s,
        'single_thread_bulk_pairs_per_s':kernel_pairs/max(kernel_s,1e-12),
        'rss_before_fingerprint_cache_bytes':rss_before_cache,
        'rss_after_fingerprint_cache_bytes':rss_after_cache,
        'fingerprint_cache_rss_delta_bytes':(rss_after_cache-rss_before_cache) if rss_before_cache is not None and rss_after_cache is not None else None,
        'scope':'Portable SQLite B-tree blocking plus a separately profiled RDKit bulk kernel. The concurrency profile intentionally isolates read-only DBMS lookup; it is not a native vectorized/columnar engine implementation. RSS is recorded when psutil is available.',
    }

def _section_payload(section: str, data: Path, seed: int) -> dict:
    if section == 'proxy_and_er': return proxy_and_er_study(data,seed)
    if section == 'noisy_oracle': return noisy_oracle_study(seed)
    if section == 'anytime_calibration': return anytime_calibration_study(seed)
    if section == 'canonicalization_conflicts': return canonicalization_conflict_study()
    if section == 'natural_target_drift': return natural_target_drift_study(data,seed)
    if section == 'dbms_concurrency': return concurrency_profile(seed)
    if section == 'official_baseline_registry': return semantic_join_baseline_registry()
    raise ValueError(section)


def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument('--bindingdb-data',type=Path,required=True)
    ap.add_argument('--output',type=Path,default=Path('../results/v9_review_suite.json'))
    ap.add_argument('--seed',type=int,default=17)
    ap.add_argument('--only',choices=(
        'proxy_and_er','noisy_oracle','anytime_calibration','canonicalization_conflicts',
        'natural_target_drift','dbms_concurrency','official_baseline_registry',
    ))
    args=ap.parse_args()
    if args.only:
        payload=_section_payload(args.only,args.bindingdb_data,args.seed)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(payload,indent=2,sort_keys=True),encoding='utf-8')
        return

    # Run each heavy section in a fresh interpreter. RDKit + Python-thread concurrency can interact
    # poorly after long conformer/shift workloads; process isolation makes the release harness
    # deterministic and keeps each measurement's runtime state independent.
    sections=(
        'proxy_and_er','noisy_oracle','anytime_calibration','canonicalization_conflicts',
        'natural_target_drift','dbms_concurrency','official_baseline_registry',
    )
    tempdir=args.output.parent/'v9_isolated_parts'; tempdir.mkdir(parents=True,exist_ok=True)
    payload={'version':'v9','seed':args.seed}
    env=dict(os.environ)
    src_root=str((Path(__file__).resolve().parents[1]/'src').resolve())
    env['PYTHONPATH']=src_root + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    for section in sections:
        part=tempdir/f'{section}.json'
        cmd=[sys.executable,str(Path(__file__).resolve()),'--bindingdb-data',str(args.bindingdb_data),
             '--output',str(part),'--seed',str(args.seed),'--only',section]
        subprocess.run(cmd,check=True,env=env)
        payload[section]=json.loads(part.read_text(encoding='utf-8'))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,indent=2,sort_keys=True),encoding='utf-8')
    print(json.dumps(payload,indent=2,sort_keys=True))


if __name__=='__main__':
    main()
