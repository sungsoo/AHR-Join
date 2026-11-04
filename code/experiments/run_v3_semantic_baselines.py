from __future__ import annotations

import argparse, json, time
from collections import defaultdict
from pathlib import Path

from run_bindingdb_ahr_join import (
    load_benchmark, build_records, stratified_calibration_split, evaluate
)
from txagentrag.join import AHRJoinEngine, JoinContract, MoleculeCanonicalizer


def oracle_cross_product(left,right,oracle):
    out={};calls=0
    for r in right:
        for l in left:
            calls+=1
            if oracle(l,r): out[r.key]=l.key; break
    return out,calls,len(left)*len(right)


def similarity_cascade(left,right,oracle,k=5,feature_block=False):
    can=MoleculeCanonicalizer(); lc={l.key:can.canonicalize(l.representation) for l in left}
    by_target=defaultdict(list)
    if feature_block:
        for l in left: by_target[l.qualifiers.get('target')].append(l)
    out={}; calls=0; scored=0
    for r in right:
        rc=can.canonicalize(r.representation)
        pool=by_target.get(r.qualifiers.get('target'),[]) if feature_block else left
        fps=can.bulk_tanimoto([lc[l.key] for l in pool],rc); scored+=len(pool)
        ranked=sorted(zip(fps,pool),key=lambda z:(-z[0],z[1].key))[:k]
        for _,l in ranked:
            calls+=1
            if oracle(l,r): out[r.key]=l.key; break
    return out,calls,scored


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--seed',type=int,default=17);args=ap.parse_args()
    df=load_benchmark(args.data,top_targets=20,per_target=50,seed=args.seed)
    left,right_all,_=build_records(df,args.seed);cal,right=stratified_calibration_split(right_all,10,args.seed,left=left,residual_total=150)  # v2
    oracle=lambda l,r:l.truth_key==r.truth_key
    rows=[]
    t=time.perf_counter();m,calls,scored=oracle_cross_product(left,right,oracle);e=time.perf_counter()-t
    rows.append(evaluate('naive_semantic_oracle',m,left,right,e,{'oracle_calls':calls,'scored_pairs':scored,'note':'pairwise oracle baseline'}))
    for k in (3,8):
        t=time.perf_counter();m,calls,scored=similarity_cascade(left,right,oracle,k=k,feature_block=False);e=time.perf_counter()-t
        rows.append(evaluate(f'global_similarity_cascade_k{k}',m,left,right,e,{'oracle_calls':calls,'scored_pairs':scored,'note':'general proxy->oracle cascade; mechanism-level, not official LOTUS'}))
        t=time.perf_counter();m,calls,scored=similarity_cascade(left,right,oracle,k=k,feature_block=True);e=time.perf_counter()-t
        rows.append(evaluate(f'feature_cnf_cascade_k{k}',m,left,right,e,{'oracle_calls':calls,'scored_pairs':scored,'note':'target-equality feature + molecular proxy; FDJ-inspired mechanism-level baseline, not official FDJ'}))
    c=JoinContract(connectivity_tier="off",  # v2 D4: isolate the approximate path on the stereo-loss benchmark
        target_recall=.95,confidence=.95,sample_size=len(cal),thresholds=(.99,.95,.90,.85,.80,.70,.60,.50,.40,.30,.20),uncertain_margin=.025,max_oracle_candidates=3,random_seed=args.seed)
    t=time.perf_counter();res=AHRJoinEngine(c).join(left,right,oracle=oracle,calibration_right=cal);e=time.perf_counter()-t
    tr=res.trace
    rows.append(evaluate('AHR-Join-v5',res.mapping(),left,right,e,{'oracle_calls':tr.total_oracle_calls,'execution_oracle_calls':tr.execution_oracle_calls,'calibration_oracle_calls':tr.calibration_oracle_calls,'scored_pairs':tr.end_to_end_scored_pairs,'selected_threshold':tr.selected_threshold,'contract_met':tr.contract_met,'note':'full proposed operator; calibration+execution cost'}))
    payload={'seed':args.seed,'benchmark_rows':len(df),'calibration_rows':len(cal),'evaluation_rows':len(right),'results':rows,'baseline_scope':'Mechanism-level reduced comparison using a shared deterministic pair oracle. These rows are not claimed as official LOTUS/FDJ/SemJoin implementations.'}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(payload,indent=2),encoding='utf-8');print(json.dumps(payload,indent=2))
if __name__=='__main__':main()
