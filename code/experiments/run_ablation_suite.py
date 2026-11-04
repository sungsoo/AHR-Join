from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from run_bindingdb_ahr_join import (
    build_records,
    canonical_exact,
    decision_metrics,
    evaluate,
    fixed_fp,
    load_benchmark,
    match_metrics,
    stratified_calibration_split,
)
from txagentrag.join import AHRJoinEngine, JoinContract, MoleculeCanonicalizer

THRESHOLDS=(0.99,0.95,0.90,0.85,0.80,0.70,0.60,0.50,0.40,0.30,0.20)


def run_adaptive(left, calibration, evaluation, seed, *, qualifiers=True, execution_oracle=True):
    oracle=lambda l,r:l.truth_key==r.truth_key
    c=JoinContract(connectivity_tier="off",  # v2 D4: isolate the approximate path on the stereo-loss benchmark
        
        target_recall=.95, confidence=.95, sample_size=len(calibration), thresholds=THRESHOLDS,
        uncertain_margin=.025, max_oracle_candidates=3, use_qualifier_blocking=qualifiers,
        qualifier_keys=("target","measurement") if qualifiers else (), random_seed=seed,
        enable_execution_oracle=execution_oracle,
    )
    t=time.perf_counter()
    res=AHRJoinEngine(c).join(left,evaluation,oracle=oracle,calibrate=True,calibration_right=calibration)
    elapsed=time.perf_counter()-t
    out=evaluate("",res.mapping(),left,evaluation,elapsed,{
        "selected_threshold":res.trace.selected_threshold,
        "contract_met":res.trace.contract_met,
        "scored_pairs":res.trace.scored_pairs,
        "pair_evaluation_reduction_ratio":res.trace.pair_evaluation_reduction_ratio,
        "oracle_calls":res.trace.oracle_calls,
        "execution_oracle_calls":res.trace.execution_oracle_calls,
        "calibration_oracle_calls":res.trace.calibration_oracle_calls,
        "total_oracle_calls":res.trace.total_oracle_calls,
        "calibration_scored_pairs":res.trace.calibration_scored_pairs,
        "end_to_end_scored_pairs":res.trace.end_to_end_scored_pairs,
        "oracle_reduction_vs_scored_pairs":res.trace.oracle_reduction_vs_scored_pairs,
        "end_to_end_oracle_reduction_vs_scored_pairs":res.trace.end_to_end_oracle_reduction_vs_scored_pairs,
    })
    return out


def global_random_split(right_all, n_cal, seed):
    rng=random.Random(seed+31337)
    items=list(right_all); rng.shuffle(items)
    return items[:n_cal], items[n_cal:]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--output',type=Path,default=Path('results/final/ablation_seed17.json'))
    ap.add_argument('--seed',type=int,default=17)
    a=ap.parse_args()
    df=load_benchmark(a.data,top_targets=20,per_target=50,seed=a.seed)
    left,right_all,_=build_records(df,a.seed)
    cal,ev=stratified_calibration_split(right_all,10,a.seed,left=left,residual_total=150)  # v2 residual calibration
    rows=[]

    full=run_adaptive(left,cal,ev,a.seed,qualifiers=True,execution_oracle=True); full['name']='AHR-Join full'; rows.append(full)
    nq=run_adaptive(left,cal,ev,a.seed,qualifiers=False,execution_oracle=True); nq['name']='No qualifiers'; rows.append(nq)
    nox=run_adaptive(left,cal,ev,a.seed,qualifiers=True,execution_oracle=False); nox['name']='No execution oracle'; rows.append(nox)

    t=time.perf_counter(); fr=fixed_fp(left,ev,.90,qualifier_blocking=True); elapsed=time.perf_counter()-t
    fixed=evaluate('Fixed threshold / no agentic policy',fr.mapping(),left,ev,elapsed,{
        'selected_threshold':.90,'contract_met':False,'scored_pairs':fr.trace.scored_pairs,
        'pair_evaluation_reduction_ratio':fr.trace.pair_evaluation_reduction_ratio,
        'oracle_calls':0,'oracle_reduction_vs_scored_pairs':1.0})
    rows.append(fixed)

    gr_cal,gr_ev=global_random_split(right_all,len(cal),a.seed)
    rnd=run_adaptive(left,gr_cal,gr_ev,a.seed,qualifiers=True,execution_oracle=True); rnd['name']='Global-random calibration'; rows.append(rnd)

    canon=MoleculeCanonicalizer(); t=time.perf_counter(); cm=canonical_exact(left,ev,canon); elapsed=time.perf_counter()-t
    nop=evaluate('No fingerprint proxy / canonical exact',cm,left,ev,elapsed,{
        'selected_threshold':None,'contract_met':False,'scored_pairs':0,
        'pair_evaluation_reduction_ratio':1.0,'oracle_calls':0,'oracle_reduction_vs_scored_pairs':1.0})
    rows.append(nop)

    payload={
        'dataset':'TDC BindingDB_Kd controlled heterogeneous views',
        'seed':a.seed,'calibration_rows_stratified':len(cal),'evaluation_rows_stratified':len(ev),
        'note':'No-provenance is a traceability ablation handled separately because provenance is intentionally not used as a matching feature.',
        'rows':rows,
    }
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(json.dumps(payload,indent=2))

if __name__=='__main__': main()
