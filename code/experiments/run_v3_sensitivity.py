from __future__ import annotations

import argparse, json, time
from pathlib import Path

from run_bindingdb_ahr_join import (
    load_benchmark, build_records, stratified_calibration_split, evaluate
)
from txagentrag.join import AHRJoinEngine, JoinContract

DEFAULT_THRESHOLDS=(0.99,0.95,0.90,0.85,0.80,0.70,0.60,0.50,0.40,0.30,0.20)


def run_once(left, cal, right, seed, *, thresholds=DEFAULT_THRESHOLDS, epsilon=.025, k=3,
             qweight=.12, bulk=True, target_recall=.95):
    c=JoinContract(connectivity_tier="off",  # v2 D4: isolate the approximate path on the stereo-loss benchmark
        
        target_recall=target_recall, confidence=.95, sample_size=len(cal), thresholds=tuple(thresholds),
        uncertain_margin=epsilon, max_oracle_candidates=k,
        fingerprint_weight=1.0-qweight, qualifier_weight=qweight,
        use_qualifier_blocking=True, random_seed=seed, use_bulk_similarity=bulk,
    )
    eng=AHRJoinEngine(c)
    oracle=lambda l,r:l.truth_key==r.truth_key
    t=time.perf_counter(); res=eng.join(left,right,oracle=oracle,calibration_right=cal); elapsed=time.perf_counter()-t
    tr=res.trace
    row=evaluate("AHR-Join",res.mapping(),left,right,elapsed,{
        "selected_threshold":tr.selected_threshold,"contract_met":tr.contract_met,
        "total_oracle_calls":tr.total_oracle_calls,"execution_oracle_calls":tr.execution_oracle_calls,
        "calibration_oracle_calls":tr.calibration_oracle_calls,"end_to_end_scored_pairs":tr.end_to_end_scored_pairs,
        "end_to_end_oracle_reduction_vs_scored_pairs":tr.end_to_end_oracle_reduction_vs_scored_pairs,
        "lower_bound":tr.policy_steps[-1].recall_lower_bound if tr.policy_steps else 1.0,
    })
    return row


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--seed',type=int,default=17)
    args=ap.parse_args()
    df=load_benchmark(args.data,top_targets=20,per_target=50,seed=args.seed)
    left,right_all,_=build_records(df,args.seed)
    cal,right=stratified_calibration_split(right_all,10,args.seed,left=left,residual_total=150)  # v2 residual calibration
    out={"seed":args.seed,"benchmark_rows":len(df),"calibration_rows":len(cal),"evaluation_rows":len(right),"experiments":{}}

    families={
        "coarse":(0.95,0.80,0.60,0.40,0.20),
        "default":DEFAULT_THRESHOLDS,
        "dense":(0.99,0.97,0.95,0.92,0.90,0.87,0.85,0.82,0.80,0.75,0.70,0.60,0.50,0.40,0.30,0.20),
    }
    out["experiments"]["threshold_family"]={k:run_once(left,cal,right,args.seed,thresholds=v) for k,v in families.items()}
    out["experiments"]["epsilon"]={str(v):run_once(left,cal,right,args.seed,epsilon=v) for v in (0.0,0.01,0.025,0.05,0.10)}
    out["experiments"]["max_oracle_k"]={str(v):run_once(left,cal,right,args.seed,k=v) for v in (1,2,3,5,8)}
    out["experiments"]["qualifier_weight"]={str(v):run_once(left,cal,right,args.seed,qweight=v) for v in (0.0,0.06,0.12,0.20,0.30)}
    out["experiments"]["bulk_similarity"]={str(v):run_once(left,cal,right,args.seed,bulk=v) for v in (False,True)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
