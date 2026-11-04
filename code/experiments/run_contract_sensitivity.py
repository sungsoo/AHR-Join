from __future__ import annotations
import argparse, json, time
from pathlib import Path
from txagentrag.join import AHRJoinEngine, JoinContract
from run_bindingdb_ahr_join import load_benchmark, build_records, stratified_calibration_split, match_metrics, decision_metrics


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,required=True); ap.add_argument('--output',type=Path,default=Path('results/contract_sensitivity.json')); ap.add_argument('--seed',type=int,default=17)
    args=ap.parse_args()
    df=load_benchmark(args.data, top_targets=20, per_target=50, seed=args.seed)
    left,right_all,_=build_records(df,args.seed)
    cal,test=stratified_calibration_split(right_all,10,args.seed,left=left,residual_total=150)  # v2 residual calibration
    oracle=lambda l,r:l.truth_key==r.truth_key
    rows=[]
    for target in (0.80,0.90,0.95,0.98,0.99):  # v2: .99 exceeds what 150 residual queries can certify
        c=JoinContract(connectivity_tier="off",  # v2 D4: isolate the approximate path on the stereo-loss benchmark
        target_recall=target,confidence=.95,sample_size=len(cal),thresholds=(.99,.95,.90,.85,.80,.70,.60,.50,.40,.30,.20),uncertain_margin=.025,max_oracle_candidates=3,use_qualifier_blocking=True,random_seed=args.seed)
        t=time.perf_counter(); res=AHRJoinEngine(c).join(left,test,oracle=oracle,calibration_right=cal); elapsed=time.perf_counter()-t
        tr=res.trace
        rows.append({'target_recall':target,'selected_threshold':tr.selected_threshold,'contract_met':tr.contract_met,'calibration_lb':tr.policy_steps[-1].recall_lower_bound if tr.policy_steps else None,**match_metrics(res.mapping(),left,test),**decision_metrics(res.mapping(),left,test),'oracle_calls':tr.oracle_calls,'execution_oracle_calls':tr.execution_oracle_calls,'calibration_oracle_calls':tr.calibration_oracle_calls,'total_oracle_calls':tr.total_oracle_calls,'scored_pairs':tr.scored_pairs,'calibration_scored_pairs':tr.calibration_scored_pairs,'end_to_end_scored_pairs':tr.end_to_end_scored_pairs,'oracle_reduction_vs_scored_pairs':tr.oracle_reduction_vs_scored_pairs,'end_to_end_oracle_reduction_vs_scored_pairs':tr.end_to_end_oracle_reduction_vs_scored_pairs,'elapsed_s':elapsed})
    payload={'dataset':'BindingDB_Kd controlled heterogeneous-view benchmark','seed':args.seed,'calibration_rows':len(cal),'evaluation_rows':len(test),'rows':rows}
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(payload,indent=2)); print(json.dumps(payload,indent=2))
if __name__=='__main__': main()
