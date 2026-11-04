from __future__ import annotations
import argparse,json,time
from pathlib import Path
from run_bindingdb_ahr_join import load_benchmark,build_records,stratified_calibration_split,match_metrics
from txagentrag.join import AHRJoinEngine,JoinContract
TH=(.99,.95,.90,.85,.80,.70,.60,.50,.40,.30,.20)

def run(data,seed,per_target,bulk=True):
    df=load_benchmark(data,top_targets=20,per_target=per_target,seed=seed)
    left,right_all,_=build_records(df,seed)
    # v9: calibration size scales with the workload (10% of rows, at most 150); a fixed 150 absorbed every
    # residual query of the 500-row profile and left an exact-only evaluation set.
    cal,right=stratified_calibration_split(right_all,5,seed,left=left,residual_total=min(150,max(30,round(.1*len(df)))))
    c=JoinContract(connectivity_tier="off",  # v2 D4: isolate the approximate path on the stereo-loss benchmark
        target_recall=.90,confidence=.95,sample_size=len(cal),thresholds=TH,
                   uncertain_margin=.025,max_oracle_candidates=3,random_seed=seed,use_bulk_similarity=bulk)
    t=time.perf_counter();res=AHRJoinEngine(c).join(left,right,oracle=lambda l,r:l.truth_key==r.truth_key,calibration_right=cal);elapsed=time.perf_counter()-t
    tr=res.trace;m=match_metrics(res.mapping(),left,right)
    return {'benchmark_rows':len(df),'calibration_rows':len(cal),'evaluation_rows':len(right),'logical_pairs':len(left)*len(right),
            'bulk_similarity':bulk,'elapsed_s':elapsed,'precision':m['precision'],'recall':m['recall'],'f1':m['f1'],
            'selected_threshold':tr.selected_threshold,'contract_met':tr.contract_met,'scored_pairs':tr.end_to_end_scored_pairs,
            'total_oracle_calls':tr.total_oracle_calls,'pair_evaluation_reduction':1-tr.end_to_end_scored_pairs/(len(left)*len(right)) if left and right else 0.0}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--seed',type=int,default=17);args=ap.parse_args()
    rows=[]
    for pt in (25,50,100,200): rows.append(run(args.data,args.seed,pt,True))
    # Engineering ablation at the largest workload.
    rows.append(run(args.data,args.seed,200,False))
    out={'seed':args.seed,'top_targets':20,'target_recall_for_scale_test':.90,'rows':rows,'timing_note':'Measured in the authoring Linux CPU sandbox; not MacBook M3 timing.'}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
