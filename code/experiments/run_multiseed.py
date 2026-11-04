from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def ms(vals):
    return {"mean": statistics.mean(vals), "stdev": statistics.stdev(vals) if len(vals) > 1 else 0.0}


def summarize_method(rows, name):
    xs=[]
    for payload in rows:
        xs.append(next(r for r in payload["results"] if r["name"] == name))
    keys=["precision","recall","f1","mean_jaccard","mean_recall_at_k",
          "mean_recall_at_1","mean_recall_at_5","mean_recall_at_10",
          "mean_ndcg_at_10","elapsed_s"]
    out={k:ms([x[k] for x in xs]) for k in keys}
    for k in ["pair_evaluation_reduction_ratio","oracle_calls","execution_oracle_calls",
              "calibration_oracle_calls","total_oracle_calls",
              "oracle_reduction_vs_scored_pairs",
              "end_to_end_oracle_reduction_vs_scored_pairs",
              "calibration_scored_pairs","execution_scored_pairs","end_to_end_scored_pairs"]:
        if all(k in x for x in xs): out[k]=ms([x[k] for x in xs])
    if name.startswith("AHR-Join"):
        out["selected_thresholds"]=[x["selected_threshold"] for x in xs]
        out["contracts_met"]=[x["contract_met"] for x in xs]
        out["calibration_lower_bounds"]=[(x["policy_steps"][-1]["recall_lower_bound"] if x.get("policy_steps") else x.get("residual_lower_bound")) for x in xs]
        out["contracts_vacuous"]=[bool(x.get("contract_vacuous", False)) for x in xs]
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--bindingdb',type=Path,required=True)
    ap.add_argument('--wd50k',type=Path,required=True)
    ap.add_argument('--output',type=Path,default=Path('results/final_multiseed_summary.json'))
    ap.add_argument('--out-dir',type=Path,default=Path('results/final_multiseed'))
    ap.add_argument('--seeds',nargs='+',type=int,default=[11,17,23,31,47])
    ap.add_argument('--reuse-existing',action='store_true',
                    help='v1: reuse per-seed raw files already in --out-dir (resumable runs); computation is unchanged')
    a=ap.parse_args(); a.out_dir.mkdir(parents=True,exist_ok=True)
    here=Path(__file__).resolve().parent
    binding=[]; wd=[]
    for seed in a.seeds:
        bp=a.out_dir/f'binding_{seed}.json'; wp=a.out_dir/f'wd50k_{seed}.json'
        if not (a.reuse_existing and bp.exists()):
            run([sys.executable,str(here/'run_bindingdb_ahr_join.py'),'--data',str(a.bindingdb),'--output',str(bp),'--top-targets','20','--per-target','50','--calibration-per-target','10','--seed',str(seed)])
        if not (a.reuse_existing and wp.exists()):
            run([sys.executable,str(here/'run_wd50k_qualifier.py'),'--data',str(a.wd50k),'--output',str(wp),'--seed',str(seed)])
        binding.append(json.loads(bp.read_text())); wd.append(json.loads(wp.read_text()))
    names=['raw_exact','canonical_exact','fingerprint_global_fixed_0.90','qualifier_fp_fixed_0.90','AHR-Join (approximate path only)','AHR-Join']
    summary={
        'seeds':a.seeds,'n':len(a.seeds),'calibration_per_target':10,
        'evaluation_rows_per_seed':binding[0]['evaluation_rows'],
        'methods':{name:summarize_method(binding,name) for name in names},
        'wd50k100':{
            'entity_only_expected_accuracy':ms([x['entity_only_expected_accuracy'] for x in wd]),
            'qualifier_aware_expected_accuracy':ms([x['qualifier_aware_expected_accuracy'] for x in wd]),
            'absolute_gain':ms([x['absolute_gain'] for x in wd]),
            'evaluation_queries':wd[0]['evaluation_queries'],
            'duplicate_triple_groups':wd[0]['duplicate_triple_groups'],
        }
    }
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
