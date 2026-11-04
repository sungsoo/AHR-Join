from __future__ import annotations

import argparse, json, random
from collections import defaultdict
from pathlib import Path

from run_bindingdb_ahr_join import load_benchmark, build_records, match_metrics, decision_metrics
from txagentrag.join import AHRJoinEngine, JoinContract, MoleculeCanonicalizer, diagnose_proxy_shift

TH=(0.99,0.95,0.90,0.85,0.80,0.70,0.60,0.50,0.40,0.30,0.20)


def candidate_coverage(left, right, threshold):
    can=MoleculeCanonicalizer(); lc={l.key:can.canonicalize(l.representation) for l in left}
    by=defaultdict(list)
    for l in left: by[l.qualifiers.get('target')].append(l)
    hit=0
    for r in right:
        rc=can.canonicalize(r.representation)
        truths=[l for l in by[r.qualifiers.get('target')] if l.truth_key==r.truth_key]
        ok=False
        for l in truths:
            cc=lc[l.key]
            if (rc.raw and cc.raw==rc.raw) or (rc.inchikey and cc.inchikey==rc.inchikey):
                ok=True; break
            if can.tanimoto(cc,rc)>=threshold:
                ok=True; break
        hit += int(ok)
    return hit/len(right) if right else 0.0


def _resolved_keys(left, right):
    """v2: label-free exact preflight (no oracle, no truth label)."""
    from txagentrag.join.canonicalize import MoleculeCanonicalizer
    can = MoleculeCanonicalizer(); keys = set()
    for l in left:
        c = can.canonicalize(l.representation); t = l.qualifiers.get('target')
        keys.update({(t, 'raw', l.representation), (t, 'ik', c.inchikey), (t, 'can', c.canonical_smiles)})
    out = set()
    for r in right:
        c = can.canonicalize(r.representation); t = r.qualifiers.get('target')
        if (t, 'raw', r.representation) in keys or (c.inchikey and (t, 'ik', c.inchikey) in keys) or (c.canonical_smiles and (t, 'can', c.canonical_smiles) in keys):
            out.add(r.key)
    return out


def run(left, cal, exe, seed, scope='residual', procedure='fixed_sequence'):
    c=JoinContract(connectivity_tier="off",  # v2 D4: isolate the approximate path on the stereo-loss benchmark
        target_recall=.95,confidence=.95,sample_size=len(cal),thresholds=TH,
                   uncertain_margin=.025,max_oracle_candidates=3,random_seed=seed,
                   calibration_scope=scope,bound_procedure=procedure)
    engine=AHRJoinEngine(c)
    resolved=_resolved_keys(left,exe)
    diag=engine.diagnose_shift(left,cal,exe,ks_threshold=.15,pvalue_threshold=.05)
    res=engine.join(left,exe,oracle=lambda l,r:l.truth_key==r.truth_key,calibration_right=cal)
    tr=res.trace
    return {
        'calibration_rows':len(cal),'evaluation_rows':len(exe),
        'selected_threshold':tr.selected_threshold,'contract_met':tr.contract_met,
        'calibration_lower_bound':tr.policy_steps[-1].recall_lower_bound if tr.policy_steps else 1.0,
        'observed_candidate_coverage':candidate_coverage(left,exe,tr.selected_threshold),
        'observed_residual_candidate_coverage':candidate_coverage(left,[r for r in exe if r.key not in resolved],tr.selected_threshold),
        'calibration_scope':scope,'bound_procedure':procedure,
        'final_join':match_metrics(res.mapping(),left,exe),
        'decision':decision_metrics(res.mapping(),left,exe),
        'total_oracle_calls':tr.total_oracle_calls,
        'shift_diagnostic':{**diag.__dict__, 'recommended_action': diag.recommended_action},
    }


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--seed',type=int,default=17); args=ap.parse_args()
    df=load_benchmark(args.data,top_targets=20,per_target=50,seed=args.seed)
    left,right,_=build_records(df,args.seed)
    groups=defaultdict(list)
    for r in right: groups[r.qualifiers['target']].append(r)
    difficulty=[]
    for t,items in groups.items():
        stereo=sum(x.payload.get('mode')=='stereo_stripped' for x in items)/len(items)
        difficulty.append((stereo,t))
    difficulty.sort()
    low=[t for _,t in difficulty[:8]]; high=[t for _,t in difficulty[-8:]]
    shifted_cal=[r for t in low for r in groups[t]]
    shifted_eval=[r for t in high for r in groups[t]]
    shifted=run(left,shifted_cal,shifted_eval,args.seed)
    # v20 comparator: exact-resolved calibration queries counted as successes, Bonferroni bound
    shifted_v20=run(left,shifted_cal,shifted_eval,args.seed,scope='mixture',procedure='bonferroni')

    rng=random.Random(args.seed+700)
    recal=[]; eval2=[]
    for t in high:
        items=list(groups[t]); rng.shuffle(items); recal.extend(items[:15]); eval2.extend(items[15:])
    recalibrated=run(left,recal,eval2,args.seed)
    payload={
        'seed':args.seed,'difficulty_metric':'fraction_stereo_stripped_aliases',
        'low_difficulty_targets':low,'high_difficulty_targets':high,
        'target_difficulty':[{"target":t,"stereo_fraction":f} for f,t in difficulty],
        'cross_target_shift':shifted,'cross_target_shift_v20_mixture':shifted_v20,'after_target_local_recalibration':recalibrated,
        'interpretation':'Candidate-coverage certification requires exchangeability. The label-free KS diagnostic is a warning, not a new guarantee.'
    }
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(payload,indent=2),encoding='utf-8'); print(json.dumps(payload,indent=2))
if __name__=='__main__': main()
