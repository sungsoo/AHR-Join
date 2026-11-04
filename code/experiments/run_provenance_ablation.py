from __future__ import annotations
import argparse,json
from pathlib import Path
from run_bindingdb_ahr_join import load_benchmark, build_records, stratified_calibration_split
from txagentrag.join import AHRJoinEngine, JoinContract
from txagentrag.kg.hxbiokg import HxBioKG, HyperRelFact
from txagentrag.rag.hyperrel_retriever import HyperRelationalContextRetriever

TH=(.99,.95,.90,.85,.80,.70,.60,.50,.40,.30,.20)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,required=True); ap.add_argument('--output',type=Path,default=Path('results/final/provenance_seed17.json')); ap.add_argument('--seed',type=int,default=17); a=ap.parse_args()
    df=load_benchmark(a.data,top_targets=20,per_target=50,seed=a.seed); left,ra,_=build_records(df,a.seed); cal,ev=stratified_calibration_split(ra,10,a.seed,left=left,residual_total=150)  # v2
    c=JoinContract(connectivity_tier="off",  # v2 D4: isolate the approximate path on the stereo-loss benchmark
        target_recall=.95,confidence=.95,sample_size=len(cal),thresholds=TH,uncertain_margin=.025,max_oracle_candidates=3,random_seed=a.seed)
    res=AHRJoinEngine(c).join(left,ev,oracle=lambda l,r:l.truth_key==r.truth_key,calibration_right=cal)
    full=HxBioKG(); nop=HxBioKG()
    for m in res.matches:
        q={'source':'AHR-Join','join_method':m.method,'join_confidence':f'{m.score:.4f}'}
        full.add_fact(HyperRelFact(m.left_key,'sameAs',m.right_key,q))
        nop.add_fact(HyperRelFact(m.left_key,'sameAs',m.right_key,{'join_confidence':f'{m.score:.4f}'}))
    rf=HyperRelationalContextRetriever(full); rn=HyperRelationalContextRetriever(nop)
    anchors=sorted({m.left_key for m in res.matches})[:100]
    js=[]
    for x in anchors:
        af={(f.subject,f.relation,f.object) for f in rf.retrieve([x],k_hop=1,top_n=5).facts}
        an={(f.subject,f.relation,f.object) for f in rn.retrieve([x],k_hop=1,top_n=5).facts}
        js.append(len(af&an)/len(af|an) if af|an else 1.)
    out={'seed':a.seed,'facts':len(res.matches),'provenance_coverage_full':1.0 if res.matches else 0.0,'provenance_coverage_no_provenance':0.0,'mean_retrieved_fact_jaccard':sum(js)/len(js) if js else 1.0,'interpretation':'Provenance is deliberately an auditability field, not a matching feature; removing it should not improve or degrade tuple decisions in this benchmark.'}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
if __name__=='__main__':main()
