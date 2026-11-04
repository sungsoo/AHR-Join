from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
from statistics import mean

from txagentrag.join import (
    AHRJoinEngine, JoinContract, JoinRecord, MoleculeCanonicalizer,
    SparseSignatureBlocker, DenseDescriptorBlocker, DenseNgramBlocker, evaluate_blocker,
)
from txagentrag.join.canonicalize import CanonicalizationPolicy
from txagentrag.join.shift import diagnose_proxy_shift, diagnose_conditional_proxy_shift

# Public BindingDB_Kd excerpt: SMILES below are transcribed from the public MINDG/TDC mirror
# (AGI-FBHC/MINDG, doc/dataset/BindingDB_Kd.csv) and used only for a reduced blocker stress test.
BINDINGDB_EXCERPT = [
    'Cc1ccc(CNS(=O)(=O)c2ccc(S(N)(=O)=O)s2)cc1',
    'COc1ccc(CNS(=O)(=O)c2ccc(S(N)(=O)=O)s2)cc1',
    'NS(=O)(=O)c1ccc(S(=O)(=O)NCc2cccs2)s1',
    'NS(=O)(=O)c1cc2c(s1)S(=O)(=O)N(Cc1cccs1)CC2O',
    'COc1ccc(N2CC(O)c3cc(S(N)(=O)=O)sc3S2(=O)=O)cc1',
    'CCN[C@H]1CN(CCOC)S(=O)(=O)c2sc(S(N)(=O)=O)cc21',
    'CCN[C@H]1CN(CCCOC)S(=O)(=O)c2sc(S(N)(=O)=O)cc21',
    'COc1cccc(N2CCc3cc(S(N)(=O)=O)sc3S2(=O)=O)c1',
    'CN[C@H]1CN(c2cccc(OC)c2)S(=O)(=O)c2sc(S(N)(=O)=O)cc21',
    'CN[C@@H]1CN(c2cccc(OC)c2)S(=O)(=O)c2sc(S(N)(=O)=O)cc21',
    'COc1cccc(N2C=Cc3cc(S(N)(=O)=O)sc3S2(=O)=O)c1',
]

CROSS_SOURCE = [
    # Publicly cross-referenced ChEMBL <-> DrugBank identities.
    ('CHEMBL25','DB00945','aspirin','CC(=O)Oc1ccccc1C(=O)O','CC(=O)Oc1ccccc1C(O)=O'),
    ('CHEMBL112','DB00316','acetaminophen','CC(=O)NC1=CC=C(C=C1)O','CC(=O)Nc1ccc(O)cc1'),
    ('CHEMBL521','DB01050','ibuprofen','CC(C)Cc1ccc(cc1)C(C)C(=O)O','[Na+].CC(C)Cc1ccc(cc1)C(C)C(=O)[O-]'),
    ('CHEMBL113','DB00201','caffeine','Cn1c(=O)c2c(ncn2C)n(C)c1=O','Cn1c(=O)c2c(ncn2C)n(C)c1=O'),
    ('CHEMBL12','DB00829','diazepam','CN1c2ccc(Cl)cc2C(=NCC1=O)c1ccccc1','O=C1CN=C(c2ccccc2)c2cc(Cl)ccc2N1C'),
]

def randomized_smiles(s: str, seed: int) -> str:
    from rdkit import Chem
    m=Chem.MolFromSmiles(s)
    if m is None:return s
    # v2: seeded atom renumbering from the experiment seed (platform independent; v1 used RDKit's doRandom RNG).
    import random as _random
    from txagentrag.join.workload import seeded_random_smiles
    return seeded_random_smiles(m, _random.Random(seed))


def blocker_suite():
    left=[]; right=[]
    # Replicate the public excerpt across target blocks to make blocking selectivity observable.
    for t in range(6):
        for i,s in enumerate(BINDINGDB_EXCERPT):
            truth=f'{t}:{i}'
            left.append(JoinRecord(f'L:{truth}',s,{'target':f'T{t}'},truth_key=truth))
            right.append(JoinRecord(f'R:{truth}',randomized_smiles(s,17+t+i),{'target':f'T{t}'},truth_key=truth))
    methods=[
        SparseSignatureBlocker(ngram=3,min_shared=2,include_target=True),
        DenseDescriptorBlocker(include_target=True),
        DenseNgramBlocker(n_components=32,include_target=True),
    ]
    out={}
    for b in methods:
        m=evaluate_blocker(b,left,right,top_k=5)
        out[m.name]=m.__dict__
    # Molecular fingerprint global top-k baseline.
    c=MoleculeCanonicalizer(); lc=[c.canonicalize(x.representation) for x in left]
    tp=0; emitted=0
    for q in right:
        qc=c.canonicalize(q.representation)
        idx=[i for i,x in enumerate(left) if x.qualifiers.get('target')==q.qualifiers.get('target')]
        sims=c.bulk_tanimoto([lc[i] for i in idx],qc)
        best=[idx[j] for j in sorted(range(len(idx)),key=lambda j:(-sims[j],left[idx[j]].key))[:5]]
        emitted += len(best); tp += any(left[i].truth_key==q.truth_key for i in best)
    logical=len(left)*len(right)
    out['MorganTop5TargetBlock']={'name':'MorganTop5TargetBlock','recall':tp/len(right),'precision':tp/emitted,'reduction_ratio':1-emitted/logical,'mean_candidates':emitted/len(right),'pairs_emitted':emitted,'queries':len(right)}
    return out


def shift_error_rates(reps=80, n=40, seed=17):
    rng=random.Random(seed)
    base=['CCO','CCN','CCC','CCCl','CCBr','CC(=O)O','CC(C)O','CC(C)N','c1ccccc1','Cc1ccccc1']
    alt=['C1CCCCC1','O=C(O)c1ccccc1','N#Cc1ccccc1','CCOC(=O)c1ccccc1']
    left=[]
    for i,s in enumerate(base): left.append(JoinRecord(f'L{i}',s,{'target':'T'}))
    rates=[]
    for frac in (0.0,.10,.20,.35,.50):
        warns=0; cond_warns=0
        for r in range(reps):
            cal=[]; exe=[]
            for i in range(n):
                s=base[i%len(base)]
                cal.append(JoinRecord(f'C{r}:{i}',randomized_smiles(s,i+r),{'target':f'T{i%2}'}))
                shifted=rng.random()<frac
                es=(rng.choice(alt) if shifted else randomized_smiles(s,i+r+31))
                exe.append(JoinRecord(f'E{r}:{i}',es,{'target':f'T{i%2}'}))
            # duplicate left into blocks for conditional detector
            L=[]
            for t in ('T0','T1'):
                for i,s in enumerate(base):L.append(JoinRecord(f'{t}:L{i}',s,{'target':t}))
            d=diagnose_proxy_shift(L,cal,exe,ks_threshold=.20,pvalue_threshold=.05)
            cd=diagnose_conditional_proxy_shift(L,cal,exe,min_block_n=10,ks_threshold=.25,pvalue_threshold=.05)
            warns += int(d.warning); cond_warns += int(cd.warning)
        rates.append({'shift_fraction':frac,'global_warning_rate':warns/reps,'conditional_warning_rate':cond_warns/reps})
    return rates


def many_to_many_stress(n_queries=40, dup=6):
    bases=['CCO','CCN','CCC','CCCl','CCBr','CC(=O)O','CC(C)O','CC(C)N']
    left=[]; right=[]
    for i in range(n_queries):
        truth=f'A{i}'; s=bases[i%len(bases)]
        for d in range(dup): left.append(JoinRecord(f'L{i}:{d}',randomized_smiles(s,100+i+d),{'target':f'T{i%5}'},truth_key=truth))
        right.append(JoinRecord(f'R{i}',randomized_smiles(s,300+i),{'target':f'T{i%5}'},truth_key=truth))
    out=[]
    oracle=lambda l,r:l.truth_key==r.truth_key
    total_truth=n_queries*dup
    for km in (1,2,4,6):
        c=JoinContract(thresholds=(.0,),sample_size=0,max_matches_per_query=km,max_oracle_candidates=max(dup*4, km),uncertain_margin=2.0)
        res=AHRJoinEngine(c).join(left,right,oracle=oracle,calibrate=False)
        found=sum(len(v) for v in res.multimap().values())
        out.append({'K_m':km,'correspondence_recall':found/total_truth,'matches':found,'oracle_calls':res.trace.execution_oracle_calls,'mean_matches_per_query':found/n_queries})
    return out


def qualifier_noise_soft(seed=17,n=240):
    rng=random.Random(seed); base=['CCO','CCN','CCC','CCCl','CCBr','CC(=O)O']
    out=[]
    for noise in (0.0,.10,.25,.40,.60):
        left=[]; right=[]
        for i in range(n):
            s=base[i%len(base)]; truth=f'A{i}'
            left.append(JoinRecord(f'L{i}',s,{'target':f'T{i}','assay':'binding'},truth_key=truth))
            assay='functional' if rng.random()<noise else 'binding'
            right.append(JoinRecord(f'R{i}',randomized_smiles(s,i+11),{'target':f'T{i}','assay':assay},truth_key=truth))
        hard=AHRJoinEngine(JoinContract(thresholds=(.0,),sample_size=0)).join(left,right,calibrate=False)
        soft=AHRJoinEngine(JoinContract(thresholds=(.0,),sample_size=0,soft_qualifier_blocking=True,qualifier_reliability=(('assay',.4),),min_hard_reliability=.8)).join(left,right,calibrate=False)
        hard_rec=sum(1 for r in right if hard.mapping().get(r.key)==f'L{r.key[1:]}')/n
        soft_rec=sum(1 for r in right if soft.mapping().get(r.key)==f'L{r.key[1:]}')/n
        out.append({'noise':noise,'hard_recall':hard_rec,'soft_recall':soft_rec,'hard_unmatched':hard.trace.unmatched,'soft_unmatched':soft.trace.unmatched})
    return out


def vectorized_profile(repeats=2500):
    c=MoleculeCanonicalizer(); mols=[c.canonicalize(s) for s in BINDINGDB_EXCERPT]
    candidates=(mols*repeats)[:25000]; q=mols[0]
    t=time.perf_counter(); scalar=[c.tanimoto(x,q) for x in candidates]; ts=time.perf_counter()-t
    t=time.perf_counter(); bulk=c.bulk_tanimoto(candidates,q); tb=time.perf_counter()-t
    assert len(scalar)==len(bulk) and max(abs(a-b) for a,b in zip(scalar,bulk))<1e-12
    return {'pairs':len(candidates),'scalar_s':ts,'bulk_s':tb,'speedup':ts/max(tb,1e-12),'max_abs_diff':max(abs(a-b) for a,b in zip(scalar,bulk))}


def cross_source_curated():
    default=MoleculeCanonicalizer(); neutral=MoleculeCanonicalizer(policy=CanonicalizationPolicy(neutralize=True))
    rows=[]
    for chembl,drugbank,name,left,right in CROSS_SOURCE:
        a,b=default.canonicalize(left),default.canonicalize(right)
        an,bn=neutral.canonicalize(left),neutral.canonicalize(right)
        rows.append({'name':name,'chembl':chembl,'drugbank':drugbank,'default_exact':bool(a.inchikey and a.inchikey==b.inchikey),'neutralized_exact':bool(an.inchikey and an.inchikey==bn.inchikey),'default_tanimoto':default.tanimoto(a,b)})
    return {'n':len(rows),'default_recall':mean(x['default_exact'] for x in rows),'neutralized_recall':mean(x['neutralized_exact'] for x in rows),'rows':rows,'scope':'public cross-reference IDs + locally normalized structures; not an independently curated activity-level ambiguous gold standard'}


def operator_api_box():
    return {
      'inputs':['left/right JoinRecord','JoinContract','optional oracle','optional calibration_right'],
      'outputs':['JoinResult.matches','JoinTrace','multimap','optimizer_stats'],
      'certifies':'candidate coverage under stated exchangeability and finite threshold family',
      'does_not_certify':['semantic precision','oracle correctness','scientific truth','decision quality without bridge assumptions'],
      'when_not_to_use':['no stable canonical identity or qualifier semantics','unobservable severe conditional shift','oracle is unreliable and unvalidated','hard qualifier metadata is known to be corrupted without reliability model']
    }


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,default=Path('../results/v5_review_suite.json')); a=ap.parse_args()
    payload={
      'blocking_baselines':blocker_suite(),
      'shift_error_rates':shift_error_rates(),
      'many_to_many':many_to_many_stress(),
      'qualifier_noise_soft':qualifier_noise_soft(),
      'vectorized_profile':vectorized_profile(),
      'curated_cross_source_smoke':cross_source_curated(),
      'operator_api':operator_api_box(),
    }
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(payload,indent=2),encoding='utf-8'); print(json.dumps(payload,indent=2))
if __name__=='__main__':main()
