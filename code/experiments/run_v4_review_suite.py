from __future__ import annotations
import json, random
from pathlib import Path
from txagentrag.join import *
from txagentrag.join.canonicalize import CanonicalizationPolicy
from txagentrag.join.shift import diagnose_proxy_shift, diagnose_conditional_proxy_shift

MOLECULES = [
 ('ethanol','CCO'),('ethylamine','CCN'),('acetic','CC(=O)O'),('benzene','c1ccccc1'),
 ('toluene','Cc1ccccc1'),('phenol','Oc1ccccc1'),('aniline','Nc1ccccc1'),
 ('caffeine','Cn1c(=O)c2c(ncn2C)n(C)c1=O'),('aspirin','CC(=O)Oc1ccccc1C(=O)O'),
 ('ibuprofen','CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O'),('lactic','C[C@H](O)C(=O)O'),
 ('pyridinol','Oc1ccccn1')]

def proxy_family_benchmark():
    out={}
    for fam in ('morgan','maccs','rdkit'):
        c=MoleculeCanonicalizer(fingerprint_family=fam)
        rows=[]
        for name,s in MOLECULES:
            mol=c.canonicalize(s)
            # query is a canonical equivalent spelling produced by RDKit
            q=mol.canonical_smiles or s
            qc=c.canonicalize(q)
            sims=sorted([(c.tanimoto(c.canonicalize(s2),qc),n2) for n2,s2 in MOLECULES], reverse=True)
            rank=1+next(i for i,(_,n2) in enumerate(sims) if n2==name)
            rows.append(rank)
        out[fam]={'top1':sum(r==1 for r in rows)/len(rows),'mean_rank':sum(rows)/len(rows)}
    return out

def chemistry_edge_suite():
    cases=[]
    policies={
      'default':CanonicalizationPolicy(),
      'neutralized':CanonicalizationPolicy(neutralize=True),
      'tautomer':CanonicalizationPolicy(canonicalize_tautomer=True),
      'nostereo':CanonicalizationPolicy(preserve_stereo=False),
      'reject_mixture':CanonicalizationPolicy(fragment_policy='reject_multifragment'),
    }
    pairs=[
      ('salt','CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O','[Na+].CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)[O-]'),
      ('tautomer','Oc1ccccn1','O=c1cccc[nH]1'),
      ('stereo_enantiomer','C[C@H](O)C(=O)O','C[C@@H](O)C(=O)O'),
      ('mixture','CCO','CCO.O'),
    ]
    for pname,p in policies.items():
        c=MoleculeCanonicalizer(policy=p)
        row={'policy':pname}
        for typ,a,b in pairs:
            ca,cb=c.canonicalize(a),c.canonicalize(b)
            row[typ]={'exact': bool(ca.inchikey and ca.inchikey==cb.inchikey),'sim':c.tanimoto(ca,cb),'warn_a':ca.warning,'warn_b':cb.warning}
        cases.append(row)
    return cases

def qualifier_noise_suite(seed=17):
    rng=random.Random(seed); truth=[]
    for noise in (0.0,.1,.25,.4):
        correct=0; hard_reject=0; total=200
        for i in range(total):
            base={'target':f'T{i%20}','measurement':'Kd','organism':'human','assay':'binding'}
            other=dict(base)
            if rng.random()<noise: other[rng.choice(['measurement','organism','assay'])]='conflict'
            nq1=normalize_qualifiers(base); nq2=normalize_qualifiers(other)
            from txagentrag.join.qualifier import hard_qualifier_compatible
            ok=hard_qualifier_compatible(nq1,nq2,('target','measurement','organism','assay'))
            if ok: correct+=1
            else: hard_reject+=1
        truth.append({'noise':noise,'compatible_fraction':correct/total,'hard_reject_fraction':hard_reject/total})
    return truth

def many_to_many_suite():
    left=[JoinRecord('L1','CCO',{'target':'T','assay':'binding'},truth_key='A'),JoinRecord('L2','OCC',{'target':'T','assay':'binding'},truth_key='A'),JoinRecord('L3','CCN',{'target':'T','assay':'binding'},truth_key='B')]
    right=[JoinRecord('R','C(C)O',{'target':'T','assay':'binding'},truth_key='A')]
    c=JoinContract(thresholds=(.4,),sample_size=0,max_matches_per_query=2,max_oracle_candidates=3,uncertain_margin=1.0)
    res=AHRJoinEngine(c).join(left,right,oracle=lambda l,r:l.truth_key==r.truth_key,calibrate=False)
    return {'multimap':res.multimap(),'single_map':res.mapping(),'oracle_calls':res.trace.execution_oracle_calls}

def optimizer_surface_suite():
    left=[JoinRecord(f'L{i}',s,{'target':'T'}) for i,(_,s) in enumerate(MOLECULES)]
    right=[JoinRecord(f'R{i}',MoleculeCanonicalizer().canonicalize(s).canonical_smiles or s,{'target':'T'}) for i,(_,s) in enumerate(MOLECULES)]
    res=AHRJoinEngine().join(left,right,calibrate=False)
    return optimizer_stats(res.trace).as_dict()


def conditional_shift_suite():
    # Synthetic diagnostic-only blocks: T0 stays in-distribution; T1 changes proxy geometry.
    base=['CCO','CCN','CCC','CCCl','CCBr','CC(=O)O','CC(C)O','CC(C)N','c1ccccc1','Cc1ccccc1']
    left=[]; cal=[]; exe=[]
    for t in ('T0','T1'):
        for i,sm in enumerate(base):
            left.append(JoinRecord(f'L:{t}:{i}',sm,{'target':t}))
            cal.append(JoinRecord(f'C:{t}:{i}',sm,{'target':t}))
            esm = sm if t=='T0' else ('C1CCCCC1' if i%2==0 else 'O=C(O)c1ccccc1')
            exe.append(JoinRecord(f'E:{t}:{i}',esm,{'target':t}))
    global_d=diagnose_proxy_shift(left,cal,exe,ks_threshold=.20,pvalue_threshold=.05)
    cond=diagnose_conditional_proxy_shift(left,cal,exe,min_block_n=5,ks_threshold=.20,pvalue_threshold=.05)
    return {'global':global_d.__dict__,'conditional':cond.__dict__}

def decision_bridge_suite():
    return {'p90':expected_recall_at_k_bound(.90).__dict__,'p95':expected_recall_at_k_bound(.95).__dict__,'p98':expected_recall_at_k_bound(.98).__dict__}

def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,default=Path('results/v4_review_suite.json')); a=ap.parse_args()
    payload={'proxy_families':proxy_family_benchmark(),'chemistry_edges':chemistry_edge_suite(),'qualifier_noise':qualifier_noise_suite(),'many_to_many':many_to_many_suite(),'optimizer_surface':optimizer_surface_suite(),'decision_bridge':decision_bridge_suite(),'conditional_shift':conditional_shift_suite()}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(payload,indent=2),encoding='utf-8'); print(json.dumps(payload,indent=2))
if __name__=='__main__': main()
