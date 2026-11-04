from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from txagentrag.join import (
    AHRJoinEngine,
    JoinContract,
    JoinRecord,
    LinearPhysicalCostModel,
    MoleculeCanonicalizer,
    PlanObservation,
    estimate_qualifier_reliability,
    precommit_block_sample_plan,
    required_all_success_sample_size,
    required_sample_size_for_expected_rate,
    semantic_join_baseline_registry,
    simultaneous_lower_bound,
)
from txagentrag.join.metrics import evaluate_match_safety
from txagentrag.join.portability import portability_report
from txagentrag.join.shift import (
    diagnose_feature_shift,
    diagnose_proxy_shift,
    diagnose_split_conformal_shift,
    proxy_feature_rows,
)

try:
    from run_v5_review_suite import BINDINGDB_EXCERPT, randomized_smiles, many_to_many_stress
    from run_v6_review_suite import crossref_records
except Exception:
    from experiments.run_v5_review_suite import BINDINGDB_EXCERPT, randomized_smiles, many_to_many_stress
    from experiments.run_v6_review_suite import crossref_records


def bound_method_and_sample_size_study() -> dict:
    rows=[]
    for n, rate in ((80,.975),(160,.975),(320,.975)):
        s=int(rate*n)
        row={'n':n,'successes':s,'empirical':s/n,'family_size':11}
        for method in ('clopper_pearson','wilson','jeffreys'):
            row[method]=simultaneous_lower_bound(s,n,confidence=.95,family_size=11,method=method)
        rows.append(row)
    sample=[]
    for rmin in (.80,.90,.95,.98):
        sample.append({
            'Rmin':rmin,
            'ideal_all_success_n_T11':required_all_success_sample_size(rmin,confidence=.95,family_size=11),
            'anticipated_99pct_n_T11':required_sample_size_for_expected_rate(rmin,.99,confidence=.95,family_size=11,max_n=10000),
        })
    block_sizes={'EGFR':500,'ABL1':210,'SRC':160,'MAPK1':90,'JAK2':60,'rare':20}
    ambiguity={'EGFR':.12,'ABL1':.18,'SRC':.34,'MAPK1':.55,'JAK2':.72,'rare':.88}
    plan=precommit_block_sample_plan(block_sizes,ambiguity,total_budget=180,min_per_nonempty_block=5,ambiguity_weight=2.5)
    return {
        'default_certificate':'Bonferroni + exact one-sided Clopper-Pearson over a fixed threshold family',
        'diagnostic_comparators':['Bonferroni-Wilson','Bonferroni-Jeffreys'],
        'rows':rows,
        'sample_size_guidance':sample,
        'label_free_precommitted_block_plan':[asdict(x) for x in plan],
        'claim_boundary':'Wilson/Jeffreys are sensitivity comparators only; v7 does not relabel them as the exact finite-sample certificate. Adaptive block allocation uses no oracle labels and the headline certificate remains pooled unless blockwise multiplicity is separately corrected.',
    }


def qualifier_reliability_transition(seed: int=17) -> dict:
    rng=random.Random(seed)
    rows=[]
    for noise in (0.0,.05,.10,.20,.35):
        trusted=[]
        for i in range(120):
            l={'assay':'binding','target':f'T{i%12}'}
            r={'assay':'functional' if rng.random()<noise else 'binding','target':f'T{i%12}'}
            trusted.append((l,r))
        est=estimate_qualifier_reliability(trusted,('assay',),confidence=.95,min_hard_reliability=.8)['assay']
        for tau in (.70,.80,.90):
            left=[]; right=[]
            # 100 true identities; qualifier corruption causes recall loss when assay stays hard.
            for i in range(100):
                smi=BINDINGDB_EXCERPT[i%len(BINDINGDB_EXCERPT)]
                left.append(JoinRecord(f'L{i}',smi,{'target':f'P{i}','assay':'binding'},truth_key=f'A{i}'))
                assay='functional' if (i % max(1,int(round(1/max(noise,.01)))))==0 and noise>0 else 'binding'
                right.append(JoinRecord(f'R{i}',randomized_smiles(smi,100+i),{'target':f'P{i}','assay':assay},truth_key=f'A{i}'))
            # 20 absent identities: softening an unreliable assay can expose approximate false merges.
            for j in range(20):
                base='CCO' if j%2==0 else 'CCN'
                left.append(JoinRecord(f'NL{j}',base,{'target':f'N{j}','assay':'binding'},truth_key=f'LEFTNEG{j}'))
                right.append(JoinRecord(f'NR{j}','CCCO' if j%2==0 else 'CCCN',{'target':f'N{j}','assay':'functional'},truth_key=f'ABSENT{j}'))
            rho=float(est.lower_bound or 0.0)
            c=JoinContract(
                thresholds=(.0,),sample_size=0,qualifier_keys=('target','assay'),
                soft_qualifier_blocking=True,qualifier_reliability=(('assay',rho),),
                min_hard_reliability=tau,fingerprint_weight=1.0,qualifier_weight=0.0,
            )
            res=AHRJoinEngine(c).join(left,right,calibrate=False)
            met=evaluate_match_safety(res,left,right).as_dict()
            rows.append({
                'trusted_noise':noise,'tau_H':tau,
                'rho_empirical':est.empirical_agreement,'rho_lcb':est.lower_bound,
                'hard_eligible':rho>=tau,
                'precision':met['precision'],'recall':met['recall'],
                'false_discovery_rate':met['false_discovery_rate'],
                'unmatched':res.trace.unmatched,
            })
    return {
        'rows':rows,
        'rule':'Estimate rho_q on trusted same-identity cross-source pairs; hard-block a contradiction only when a simultaneous one-sided CP lower bound for agreement clears tau_H.',
        'scope':'Controlled corruption stress. It demonstrates the recall/false-merge trade-off but is not a real assay-protocol reliability estimate.',
    }


def _run_crossref_imbalance(negative_variants: int, verify_all: bool) -> dict:
    left,right,_=crossref_records(variants_per_positive=4,negative_variants=negative_variants)
    c=JoinContract(
        thresholds=(.65,),sample_size=0,uncertain_margin=.05,max_oracle_candidates=10,
        verify_all_approximate=verify_all,qualifier_keys=('target',),
        fingerprint_weight=1.0,qualifier_weight=0.0,
    )
    oracle=lambda l,r: bool(l.truth_key and r.truth_key and l.truth_key==r.truth_key)
    res=AHRJoinEngine(c).join(left,right,oracle=oracle,calibrate=False)
    met=evaluate_match_safety(res,left,right).as_dict()
    return {
        'negative_variants_per_public_negative':negative_variants,
        'right_queries':len(right),
        'verify_all':verify_all,
        'positive_fraction':40/len(right),
        'precision':met['precision'],'recall':met['recall'],'fdr':met['false_discovery_rate'],
        'execution_oracle_calls':res.trace.execution_oracle_calls,
        'approximate_queries':res.trace.approximate_queries,
        'singleton_approximate_queries':res.trace.singleton_approximate_queries,
        'verify_all_trigger_queries':res.trace.verify_all_trigger_queries,
        'oracle_rejected_queries':res.trace.oracle_rejected_queries,
        'oracle_calls_per_query':res.trace.execution_oracle_calls/max(1,len(right)),
    }


def verify_all_budget_profile() -> dict:
    rows=[]
    for neg in (2,5,15,40):
        rows.append(_run_crossref_imbalance(neg,False))
        rows.append(_run_crossref_imbalance(neg,True))
    return {
        'rows':rows,
        'scope':'Public PubChem cross-reference identities plus locally controlled representation variants and replicated public hard negatives. Class imbalance is a stress parameter, not a prevalence estimate for production drug integration.',
    }


def ambiguity_shift_study(reps: int=12, n: int=160, seed: int=17) -> dict:
    """A shift that keeps max proxy score at 1 but changes the top-2 ambiguity margin."""
    rng=random.Random(seed)
    unique=['CCO','CCN','CCC','CCCl','CCBr','CC(=O)O','CC(C)O','CC(C)N','c1ccccc1','Cc1ccccc1']
    dup=['C1CCCCC1','O=C(O)c1ccccc1','N#Cc1ccccc1','CCOC(=O)c1ccccc1']
    left=[]
    for i,s in enumerate(unique): left.append(JoinRecord(f'U{i}',s,{'target':'T'}))
    for i,s in enumerate(dup):
        left.append(JoinRecord(f'D{i}a',s,{'target':'T'})); left.append(JoinRecord(f'D{i}b',s,{'target':'T'}))
    rows=[]
    for frac in (0.0,.10,.20,.35,.50):
        gw=fw=cw=0
        gstats=[]; fstats=[]; cstats=[]
        for rep in range(reps):
            cal=[]; exe=[]
            for i in range(n):
                us=unique[(i+rep)%len(unique)]
                cal.append(JoinRecord(f'C{rep}:{i}',randomized_smiles(us,1000+rep+i),{'target':'T'}))
                if rng.random()<frac:
                    es=dup[(i+rep)%len(dup)]
                else:
                    es=unique[(i+rep+3)%len(unique)]
                exe.append(JoinRecord(f'E{rep}:{i}',randomized_smiles(es,2000+rep+i),{'target':'T'}))
            g=diagnose_proxy_shift(left,cal,exe,ks_threshold=.10,pvalue_threshold=.05)
            f=diagnose_feature_shift(left,cal,exe,alpha=.05,min_ks=.10)
            c=diagnose_split_conformal_shift(left,cal,exe,pvalue_threshold=.05,min_ks=.10)
            gw += int(g.warning); fw += int(f.warning); cw += int(c.warning)
            gstats.append(g.ks_stat)
            fstats.append(max((x.ks_stat for x in f.stats if x.feature=='top_margin'),default=0.0))
            cstats.append(c.ks_stat)
        rows.append({
            'ambiguity_shift_fraction':frac,
            'global_top_score_warning_rate':gw/reps,
            'feature_warning_rate':fw/reps,
            'split_conformal_warning_rate':cw/reps,
            'mean_top_score_KS':mean(gstats),
            'mean_top_margin_KS':mean(fstats),
            'mean_conformal_KS':mean(cstats),
        })
    return {
        'rows':rows,
        'design':'Execution substitutes duplicate-candidate exact identities while keeping max fingerprint score at 1; the failure mode is invisible to a max-score-only monitor but changes ambiguity margin.',
        'claim_boundary':'All three are label-free warnings. Feature and split-conformal diagnostics broaden observable sensitivity but do not make absence of a warning an exchangeability certificate or anytime-valid coverage guarantee.',
    }


def many_to_many_and_retrieval_policy() -> dict:
    rows=many_to_many_stress(n_queries=40,dup=6)
    return {
        'engine_rows':rows,
        'policy':[
            'Km=1 unless the workflow expects legitimate multiple source correspondences.',
            'Exact-identity fan-out may materialize multiple qualifier-compatible evidence rows.',
            'Approximate fan-out is emitted only after oracle verification when require_verified_approximate_many_to_many=True.',
            'HyperRelationalContextRetriever caps repeated sameAs facts per join_right_record (default 2) before top-n retrieval to prevent one source record from monopolizing context.',
        ],
    }


def canonicalization_portability(seed: int=17) -> dict:
    c=MoleculeCanonicalizer()
    rows=[]
    for i,s in enumerate(BINDINGDB_EXCERPT):
        base=c.canonicalize(s)
        agree=0; valid=0
        for j in range(12):
            v=randomized_smiles(s,seed+i*31+j)
            x=c.canonicalize(v)
            if base.inchikey and x.inchikey:
                valid+=1; agree += int(base.inchikey==x.inchikey)
        rows.append({'index':i,'randomized_variants':valid,'rdkit_inchikey_agreement':agree/max(1,valid)})
    port=portability_report(BINDINGDB_EXCERPT[:6])
    return {
        'rdkit_random_smiles_rows':rows,
        'rdkit_mean_inchikey_agreement':mean(x['rdkit_inchikey_agreement'] for x in rows),
        'rdkit_version':__import__('rdkit').__version__,
        'openbabel':port,
        'claim_boundary':'Within-toolkit randomized-SMILES invariance is measured. Cross-toolkit RDKit/OpenBabel parity is reported only when the OpenBabel executable is actually installed.',
    }


def physical_cost_model_profile() -> dict:
    c=MoleculeCanonicalizer(); base=[c.canonicalize(s) for s in BINDINGDB_EXCERPT]; q=base[0]
    sizes=(800,1600,3200,6400,12800,25600)
    obs_scalar=[]; obs_bulk=[]; rows=[]
    for n in sizes:
        xs=(base*((n+len(base)-1)//len(base)))[:n]
        # Use best of two identical runs to reduce scheduler noise without hiding the measurements.
        scalar_times=[]; bulk_times=[]
        for _ in range(2):
            t=time.perf_counter(); scalar=[c.tanimoto(x,q) for x in xs]; scalar_times.append(time.perf_counter()-t)
            t=time.perf_counter(); bulk=c.bulk_tanimoto(xs,q); bulk_times.append(time.perf_counter()-t)
        ts=min(scalar_times); tb=min(bulk_times)
        assert max(abs(a-b) for a,b in zip(scalar,bulk)) < 1e-12
        obs_scalar.append(PlanObservation(n,0,1,ts,'scalar'))
        obs_bulk.append(PlanObservation(n,0,1,tb,'rdkit_bulk'))
        rows.append({'pairs':n,'scalar_s':ts,'bulk_s':tb,'speedup':ts/max(tb,1e-12)})
    ms=LinearPhysicalCostModel().fit(obs_scalar)
    mb=LinearPhysicalCostModel().fit(obs_bulk)
    held=20000
    ps=ms.predict(scored_pairs=held,queries=1).elapsed_s
    pb=mb.predict(scored_pairs=held,queries=1).elapsed_s
    return {
        'rows':rows,
        'scalar_r2':ms.r2(obs_scalar),'bulk_r2':mb.r2(obs_bulk),
        'heldout_pairs':held,'predicted_scalar_s':ps,'predicted_bulk_s':pb,
        'predicted_plan':'rdkit_bulk' if pb<ps else 'scalar',
        'mean_measured_speedup':mean(x['speedup'] for x in rows),
        'claim_boundary':'This is a local micro-cost model over the existing RDKit bulk kernel, not a production DBMS implementation or a workload-general learned optimizer.',
    }


def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=Path('../results/v7_review_suite.json'))
    a=ap.parse_args()
    payload={
        'version':'v7',
        'bound_and_sample_size':bound_method_and_sample_size_study(),
        'qualifier_reliability_transition':qualifier_reliability_transition(),
        'verify_all_budget_profile':verify_all_budget_profile(),
        'ambiguity_shift_study':ambiguity_shift_study(),
        'many_to_many_policy':many_to_many_and_retrieval_policy(),
        'canonicalization_portability':canonicalization_portability(),
        'physical_cost_model':physical_cost_model_profile(),
        'official_baseline_registry':semantic_join_baseline_registry(),
    }
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(json.dumps(payload,indent=2))


if __name__=='__main__':
    main()
