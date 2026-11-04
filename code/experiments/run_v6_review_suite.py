from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean

from txagentrag.join import (
    AHRJoinEngine,
    DenseNgramBlocker,
    FellegiSunterLinker,
    JoinContract,
    JoinRecord,
    MinHashLSHBlocker,
    MoleculeCanonicalizer,
    PPJoinStyleBlocker,
    SparseSignatureBlocker,
    evaluate_blocker,
    evaluate_candidate_blocker,
    evaluate_match_safety,
    optimizer_stats_detailed,
)
from txagentrag.join.canonicalize import CanonicalizationPolicy

try:
    from run_v5_review_suite import BINDINGDB_EXCERPT, randomized_smiles
except Exception:
    # Works when executed from repository root with PYTHONPATH=src:experiments.
    from experiments.run_v5_review_suite import BINDINGDB_EXCERPT, randomized_smiles


# Public cross-reference labels were manually frozen from PubChem pages on 2026-08-21.
# Each positive row is the same PubChem compound carrying both a ChEMBL and DrugBank ID.
# The right-side spelling variations are generated locally and are therefore a controlled
# representation stress, not raw source-depositor structures and not an activity-level gold set.
PUBLIC_CROSSREF = [
    dict(name='aspirin', cid=2244, chembl='CHEMBL25', drugbank='DB00945', smiles='CC(=O)Oc1ccccc1C(=O)O'),
    dict(name='acetaminophen', cid=1983, chembl='CHEMBL112', drugbank='DB00316', smiles='CC(=O)Nc1ccc(O)cc1'),
    dict(name='ibuprofen', cid=3672, chembl='CHEMBL521', drugbank='DB01050', smiles='CC(C)Cc1ccc(cc1)C(C)C(=O)O'),
    dict(name='caffeine', cid=2519, chembl='CHEMBL113', drugbank='DB00201', smiles='Cn1c(=O)c2c(ncn2C)n(C)c1=O'),
    dict(name='diazepam', cid=3016, chembl='CHEMBL12', drugbank='DB00829', smiles='CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21'),
    dict(name='naproxen', cid=156391, chembl='CHEMBL154', drugbank='DB00788', smiles='C[C@@H](c1ccc2cc(OC)ccc2c1)C(=O)O'),
    dict(name='warfarin', cid=54678486, chembl='CHEMBL1464', drugbank='DB00682', smiles='CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O'),
    dict(name='metformin', cid=4091, chembl='CHEMBL1431', drugbank='DB00331', smiles='CN(C)C(=N)N=C(N)N'),
    dict(name='amoxicillin', cid=33613, chembl='CHEMBL1082', drugbank='DB01060', smiles='CC1(C)S[C@@H]2[C@H](NC(=O)[C@@H](N)c3ccc(O)cc3)C(=O)N2[C@@H]1C(=O)O'),
    dict(name='diclofenac', cid=3033, chembl='CHEMBL139', drugbank='DB00586', smiles='O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl'),
]

# Public, intentionally nonmatching hard negatives.  R-warfarin is particularly useful because
# 2D connectivity is nearly identical to racemic warfarin while the public identifiers differ.
PUBLIC_NEGATIVES = [
    dict(name='R-warfarin', cid=54684598, chembl='CHEMBL251073', drugbank='DB08496', smiles='CC(=O)C[C@H](c1ccccc1)c1c(O)c2ccccc2oc1=O'),
    dict(name='phenformin', cid=8249, chembl='CHEMBL170988', drugbank='DB00914', smiles='N=C(N)N=C(N)NCCc1ccccc1'),
]


def load_json(path: Path):
    with path.open() as f:
        return json.load(f)


def headline_precision_audit(results_dir: Path, per_seed_dir: Path | None = None) -> dict:
    s = load_json(results_dir / 'final_multiseed_summary.json')
    ahr = s['methods']['AHR-Join']
    main_precision = float(ahr['precision']['mean'])
    main_recall = float(ahr['recall']['mean'])

    scale = load_json(results_dir / 'v3_scalability_seed17.json')
    rows = [r for r in scale['rows'] if r['benchmark_rows'] == 3545]
    big = next((r for r in rows if r.get('bulk_similarity')), rows[-1])
    n_true = int(big['evaluation_rows'])
    tp = int(round(float(big['recall']) * n_true))
    predicted = int(round(tp / float(big['precision']))) if big['precision'] else 0
    scale_fp = max(0, predicted - tp)
    fn = max(0, n_true - tp)
    logical = int(big['logical_pairs'])
    negatives = max(0, logical - n_true)
    pair_fpr = scale_fp / negatives if negatives else 0.0
    seed_rows=[]
    for seed in s['seeds']:
        # v1: v20 read per-seed files from the older v3_multiseed folder; reruns pass raw/multiseed.
        d=load_json((per_seed_dir or results_dir / 'v3_multiseed') / f'binding_{seed}.json')
        r=next(x for x in d['results'] if x['name']=='AHR-Join')
        fp=int(r['predicted']-r['correct']); negatives=int(r['total_possible_pairs']-d['evaluation_rows'])
        seed_rows.append({'seed':seed,'false_positives':fp,'pair_fpr':fp/negatives if negatives else 0.0})
    return {
        'main_bindingdb_5seed': {
            'precision_mean': main_precision,
            'false_discovery_rate_mean': 1.0 - main_precision,
            'recall_mean': main_recall,
            'f1_mean': float(ahr['f1']['mean']),
            'false_positives_mean': mean(x['false_positives'] for x in seed_rows),
            'pair_false_positive_rate_mean': mean(x['pair_fpr'] for x in seed_rows),
            'per_seed_safety': seed_rows,
            'note': 'precision/FDR/FPR are empirical benchmark metrics, not quantities certified by the candidate-coverage contract',
        },
        'scale_12m_logical_pairs': {
            'logical_pairs': logical,
            'evaluation_queries': n_true,
            'precision': float(big['precision']),
            'false_discovery_rate': 1.0 - float(big['precision']),
            'recall': float(big['recall']),
            'estimated_true_positives_from_exact_reported_fractions': tp,
            'estimated_false_positives_from_exact_reported_fractions': scale_fp,
            'estimated_false_negatives_from_exact_reported_fractions': fn,
            'pair_false_positive_rate': pair_fpr,
            'scored_pairs': int(big['scored_pairs']),
            'pair_evaluation_reduction': float(big['pair_evaluation_reduction']),
        },
    }


def crossref_records(*, variants_per_positive: int = 4, negative_variants: int = 5):
    left: list[JoinRecord] = []
    right: list[JoinRecord] = []
    cal: list[JoinRecord] = []
    for i, row in enumerate(PUBLIC_CROSSREF):
        truth = f"CID:{row['cid']}"
        left.append(JoinRecord(
            key=f"ChEMBL:{row['chembl']}", representation=row['smiles'],
            qualifiers={'target': 'CHEMICAL_IDENTITY', 'source': 'ChEMBL'},
            payload={'pubchem_cid': row['cid'], 'drugbank': row['drugbank'], 'name': row['name']},
            truth_key=truth,
        ))
        for j in range(variants_per_positive):
            rep = randomized_smiles(row['smiles'], 101 + 17*i + j)
            # Two realistic controlled source-format perturbations: salts for acids and one
            # deprotonated metformin spelling.  These do not change the public positive label.
            if row['name'] == 'ibuprofen' and j == variants_per_positive - 1:
                rep = '[Na+].CC(C)Cc1ccc(cc1)C(C)C(=O)[O-]'
            elif row['name'] == 'diclofenac' and j == variants_per_positive - 1:
                rep = '[Na+].[O-]C(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl'
            elif row['name'] == 'metformin' and j == variants_per_positive - 1:
                rep = 'CN(C)C(=[NH2+])N=C(N)N'
            rr = JoinRecord(
                key=f"DrugBank:{row['drugbank']}:v{j}", representation=rep,
                qualifiers={'target': 'CHEMICAL_IDENTITY', 'source': 'DrugBank'},
                payload={'pubchem_cid': row['cid'], 'chembl': row['chembl'], 'name': row['name'], 'controlled_variant': j},
                truth_key=truth,
            )
            right.append(rr)
            if j < 2:
                cal.append(rr)
    for i, row in enumerate(PUBLIC_NEGATIVES):
        truth = f"NEG-CID:{row['cid']}"  # intentionally absent on the left
        for j in range(negative_variants):
            rep = randomized_smiles(row['smiles'], 1001 + i*31 + j)
            right.append(JoinRecord(
                key=f"NEG:{row['drugbank']}:v{j}", representation=rep,
                qualifiers={'target': 'CHEMICAL_IDENTITY', 'source': 'DrugBank'},
                payload={'pubchem_cid': row['cid'], 'chembl': row['chembl'], 'name': row['name'], 'hard_negative': True},
                truth_key=truth,
            ))
    return left, right, cal


def _run_crossref_policy(*, neutralize: bool, verify_all: bool, threshold: float, eps: float, k: int, family: str = 'morgan') -> dict:
    left, right, cal = crossref_records()
    canon = MoleculeCanonicalizer(
        policy=CanonicalizationPolicy(neutralize=neutralize), fingerprint_family=family
    )
    contract = JoinContract(
        target_recall=.90,
        thresholds=(threshold,),
        sample_size=len(cal),
        uncertain_margin=eps,
        max_oracle_candidates=k,
        verify_all_approximate=verify_all,
        qualifier_keys=('target',),
        fingerprint_weight=1.0,
        qualifier_weight=0.0,
        random_seed=17,
    )
    oracle = lambda l, r: bool(l.truth_key and r.truth_key and l.truth_key == r.truth_key)
    res = AHRJoinEngine(contract, canonicalizer=canon).join(
        left, right, oracle=oracle, calibrate=False
    )
    met = evaluate_match_safety(res, left, right).as_dict()
    return {
        'neutralize': neutralize,
        'verify_all_approximate': verify_all,
        'threshold': threshold,
        'epsilon': eps,
        'K': k,
        'fingerprint_family': family,
        'metrics': met,
        'trace': {
            'exact_raw_matches': res.trace.exact_raw_matches,
            'exact_canonical_matches': res.trace.exact_canonical_matches,
            'approximate_matches': res.trace.approximate_matches,
            'unverified_approximate_matches': res.trace.unverified_approximate_matches,
            'oracle_rejected_queries': res.trace.oracle_rejected_queries,
            'execution_oracle_calls': res.trace.execution_oracle_calls,
            'unmatched': res.trace.unmatched,
            'contract_commitment': res.trace.contract_commitment,
        },
        'optimizer': optimizer_stats_detailed(res.trace),
    }


def crossref_safety_benchmark() -> dict:
    rows = []
    for neutralize, verify_all in ((False, False), (False, True), (True, False), (True, True)):
        rows.append(_run_crossref_policy(
            neutralize=neutralize, verify_all=verify_all,
            threshold=.65, eps=.05, k=10,
        ))
    return {
        'positive_public_crossrefs': len(PUBLIC_CROSSREF),
        'hard_negative_public_compounds': len(PUBLIC_NEGATIVES),
        'positive_query_variants': len(PUBLIC_CROSSREF) * 4,
        'negative_query_variants': len(PUBLIC_NEGATIVES) * 5,
        'scope': (
            'Positive/negative identities are frozen from public PubChem cross-references; '
            'SMILES randomization/salt/protonation variants are locally controlled stress. '
            'This is not an independently curated activity-level gold standard.'
        ),
        'rows': rows,
    }


def overmerge_sensitivity() -> list[dict]:
    rows=[]
    for threshold in (.90, .75, .60, .45):
        for eps in (0.0, .03, .08):
            for k in (1, 3, 10):
                r=_run_crossref_policy(
                    neutralize=False, verify_all=False,
                    threshold=threshold, eps=eps, k=k,
                )
                m=r['metrics']; t=r['trace']
                rows.append({
                    'threshold':threshold,'epsilon':eps,'K':k,
                    'precision':m['precision'],'recall':m['recall'],
                    'false_discovery_rate':m['false_discovery_rate'],
                    'query_overmerge_rate':m['query_overmerge_rate'],
                    'pair_fpr':m['pair_fpr'],
                    'oracle_calls':t['execution_oracle_calls'],
                    'oracle_rejected_queries':t['oracle_rejected_queries'],
                    'unverified_approximate_matches':t['unverified_approximate_matches'],
                    'commitment':t['contract_commitment'],
                })
    # Safety envelope at same operating point, verifying every approximate emission.
    safe=_run_crossref_policy(neutralize=False,verify_all=True,threshold=.60,eps=.03,k=10)
    rows.append({
        'threshold':.60,'epsilon':.03,'K':10,'mode':'verify_all_approximate',
        **{k:safe['metrics'][k] for k in ('precision','recall','false_discovery_rate','query_overmerge_rate','pair_fpr')},
        'oracle_calls':safe['trace']['execution_oracle_calls'],
        'oracle_rejected_queries':safe['trace']['oracle_rejected_queries'],
        'unverified_approximate_matches':safe['trace']['unverified_approximate_matches'],
        'commitment':safe['trace']['contract_commitment'],
    })
    return rows


def proxy_family_recalibration() -> list[dict]:
    rows=[]
    for fam in ('morgan','maccs','rdkit'):
        # Same safety operating point, but threshold is independently swept/re-selected per family
        # using benchmark precision/recall only for this empirical sensitivity experiment.
        candidates=[]
        for th in (.90,.80,.70,.60,.50,.40):
            x=_run_crossref_policy(neutralize=False,verify_all=True,threshold=th,eps=.04,k=10,family=fam)
            candidates.append(x)
        feasible=[x for x in candidates if x['metrics']['recall'] >= .90]
        chosen=max(feasible,key=lambda x:(x['metrics']['precision'],x['threshold'])) if feasible else max(candidates,key=lambda x:x['metrics']['recall'])
        rows.append({
            'family':fam,
            'selected_threshold_empirical_sensitivity_only':chosen['threshold'],
            'precision':chosen['metrics']['precision'],
            'recall':chosen['metrics']['recall'],
            'fdr':chosen['metrics']['false_discovery_rate'],
            'oracle_calls':chosen['trace']['execution_oracle_calls'],
            'contract_commitment':chosen['trace']['contract_commitment'],
            'note':'threshold sweep is a proxy-family sensitivity analysis, not the paper\'s formal calibration certificate',
        })
    return rows



def ambiguous_stereo_collision_stress() -> list[dict]:
    """Show why epsilon and K must be precommitted under a stereo-insensitive policy.

    Public warfarin/R-warfarin/S-warfarin identities form a deliberately difficult neighborhood.
    We explicitly choose a stereo-insensitive canonicalizer so all three connectivity-equivalent
    records collide.  This is a controlled safety stress, not a recommended chemistry policy.
    """
    left=[
        JoinRecord('L0-racemate','CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O',{'target':'WARFARIN'},truth_key='racemate'),
        JoinRecord('L1-S','CC(=O)C[C@@H](c1ccccc1)c1c(O)c2ccccc2oc1=O',{'target':'WARFARIN'},truth_key='S'),
        JoinRecord('L2-R','CC(=O)C[C@H](c1ccccc1)c1c(O)c2ccccc2oc1=O',{'target':'WARFARIN'},truth_key='R'),
    ]
    right=[JoinRecord('R-R',randomized_smiles('CC(=O)C[C@H](c1ccccc1)c1c(O)c2ccccc2oc1=O',77),{'target':'WARFARIN'},truth_key='R')]
    canon=MoleculeCanonicalizer(policy=CanonicalizationPolicy(preserve_stereo=False))
    oracle=lambda l,r:l.truth_key==r.truth_key
    out=[]
    for eps in (0.0,.001,.05):
        for k in (1,2,3):
            c=JoinContract(thresholds=(.95,),sample_size=0,uncertain_margin=eps,max_oracle_candidates=k,qualifier_keys=('target',))
            res=AHRJoinEngine(c,canonicalizer=canon).join(left,right,oracle=oracle,calibrate=False)
            m=evaluate_match_safety(res,left,right).as_dict()
            out.append({'epsilon':eps,'K':k,'precision':m['precision'],'recall':m['recall'],'fdr':m['false_discovery_rate'],'oracle_calls':res.trace.execution_oracle_calls,'oracle_rejected_queries':res.trace.oracle_rejected_queries,'unverified_approximate_matches':res.trace.unverified_approximate_matches,'commitment':res.trace.contract_commitment})
    return out

def blocking_baselines_v6() -> dict:
    left=[];right=[]
    for t in range(6):
        for i,s in enumerate(BINDINGDB_EXCERPT):
            truth=f'{t}:{i}'
            left.append(JoinRecord(f'L:{truth}',s,{'target':f'T{t}'},truth_key=truth))
            right.append(JoinRecord(f'R:{truth}',randomized_smiles(s,17+t+i),{'target':f'T{t}'},truth_key=truth))
    out={}
    # Existing lightweight dense/sparse controls.
    for b in (SparseSignatureBlocker(ngram=3,min_shared=2,include_target=True),DenseNgramBlocker(n_components=32,include_target=True)):
        m=evaluate_blocker(b,left,right,top_k=5)
        out[m.name]=m.__dict__
    for b in (PPJoinStyleBlocker(threshold=.45,qgram=3,include_target=True), MinHashLSHBlocker(qgram=3,num_perm=64,bands=16,include_target=True)):
        m=evaluate_candidate_blocker(b,left,right,top_k=5)
        out[m.name]=m.as_dict()
    # Fellegi-Sunter: train on first half of the 66 true pairs plus deterministic negatives;
    # evaluate pair classification on the second half against all 11 target-compatible left rows.
    split=len(right)//2
    cal=[]
    by_truth={x.truth_key:x for x in left}
    for r in right[:split]:
        pos=by_truth[r.truth_key]; cal.append((pos,r,True))
        # deterministic hard negative in the same target block
        neg=next(x for x in left if x.qualifiers['target']==r.qualifiers['target'] and x.truth_key!=r.truth_key)
        cal.append((neg,r,False))
    fs=FellegiSunterLinker().fit(cal)
    tp=fp=fn=tn=0
    for r in right[split:]:
        for l in left:
            if l.qualifiers['target'] != r.qualifiers['target']:
                continue
            truth=(l.truth_key==r.truth_key); pred=fs.predict(l,r)
            if pred and truth: tp+=1
            elif pred and not truth: fp+=1
            elif not pred and truth: fn+=1
            else: tn+=1
    prec=tp/(tp+fp) if tp+fp else 0.0; rec=tp/(tp+fn) if tp+fn else 0.0
    out['FellegiSunterStyle']={
        'true_positives':tp,'false_positives':fp,'false_negatives':fn,'true_negatives':tn,
        'precision':prec,'recall':rec,'pair_fpr':fp/(fp+tn) if fp+tn else 0.0,
        'note':'transparent Fellegi-Sunter-style mechanism control; not a full probabilistic-ER package reproduction',
    }
    return out


def qualifier_availability_audit() -> dict:
    # The TDC BindingDB_Kd export used by the experiment supplies drug, target and Kd task labels,
    # but not a per-row assay protocol/organism reliability field in the frozen harness.  We can
    # therefore report availability, not real-world correctness probabilities for those qualifiers.
    return {
        'target': {'availability_in_main_harness':1.0,'correctness_reliability_estimate':None,'handling':'hard'},
        'measurement': {'availability_in_main_harness':1.0,'value':'Kd','correctness_reliability_estimate':None,'handling':'hard by dataset partition'},
        'assay': {'availability_in_main_harness':0.0,'correctness_reliability_estimate':None,'handling':'not used as hard predicate in main TDC workload'},
        'organism': {'availability_in_main_harness':0.0,'correctness_reliability_estimate':None,'handling':'not used as hard predicate in main TDC workload'},
        'statement':'The selected public export supports an availability audit but not a defensible empirical correctness-reliability estimate; synthetic corruption remains a stress test only.',
    }


def canonicalization_risk_table() -> list[dict]:
    return [
        {'policy':'largest fragment','benefit':'removes common counterions','risk':'may drop meaningful co-former/mixture component','safe_default':'warning + provenance'},
        {'policy':'neutralize','benefit':'links free acid/base with simple salt forms','risk':'collapses charge/protonation state','safe_default':'off'},
        {'policy':'tautomer canonicalization','benefit':'recovers tautomeric spelling variants','risk':'may collapse experimentally relevant tautomer state/stereo','safe_default':'off; skip when assigned stereo is present'},
        {'policy':'stereo-insensitive','benefit':'connectivity-level matching','risk':'can merge enantiomers/diastereomers','safe_default':'off'},
        {'policy':'reject multi-fragment','benefit':'fail closed on mixtures','risk':'recall loss for legitimate salts/co-crystals','safe_default':'optional'},
    ]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--results-dir',type=Path,default=Path('../results'))
    ap.add_argument('--per-seed-dir',type=Path,default=None,
                    help='v1: per-seed binding_<seed>.json folder (default: <results-dir>/v3_multiseed as in v20)')
    ap.add_argument('--output',type=Path,default=Path('../results/v6_review_suite.json'))
    a=ap.parse_args()
    payload={
        'version':'v6',
        'headline_precision_audit':headline_precision_audit(a.results_dir, a.per_seed_dir),
        'public_crossref_safety':crossref_safety_benchmark(),
        'overmerge_sensitivity':overmerge_sensitivity(),
        'proxy_family_sensitivity':proxy_family_recalibration(),
        'ambiguous_stereo_collision':ambiguous_stereo_collision_stress(),
        'blocking_and_record_linkage_controls':blocking_baselines_v6(),
        'qualifier_availability_audit':qualifier_availability_audit(),
        'canonicalization_policy_risks':canonicalization_risk_table(),
        'precommitment':{
            'rule':'threshold family, epsilon, K, weights, proxy family, canonicalization policy and random seed are frozen in JoinContract before calibration',
            'enforcement':'JoinContract is frozen and the trace records a contract commitment hash',
        },
    }
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(json.dumps(payload,indent=2))

if __name__=='__main__':
    main()
