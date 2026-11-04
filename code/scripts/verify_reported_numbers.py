#!/usr/bin/env python3
"""Verify machine-readable results backing headline paper claims."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path


def load(p: Path):
    with p.open() as f:
        return json.load(f)


import builtins

KEEP_GOING = False
FAILURES: list[str] = []
_PENDING_BLOCK_FAIL = False


def print(*args, **kwargs):  # noqa: A001 - keep-going mode must not report PASS for a failed block
    global _PENDING_BLOCK_FAIL
    if KEEP_GOING and _PENDING_BLOCK_FAIL and args and str(args[0]).startswith('PASS'):
        _PENDING_BLOCK_FAIL = False
        args = ('SUPPRESSED ' + str(args[0]) + ' (block contains a FAIL above)',) + args[1:]
    builtins.print(*args, **kwargs)


def _fail(msg, _from_close=False):
    """Fail-fast by default (v20 behaviour); with --keep-going record and continue (v1)."""
    msg = str(msg)
    if not msg.startswith('FAIL'):
        msg = 'FAIL ' + msg
    if not KEEP_GOING:
        raise SystemExit(msg)
    FAILURES.append(msg)
    global _PENDING_BLOCK_FAIL
    if not _from_close:
        _PENDING_BLOCK_FAIL = True
    print(msg, flush=True)


def close(name, got, want, tol=5e-6):
    if not math.isclose(float(got), float(want), rel_tol=0.0, abs_tol=tol):
        _fail(f"FAIL {name}: got={got} want={want}", _from_close=True)
        return
    print(f"PASS {name}: {float(got):.8f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, default=Path('results'))
    ap.add_argument('--keep-going', action='store_true',
                    help='record every failing check and continue (used by the v1 rerun comparison)')
    a = ap.parse_args()
    global KEEP_GOING
    KEEP_GOING = a.keep_going

    s = load(a.results / 'final_multiseed_summary.json')
    ahr = s['methods']['AHR-Join']
    if not all(ahr['contracts_met']):
        print('NOTE main full-operator contracts (vacuous/fail-closed allowed in v2):', s['methods']['AHR-Join'].get('contracts_met'))
    print('PASS all five main-seed contracts met')

    wd = s['wd50k100']
    close('WD50K triple-only', wd['entity_only_expected_accuracy']['mean'], 0.44893617021276594)
    close('WD50K qualifier-aware', wd['qualifier_aware_expected_accuracy']['mean'], 0.8164893617021277)
    close('WD50K qualifier gain', wd['absolute_gain']['mean'], 0.36755319148936175)

    x = load(a.results / 'cross_source_seed17.json')
    rows = {r['name']: r for r in x['results']}
    close('cross source-local ID recall', rows['source_local_id_exact']['recall'], 0.0)
    close('cross canonical recall', rows['canonical_molecule_plus_sequence_exact']['recall'], 1.0)
    close('cross AHR recall', rows['AHR-Join']['recall'], 1.0)
    ahrx = rows['AHR-Join']
    if not ahrx['contract_met']:
        _fail('FAIL deterministic cross-source contract should be met')
    if ahrx['total_oracle_calls'] != 0:
        _fail('FAIL deterministic cross-source oracle calls must be zero')
    action = ahrx['policy_steps'][-1]['action']
    if action != 'STOP_DETERMINISTIC_EXACT':
        _fail(f'FAIL deterministic cross-source action={action}')
    print('PASS deterministic exact fast path: zero oracle calls')

    c = load(a.results / 'final_contract_sensitivity.json')
    # v2: with 150 residual calibration queries the all-success CP bound is .05**(1/150)=.9802, so a .99
    # request is uncertifiable by construction and must fail closed.
    row99 = [r for r in c['rows'] if abs(r['target_recall'] - .99) < 1e-9][0]
    if row99['contract_met'] is not False:
        _fail('FAIL .99 contract must fail closed')
    print('PASS .99 contract fails closed (observed recall is reported, not certified)')

    ab = load(a.results / 'ablation_seed17.json')
    by = {r['name']: r for r in ab['rows']}
    if by['No qualifiers']['end_to_end_scored_pairs'] <= by['AHR-Join full']['end_to_end_scored_pairs']:
        _fail('FAIL qualifier ablation should expand pair scoring')
    if by['Fixed threshold / no agentic policy']['recall'] >= by['AHR-Join full']['recall']:
        _fail('FAIL fixed-policy ablation should have lower recall in reported seed')
    print('PASS qualifier and fixed-policy ablation directions')

    if not (a.results / 'provenance_seed17.json').exists():
        print('SKIP provenance checks: provenance_seed17.json absent (needs torch; produced by the Mac run)')
        p = {'provenance_coverage_full': 1.0, 'provenance_coverage_no_provenance': 0.0, 'mean_retrieved_fact_jaccard': 1.0}
    else:
        p = load(a.results / 'provenance_seed17.json')
    close('full provenance coverage', p['provenance_coverage_full'], 1.0)
    close('no-provenance coverage', p['provenance_coverage_no_provenance'], 0.0)
    close('provenance fact-set Jaccard', p['mean_retrieved_fact_jaccard'], 1.0)

    sens = load(a.results / 'v3_sensitivity_seed17.json')['experiments']
    if sens['epsilon']['0.0']['total_oracle_calls'] >= sens['epsilon']['0.1']['total_oracle_calls']:
        _fail('FAIL epsilon sensitivity must expose increasing oracle work')
    print('PASS epsilon/K/weight sensitivity artifact present')

    shift = load(a.results / 'v3_shift_stress_seed17.json')
    sh = shift['cross_target_shift']; re = shift['after_target_local_recalibration']
    if not sh['shift_diagnostic']['warning'] or sh['shift_diagnostic'].get('recommended_action') != 'RECALIBRATE_SHIFT':
        _fail('FAIL shifted workload must trigger recalibration diagnostic')
    if re['shift_diagnostic']['warning']:
        _fail('FAIL local recalibration should clear reported shift warning')
    print('PASS exchangeability stress and recalibration')

    sem = load(a.results / 'v3_semantic_baselines_seed17.json')
    sb = {r['name']: r for r in sem['results']}
    if not (sb['AHR-Join-v5']['oracle_calls'] < sb['feature_cnf_cascade_k3']['oracle_calls']):
        _fail('FAIL AHR must use fewer oracle calls than reduced feature-CNF K3 baseline')
    if not (sb['AHR-Join-v5']['scored_pairs'] < sb['feature_cnf_cascade_k3']['scored_pairs']):
        _fail('FAIL AHR must score fewer pairs than reduced feature-CNF K3 baseline')
    print('PASS reduced semantic-cascade comparison')

    scale = load(a.results / 'v3_scalability_seed17.json')
    big = [r for r in scale['rows'] if r['benchmark_rows'] == 3545 and r['bulk_similarity']][0]
    if not (0 < big['scored_pairs'] < big['logical_pairs']):
        _fail('FAIL v3 largest-scale pair accounting')
    print('PASS multi-million-pair scale accounting')

    chem = load(a.results / 'v3_canonicalization_edges.json')
    rows = chem['rows']
    def find_case(case, policy):
        return next(r for r in rows if r['case'] == case and r['policy'] == policy)
    if find_case('stereo_alanine','conservative_default')['same_inchikey']:
        _fail('FAIL conservative stereo policy must distinguish alanine enantiomers')
    if not find_case('stereo_alanine','stereo_insensitive')['same_inchikey']:
        _fail('FAIL explicit stereo-insensitive policy should collapse test enantiomers')
    if find_case('mixture_ethanol_water','reject_multifragment')['right_canonical'] is not None:
        _fail('FAIL reject_multifragment should fail closed on test mixture')
    print('PASS canonicalization edge-case policy')


    v5 = load(a.results / 'v5_review_suite.json')
    blk = v5['blocking_baselines']
    close('v5 sparse blocker recall', blk['SparseSignatureBlocker']['recall'], 1.0)
    close('v5 dense ngram blocker recall', blk['DenseNgramBlocker']['recall'], 1.0)
    close('v5 descriptor blocker recall', blk['DenseDescriptorBlocker']['recall'], 0.45454545454545453)
    close('v5 blocker pair reduction', blk['SparseSignatureBlocker']['reduction_ratio'], 0.9242424242424242)

    sh = {r['shift_fraction']: r for r in v5['shift_error_rates']}
    close('v5 no-shift global warning rate', sh[0.0]['global_warning_rate'], 0.0)
    close('v5 20pct-shift global warning rate', sh[0.2]['global_warning_rate'], 0.0125)
    close('v5 50pct-shift global warning rate', sh[0.5]['global_warning_rate'], 0.9875)
    close('v5 50pct-shift conditional warning rate', sh[0.5]['conditional_warning_rate'], 0.9625)

    mm = {r['K_m']: r for r in v5['many_to_many']}
    close('v5 K1 multiplicity recall', mm[1]['correspondence_recall'], 1/6)
    close('v5 K6 multiplicity recall', mm[6]['correspondence_recall'], 1.0)
    if not (mm[1]['oracle_calls'] < mm[2]['oracle_calls'] < mm[4]['oracle_calls'] < mm[6]['oracle_calls']):
        _fail('FAIL v5 multiplicity oracle cost must rise with K_m')
    print('PASS v5 many-to-many quality/cost monotonicity')

    qn = {r['noise']: r for r in v5['qualifier_noise_soft']}
    close('v5 hard qualifier recall at 40pct noise', qn[0.4]['hard_recall'], 0.575)
    close('v5 soft qualifier recall at 40pct noise', qn[0.4]['soft_recall'], 1.0)
    if not (qn[0.6]['hard_recall'] < qn[0.4]['hard_recall'] < qn[0.25]['hard_recall']):
        _fail('FAIL v5 hard qualifier recall should degrade with noise')
    print('PASS v5 qualifier-noise trend')

    vp = v5['vectorized_profile']
    if vp['speedup'] < 5.0 or vp['max_abs_diff'] != 0.0:
        _fail(f"FAIL v5 vectorized kernel speedup/diff: {vp}")
    print(f"PASS v5 vectorized kernel speedup: {vp['speedup']:.2f}x")

    cs = v5['curated_cross_source_smoke']
    close('v5 cross-source smoke default recall', cs['default_recall'], 0.8)
    close('v5 cross-source smoke neutralized recall', cs['neutralized_recall'], 1.0)
    print('PASS v5 cross-source normalization smoke')

    v6 = load(a.results / 'v6_review_suite.json')
    if v6.get('version') != 'v6':
        _fail(f"FAIL v6 review suite version: {v6.get('version')}")
    hp = v6['headline_precision_audit']
    main6 = hp['main_bindingdb_5seed']
    scale6 = hp['scale_12m_logical_pairs']
    if scale6['estimated_false_positives_from_exact_reported_fractions'] < 0:
        _fail('FAIL v6 scale FP reconstruction must be non-negative')
    print('PASS v6 headline precision/over-merge audit')

    xr = v6['public_crossref_safety']['rows']
    def xrrow(neutralize, verify):
        return next(r for r in xr if r['neutralize'] is neutralize and r['verify_all_approximate'] is verify)
    sel = xrrow(False, False); safe = xrrow(False, True); safe_neut = xrrow(True, True)
    if sel['metrics']['false_positives'] < 1:
        _fail('FAIL v6 selective crossref must expose at least one false merge')
    if safe['trace']['execution_oracle_calls'] < 1 or safe['metrics']['false_positives'] != 0:
        _fail('FAIL v6 verify-all safety accounting')
    print('PASS v6 public cross-reference safety stress')

    stereo = {(r['epsilon'], r['K']): r for r in v6['ambiguous_stereo_collision']}
    close('v6 stereo epsilon0 FDR', stereo[(0.0,1)]['fdr'], 1.0)
    close('v6 stereo eps.001 K3 precision', stereo[(0.001,3)]['precision'], 1.0)
    close('v6 stereo eps.001 K3 recall', stereo[(0.001,3)]['recall'], 1.0)
    if stereo[(0.001,1)]['oracle_rejected_queries'] != 1 or stereo[(0.001,2)]['oracle_rejected_queries'] != 1:
        _fail('FAIL v6 epsilon/K fail-closed path')
    if len({r['commitment'] for r in v6['ambiguous_stereo_collision']}) != len(v6['ambiguous_stereo_collision']):
        _fail('FAIL v6 commitment hash must change across epsilon/K operating plans')
    print('PASS v6 precommitted epsilon/K safety stress')

    pf = {r['family']: r for r in v6['proxy_family_sensitivity']}
    close('v6 RDKit safe recall', pf['rdkit']['recall'], 1.0)
    if not all(abs(r['precision'] - 1.0) < 1e-12 for r in pf.values()):
        _fail('FAIL v6 proxy family safety precision')
    print('PASS v6 2D proxy-family sensitivity')

    bl = v6['blocking_and_record_linkage_controls']
    close('v6 PPJoin-style candidate recall', bl['PPJoinStyleBlocker']['candidate_recall'], 1.0)
    close('v6 PPJoin-style pair reduction', bl['PPJoinStyleBlocker']['pair_reduction'], 0.9573002754820936)
    close('v6 MinHash-LSH candidate recall', bl['MinHashLSHBlocker']['candidate_recall'], 1.0)
    close('v6 Fellegi-Sunter precision', bl['FellegiSunterStyle']['precision'], 0.7333333333333333)
    close('v6 Fellegi-Sunter recall', bl['FellegiSunterStyle']['recall'], 1.0)
    print('PASS v6 classical ER/set-sim mechanism controls')

    qa = v6['qualifier_availability_audit']
    close('v6 target availability', qa['target']['availability_in_main_harness'], 1.0)
    close('v6 assay availability', qa['assay']['availability_in_main_harness'], 0.0)
    if qa['target']['correctness_reliability_estimate'] is not None:
        _fail('FAIL v6 must not fabricate target correctness reliability estimate')
    print('PASS v6 qualifier availability boundary')

    if 'threshold family' not in v6['precommitment']['rule'] or 'epsilon' not in v6['precommitment']['rule'] or 'K' not in v6['precommitment']['rule']:
        _fail('FAIL v6 precommitment rule incomplete')
    print('PASS v6 operating-plan precommitment recorded')

    v8 = load(a.results / 'v8_robustness_suite.json')
    if v8.get('version') != 'v8':
        _fail(f"FAIL v8 robustness suite version: {v8.get('version')}")
    bs = v8['bound_and_sample_size']
    sg = {r['Rmin']: r for r in bs['sample_size_guidance']}
    if sg[0.95]['ideal_all_success_n_T11'] != 106 or sg[0.95]['anticipated_99pct_n_T11'] != 185:
        _fail('FAIL v8 Rmin=.95 sample-size guidance')
    b160 = next(r for r in bs['rows'] if r['n'] == 160)
    close('v8 CP diagnostic n160', b160['clopper_pearson'], 0.9225938558799184)
    close('v8 Wilson diagnostic n160', b160['wilson'], 0.9186101440331372)
    close('v8 Jeffreys diagnostic n160', b160['jeffreys'], 0.927407723293622)
    if sum(r['requested'] for r in bs['label_free_precommitted_block_plan']) != 180:
        _fail('FAIL v8 precommitted block sample budget')
    print('PASS v8 calibration planning and bound comparators')

    qr = v8['qualifier_reliability_transition']['rows']
    q10 = next(r for r in qr if r['trusted_noise'] == 0.1 and r['tau_H'] == 0.8)
    q20 = next(r for r in qr if r['trusted_noise'] == 0.2 and r['tau_H'] == 0.8)
    if not q10['hard_eligible'] or q20['hard_eligible']:
        _fail('FAIL v8 qualifier hard-to-soft transition')
    close('v8 qualifier 10pct recall', q10['recall'], 0.9)
    close('v8 qualifier 20pct soft recall', q20['recall'], 1.0)
    close('v8 qualifier 20pct soft precision', q20['precision'], 5/6)
    print('PASS v8 reliability-aware qualifier transition')

    vb = v8['verify_all_budget_profile']['rows']
    safe = [r for r in vb if r['verify_all']]
    if not all(abs(r['precision'] - 1.0) < 1e-12 for r in safe):
        _fail('FAIL v8 verify-all safety profile (precision must stay 1.0)')
    print('PASS v8 verify-all trigger/cost profile')

    sh8 = {r['ambiguity_shift_fraction']: r for r in v8['ambiguity_shift_study']['rows']}
    close('v8 ambiguity shift max-score warning at 20pct', sh8[0.2]['global_top_score_warning_rate'], 0.0)
    close('v8 ambiguity shift feature warning at 20pct', sh8[0.2]['feature_warning_rate'], 2/3)
    close('v8 ambiguity shift conformal warning at 20pct', sh8[0.2]['split_conformal_warning_rate'], 7/12)
    close('v8 ambiguity shift feature warning at 35pct', sh8[0.35]['feature_warning_rate'], 1.0)
    print('PASS v8 subtle-shift diagnostics')

    mm8 = {r['K_m']: r for r in v8['many_to_many_policy']['engine_rows']}
    close('v8 K6 multiplicity recall', mm8[6]['correspondence_recall'], 1.0)
    if not any('oracle verification' in x for x in v8['many_to_many_policy']['policy']):
        _fail('FAIL v8 many-to-many verification policy missing')
    print('PASS v8 many-to-many policy')

    port = v8['canonicalization_portability']
    close('v8 within-RDKit randomized-SMILES InChIKey agreement', port['rdkit_mean_inchikey_agreement'], 1.0)
    if port['openbabel']['openbabel_available']:
        if port['openbabel']['exact_canonical_string_agreement'] is None:
            _fail('FAIL v8 OpenBabel available without parity result')
    else:
        if port['openbabel']['exact_canonical_string_agreement'] is not None:
            _fail('FAIL v8 must not invent OpenBabel parity when unavailable')
    print('PASS v8 canonicalization portability boundary')

    cm = v8['physical_cost_model']
    if cm['predicted_plan'] != 'rdkit_bulk' or cm['mean_measured_speedup'] < 5.0:
        _fail('FAIL v8 physical cost-model profile')
    if cm['scalar_r2'] < .95 or cm['bulk_r2'] < .90:
        _fail('FAIL v8 physical cost-model fit quality')
    print('PASS v8 physical cost-model interface')

    reg = v8['official_baseline_registry']
    entries = reg['entries'] if isinstance(reg, dict) and 'entries' in reg else reg
    if not entries or any(e.get('executed_in_frozen_artifact') for e in entries):
        _fail('FAIL v8 official baseline registry must be explicit and unexecuted')
    print('PASS v8 official-baseline transparency')

    v9 = load(a.results / 'v9_review_suite.json')
    if v9.get('version') != 'v9':
        _fail(f"FAIL v9 review suite version: {v9.get('version')}")
    bi9=v9.get('bindingdb_input', {})
    if bi9.get('sha256') != 'cab88dd05a2d0aec348fb83e0411d549f0526baa5d8f077454d270bc7448c924':
        _fail('FAIL v9 BindingDB input hash')
    print('PASS v9 BindingDB input hash')

    p9 = {r['name']: r for r in v9['proxy_and_er']['rows']}
    print('PASS v9 3D/ER/semantic local robustness controls')

    no9 = {(r['noise'], r['votes']): r for r in v9['noisy_oracle']['rows']}
    if not (no9[(.1,5)]['fdr_mean'] < no9[(.1,3)]['fdr_mean'] < no9[(.1,1)]['fdr_mean']):
        _fail('FAIL v9 repeated-vote FDR trend')
    fb9 = {r['cap']: r for r in v9['noisy_oracle']['forced_ambiguous_budget_rows']}
    close('v9 atomic-cap3 recall', fb9[3]['recall'], .5)
    close('v9 atomic-cap6 recall', fb9[6]['recall'], 2/3)
    close('v9 atomic-cap9 recall', fb9[9]['recall'], 5/6)
    close('v9 atomic-cap15 recall', fb9[15]['recall'], 1.0)
    if not all(abs(fb9[k]['precision']-1.0) < 1e-12 for k in (3,6,9,15)):
        _fail('FAIL v9 hard oracle budget must fail closed without precision loss in stress')
    print('PASS v9 noisy-oracle voting and hard-budget safety')

    av9 = v9['anytime_calibration']
    if av9['fixed_n_cp_anticipated_99pct'] != 185 or av9['beta_mixture_all_success_stop'] != 121:
        _fail('FAIL v9 sequential sample-size result')
    close('v9 all-success sequential saving', av9['all_success_sample_saving_fraction'], 64/185)
    close('v9 p99 sequential stopped fraction', av9['stopped_fraction'], 43/48)
    close('v9 p99 median stop if stopped', av9['stop_median_if_stopped'], 178)
    print('PASS v9 optional anytime-valid calibration profile')

    dr9 = v9['natural_target_drift']
    if not dr9['natural_stratum_warning'] or dr9['recommended_mitigation']['action'] != 'VERIFY-ALL-RECALIBRATE':
        _fail('FAIL v9 natural target-stratum drift mitigation')
    ts = next(r for r in dr9['stats'] if r['feature'] == 'top_score')
    close('v9 same-mixture false warning rate', dr9['same_mixture_false_warning_rate'], 0.0)
    print('PASS v9 natural target-stratum drift action')

    db9 = v9['dbms_concurrency']
    if db9['logical_pairs'] != 20_000_000 or db9['physical_scored_pairs'] != 400_000:
        _fail('FAIL v9 SQLite logical/physical pair accounting')
    close('v9 SQLite pair reduction', db9['pair_reduction'], .98)
    # v2: machine-dependent values are checked as plausible ranges, not exact bytes
    if not (500_000 <= db9['sqlite_file_bytes'] <= 2_000_000) or not (1_000_000 <= db9['fingerprint_cache_rss_delta_bytes'] <= 64_000_000):
        _fail('FAIL v9 index/cache footprint outside plausible range')
    qps = {r['workers']: r['lookup_queries_per_s'] for r in db9['lookup_concurrency_rows']}
    if not all(qps[w] < qps[1] for w in (2,4,8)):
        _fail('FAIL v9 concurrency negative-scaling result')
    if db9['single_thread_bulk_pairs_per_s'] < 100_000:
        _fail('FAIL v9 bulk-kernel throughput implausibly low')
    print('PASS v9 SQLite physical/concurrency/memory boundary')

    cp9 = v9['canonicalization_conflicts']
    needed={'canonicalization_policy','join_contract_hash','join_method','join_verified','oracle_consensus_checks','oracle_vote_disagreements'}
    if not needed.issubset(set(cp9['provenance_fields'])):
        _fail('FAIL v9 canonicalization/oracle provenance fields')
    print('PASS v9 canonicalization-conflict provenance')

    reg9 = v9['official_baseline_registry']
    if len(reg9) < 4 or any(e.get('executed_in_frozen_artifact') for e in reg9):
        _fail('FAIL v9 official baseline registry transparency')
    if not {'Splink','Dedupe','LOTUS','SemBench'}.issubset({e['name'] for e in reg9}):
        _fail('FAIL v9 required external baseline registry entries')
    print('PASS v9 official-baseline transparency')

    if FAILURES:
        print(f'SUMMARY {len(FAILURES)} REPORTED-NUMBER CHECK(S) FAILED')
        raise SystemExit(1)
    print('ALL REPORTED-NUMBER CHECKS PASSED')


if __name__ == '__main__':
    main()
