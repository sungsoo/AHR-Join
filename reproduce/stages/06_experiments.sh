#!/usr/bin/env bash
# Stage 06: rerun every experiment behind the paper into runs/<id>/results (frozen results untouched).
# Budgeted: each call runs steps until AHR_STAGE_BUDGET seconds have passed, then exits 3.
# Experiment failures are soft (recorded, reported in stage 07/08) so one failure cannot hide the rest.
STAGE_ID=06; . "$(dirname "$0")/../lib.sh"; require_venv
R="$RUN_DIR/results"; D="$DATA_DIR"; B="$D/BindingDB_Kd.csv"
mkdir -p "$R/raw/multiseed" "$R/v9_isolated_parts"
[ -f "$B" ] || { log "data missing: run stage 05 first"; exit 2; }
x() { cd "$CODE_DIR/code" && PYTHONPATH=src:experiments "$VPY" "$@"; }
sysinfo() { "$VPY" "$CODE_DIR/tools/sysinfo.py" --json "$R/system_env.json" --tex "$RUN_DIR/env/env.tex" --lang en; }
step sysinfo sysinfo || exit 1
# v2: the workload must be byte-identical to the package's before any number is worth comparing
step workload_digest "$VPY" "$CODE_DIR/tools/workload_digest.py" --data "$B" --results "$CODE_DIR/results" || exit 1
for s in 11 17 23 31 47; do
  soft_step "multiseed_seed$s" x experiments/run_multiseed.py --bindingdb "$B" --wd50k "$D/wd50k100_test.txt" \
      --seeds "$s" --out-dir "$R/raw/multiseed" --output "$RUN_DIR/tmp/multiseed_seed$s.json" --reuse-existing
done
soft_step multiseed_summary x experiments/run_multiseed.py --bindingdb "$B" --wd50k "$D/wd50k100_test.txt" \
    --out-dir "$R/raw/multiseed" --output "$R/final_multiseed_summary.json" --reuse-existing
soft_step contract   x experiments/run_contract_sensitivity.py --data "$B" --output "$R/final_contract_sensitivity.json" --seed 17
soft_step ablation   x experiments/run_ablation_suite.py --data "$B" --output "$R/ablation_seed17.json" --seed 17
soft_step provenance x experiments/run_provenance_ablation.py --data "$B" --output "$R/provenance_seed17.json" --seed 17
soft_step davis      x experiments/run_davis_bindingdb_cross_source.py --bindingdb "$B" --davis "$D/DAVIS.csv" --output "$R/cross_source_seed17.json" --calibration-per-target 10 --seed 17
soft_step v3_sensitivity x experiments/run_v3_sensitivity.py --data "$B" --output "$R/v3_sensitivity_seed17.json" --seed 17
soft_step v3_shift       x experiments/run_v3_shift_stress.py --data "$B" --output "$R/v3_shift_stress_seed17.json" --seed 17
soft_step v3_semantic    x experiments/run_v3_semantic_baselines.py --data "$B" --output "$R/v3_semantic_baselines_seed17.json" --seed 17
soft_step v3_scale       x experiments/run_v3_scalability.py --data "$B" --output "$R/v3_scalability_seed17.json" --seed 17
soft_step v3_canon       x experiments/run_v3_canonicalization_edges.py --output "$R/v3_canonicalization_edges.json"
soft_step v2_stereo  x experiments/run_v2_stereo_baselines.py --data "$B" --output "$R/v2_stereo_baselines.json"
mkdir -p "$R/v2_mixed_parts"
for s in 11 17 23 31 47; do   # one seed per step keeps every command short
  soft_step "v2_mixed_seed$s" x experiments/run_v2_mixed_benchmark.py --data "$B" --seeds "$s" --output "$R/v2_mixed_parts/seed_$s.json"
done
soft_step v3_tautomers x experiments/run_v3_tautomer_composition.py --data "$B" --output "$R/v3_tautomer_composition.json"
soft_step v2_mixed_merge x experiments/run_v2_mixed_benchmark.py --merge-parts "$R/v2_mixed_parts" --output "$R/v2_mixed_benchmark.json"
soft_step v4_suite       x experiments/run_v4_review_suite.py --output "$R/v4_review_suite.json"
soft_step v5_suite       x experiments/run_v5_review_suite.py --output "$R/v5_review_suite.json"
soft_step v7_suite       x experiments/run_v7_review_suite.py --output "$R/v7_review_suite.json"
soft_step v8_suite       x experiments/run_v8_robustness_suite.py --output "$R/v8_robustness_suite.json"
for s in proxy_and_er noisy_oracle anytime_calibration canonicalization_conflicts natural_target_drift dbms_concurrency official_baseline_registry; do
  soft_step "v9_$s" x experiments/run_v9_review_suite.py --bindingdb-data "$B" --output "$R/v9_isolated_parts/$s.json" --only "$s"
done
soft_step v9_assemble x experiments/assemble_v9_review_suite.py --parts-dir "$R/v9_isolated_parts" --output "$R/v9_review_suite.json" --seed 17 --bindingdb-data "$B"
mkdir -p "$R/repeats"
for i in 1 2 3 4 5; do   # v2: repeated machine measurements, reported as min--max ranges
  soft_step "repeat_dbms_r$i" x experiments/run_v9_review_suite.py --bindingdb-data "$B" --output "$R/repeats/dbms_r$i.json" --only dbms_concurrency
done
soft_step v6_suite    x experiments/run_v6_review_suite.py --results-dir "$R" --per-seed-dir "$R/raw/multiseed" --output "$R/v6_review_suite.json"
finish_stage
