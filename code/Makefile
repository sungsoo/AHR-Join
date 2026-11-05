# ICDEv17/code — AHR-Join implementation v2.
# v1 changes: pinned `setup` (no PyTDC/realdata), data under the workspace, experiment outputs never
# written into the frozen ../results evidence folder, v4/v7/v8 suites added to the rerun list.
PYTHON ?= python
DATA_DIR ?= ../../data/public
RESULTS_DIR ?= ../../runs/manual/results
FROZEN_RESULTS ?= ../results
PYTHONPATH_AHR := src:experiments

.PHONY: setup test test-core download-data experiment-fast experiment-main experiment-robustness verify-results verify-rerun
setup:
	$(PYTHON) -m pip install -r ../requirements-repro.txt
	$(PYTHON) -m pip install --no-deps -e .
test-core:
	PYTHONPATH=src $(PYTHON) -m pytest -q --disable-warnings tests/test_ahr_join.py tests/test_v2_calibration.py tests/test_v4_review.py tests/test_v5_review.py tests/test_v6_review.py tests/test_v7_review.py tests/test_v8_robustness.py tests/test_v9_review.py
test:
	PYTHONPATH=src $(PYTHON) -m pytest -q
download-data:
	$(PYTHON) scripts/download_public_benchmarks.py --out $(DATA_DIR)
experiment-fast:
	mkdir -p $(RESULTS_DIR)
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_bindingdb_ahr_join.py --data $(DATA_DIR)/BindingDB_Kd.csv --output $(RESULTS_DIR)/binding_seed17.json --top-targets 20 --per-target 50 --calibration-per-target 10 --seed 17
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_contract_sensitivity.py --data $(DATA_DIR)/BindingDB_Kd.csv --output $(RESULTS_DIR)/final_contract_sensitivity.json --seed 17
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_davis_bindingdb_cross_source.py --bindingdb $(DATA_DIR)/BindingDB_Kd.csv --davis $(DATA_DIR)/DAVIS.csv --output $(RESULTS_DIR)/cross_source_seed17.json --calibration-per-target 10 --seed 17
experiment-main:
	mkdir -p $(RESULTS_DIR)
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_multiseed.py --bindingdb $(DATA_DIR)/BindingDB_Kd.csv --wd50k $(DATA_DIR)/wd50k100_test.txt --output $(RESULTS_DIR)/final_multiseed_summary.json --out-dir $(RESULTS_DIR)/raw/multiseed --reuse-existing
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_contract_sensitivity.py --data $(DATA_DIR)/BindingDB_Kd.csv --output $(RESULTS_DIR)/final_contract_sensitivity.json --seed 17
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_ablation_suite.py --data $(DATA_DIR)/BindingDB_Kd.csv --output $(RESULTS_DIR)/ablation_seed17.json --seed 17
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_provenance_ablation.py --data $(DATA_DIR)/BindingDB_Kd.csv --output $(RESULTS_DIR)/provenance_seed17.json --seed 17
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_davis_bindingdb_cross_source.py --bindingdb $(DATA_DIR)/BindingDB_Kd.csv --davis $(DATA_DIR)/DAVIS.csv --output $(RESULTS_DIR)/cross_source_seed17.json --calibration-per-target 10 --seed 17
	$(MAKE) experiment-robustness DATA_DIR=$(DATA_DIR) RESULTS_DIR=$(RESULTS_DIR)
experiment-robustness:
	mkdir -p $(RESULTS_DIR)/v9_isolated_parts
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_v3_sensitivity.py --data $(DATA_DIR)/BindingDB_Kd.csv --output $(RESULTS_DIR)/v3_sensitivity_seed17.json --seed 17
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_v3_shift_stress.py --data $(DATA_DIR)/BindingDB_Kd.csv --output $(RESULTS_DIR)/v3_shift_stress_seed17.json --seed 17
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_v3_semantic_baselines.py --data $(DATA_DIR)/BindingDB_Kd.csv --output $(RESULTS_DIR)/v3_semantic_baselines_seed17.json --seed 17
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_v3_scalability.py --data $(DATA_DIR)/BindingDB_Kd.csv --output $(RESULTS_DIR)/v3_scalability_seed17.json --seed 17
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_v3_canonicalization_edges.py --output $(RESULTS_DIR)/v3_canonicalization_edges.json
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_v4_review_suite.py --output $(RESULTS_DIR)/v4_review_suite.json
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_v5_review_suite.py --output $(RESULTS_DIR)/v5_review_suite.json
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_v7_review_suite.py --output $(RESULTS_DIR)/v7_review_suite.json
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_v8_robustness_suite.py --output $(RESULTS_DIR)/v8_robustness_suite.json
	@for s in proxy_and_er noisy_oracle anytime_calibration canonicalization_conflicts natural_target_drift dbms_concurrency official_baseline_registry; do \
		PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_v9_review_suite.py --bindingdb-data $(DATA_DIR)/BindingDB_Kd.csv --output $(RESULTS_DIR)/v9_isolated_parts/$$s.json --only $$s || exit 1; \
	done
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/assemble_v9_review_suite.py --parts-dir $(RESULTS_DIR)/v9_isolated_parts --output $(RESULTS_DIR)/v9_review_suite.json --seed 17 --bindingdb-data $(DATA_DIR)/BindingDB_Kd.csv
	PYTHONPATH=$(PYTHONPATH_AHR) $(PYTHON) experiments/run_v6_review_suite.py --results-dir $(RESULTS_DIR) --output $(RESULTS_DIR)/v6_review_suite.json
verify-results:
	PYTHONPATH=src $(PYTHON) scripts/verify_reported_numbers.py --results $(FROZEN_RESULTS)
verify-rerun:
	PYTHONPATH=src $(PYTHON) scripts/verify_reported_numbers.py --results $(RESULTS_DIR) --keep-going
