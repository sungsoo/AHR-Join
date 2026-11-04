# AHR-Join: Contract-Certified Approximate Hyper-Relational Joins

Artifact for the paper *AHR-Join: Contract-Certified Approximate Hyper-Relational Joins for AI Scientists in
Drug Discovery* (ICDE 2027 submission). It contains the operator implementation, every experiment behind the
paper, the result files from which every number and table body in the paper is generated, the workload hashes,
and a one-command reproduction kit. `docs/paper_numbers.csv` lists every number that appears in the paper with
the result file and field it comes from.

## What reproduces what

Script names keep their development-time prefixes (`run_v3_*`, `run_v9_*`) because the result file names
depend on them. The table maps each part of the paper to its script and result file.

| Paper element | Script (`code/experiments/`) | Result (`results/`) |
|---|---|---|
| Table: mixed-perturbation benchmark (Sec. V-B) | `run_v2_mixed_benchmark.py` | `v2_mixed_benchmark.json`, `v2_mixed_parts/` |
| Tautomer composition (Sec. V-A) | `run_v3_tautomer_composition.py` | `v3_tautomer_composition.json` |
| Table: stereo-loss workload, five seeds (Sec. V-B) | `run_multiseed.py` (calls `run_bindingdb_ahr_join.py`) | `final_multiseed_summary.json`, `raw/multiseed/` |
| Connectivity-key baseline and stereo-ambiguity set (Sec. V-B) | `run_v2_stereo_baselines.py` | `v2_stereo_baselines.json` |
| Table: scale profile (Sec. V-B) | `run_v3_scalability.py` | `v3_scalability_seed17.json` |
| Reduced semantic-cascade comparison (Sec. V-B) | `run_v3_semantic_baselines.py` | `v3_semantic_baselines_seed17.json` |
| ER / 3D proxy controls (Sec. V-B), natural drift (V-C), noisy oracle and budget caps (V-D), SQLite and concurrency (V-E) | `run_v9_review_suite.py --only <section>` | `v9_isolated_parts/*.json`, `repeats/dbms_r*.json` |
| Contract sensitivity (Sec. V-C) | `run_contract_sensitivity.py` | `final_contract_sensitivity.json` |
| Operating-point sensitivity (Sec. V-C) | `run_v3_sensitivity.py` | `v3_sensitivity_seed17.json` |
| Exchangeability stress and recalibration (Sec. V-C) | `run_v3_shift_stress.py` | `v3_shift_stress_seed17.json` |
| Calibration size and ambiguity-only shift (Sec. V-C), verify-all cost (V-D), multiplicity and qualifier noise (V-E) | `run_v8_robustness_suite.py` | `v8_robustness_suite.json` |
| Public cross-reference safety stress (Sec. V-D); precision audit (V-B) | `run_v6_review_suite.py` | `v6_review_suite.json` |
| Kernel speed-up profile (Sec. V-B, V-E) | `run_v5_review_suite.py` | `v5_review_suite.json` |
| DAVIS--BindingDB natural overlap (Sec. V-D) | `run_davis_bindingdb_cross_source.py` | `cross_source_seed17.json` |
| WD50K qualifier value (Sec. V-D) | `run_wd50k_qualifier.py` (via `run_multiseed.py`) | `raw/multiseed/wd50k_*.json` |
| Ablations and provenance (Sec. V-E) | `run_ablation_suite.py`, `run_provenance_ablation.py` | `ablation_seed17.json`, `provenance_seed17.json` |
| Canonicalization conflicts (Sec. V-E) | `run_v3_canonicalization_edges.py`, `run_v9_review_suite.py --only canonicalization_conflicts` | `v3_canonicalization_edges.json`, `v9_isolated_parts/canonicalization_conflicts.json` |
| Every number and table body in the paper | `tools/make_paper_numbers.py` | `docs/paper_numbers.csv` (value and source of each number) |
| Check that the paper's numbers follow from `results/` | `make numbers` | -- |

All workloads are generated from the seed only (seeded atom renumbering, stable sorts), so the same seed gives
byte-identical workloads on macOS and Linux; each result file records its workload SHA-256.

## Quick start (Apple Silicon macOS, Python 3.12)

```bash
git clone https://github.com/sungsoo/AHR-Join.git && cd AHR-Join
shasum -a 256 -c SHA256SUMS --quiet  # optional: verify the files
bash reproduce/run_all.sh          # 00 preflight ... 08 report; writes only to ../runs/<run-id>/
```

The kit pins every Python dependency (`requirements-repro.txt`), downloads the public benchmarks with SHA-256
checks, reruns all experiments (about 4 minutes on an Apple M5 Max), compares every deterministic value with
`results/`, and writes `RUN_REPORT.md`.

Manual route:

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-repro.txt && pip install --no-deps -e code   # installs ahr-join-artifact (import name: txagentrag)
make -C code download-data                       # -> ../data/public
make -C code experiment-main RESULTS_DIR=../../runs/manual/results
python tools/compare_runs.py --frozen results --rerun ../runs/manual/results --out ../runs/manual/report
make numbers                                     # regenerate the paper's numbers and compare with docs/
```

## Layout

| Path | Content |
|---|---|
| `code/src/txagentrag/join/` | AHR-Join operator: identity chain with connectivity tier, qualifier blocking, residual-scope fixed-sequence calibration, verification modes |
| `code/src/txagentrag/kg/`, `code/src/txagentrag/rag/` | HxBioKG fact store and hyper-relational retriever used for provenance experiments |
| `code/experiments/` | Every experiment in the paper |
| `code/scripts/` | Data download with hash checks, verification of the reported numbers |
| `code/tests/` | Unit tests |
| `tools/` | Paper-number generation, run comparison, workload digests, system information |
| `reproduce/` | Stage scripts 00-08 for one-command reproduction |
| `results/` | Result files behind the paper (Apple M5 Max run) |
| `docs/paper_numbers.csv` | Every number in the paper, its value, and the result field it comes from |

## Data

Public benchmarks are downloaded at run time and are not redistributed: TDC BindingDB_Kd and DAVIS (GitHub mirror,
SHA-256 pinned in `code/scripts/download_public_benchmarks.py`) and WD50K(100) statements (StarE repository).

## License

Code and documentation: MIT (`LICENSE`).
Third-party notices: `THIRD_PARTY_NOTICES.md`. Public benchmarks keep their own licenses and are not redistributed.
