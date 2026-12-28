# AHR-Join: certified recall after exact keys in entity resolution

Code, locked experiment plans and result files for the manuscript *When Overall Recall Guarantees Miss the Hard Records:
Certified Recall After Exact Keys in Entity Resolution*.

AHR-Join resolves records with exact identity keys first. It then samples the residual, selects the candidates to verify so that
recall on it is certified to reach the target: either by **one cut** through a fixed order of all candidate pairs (recommended; it always yields a certificate), or by the smallest of a **list of
limits** on the candidates per query (it may refuse and then withholds the approximate matches).
The paper also shows when a target on the whole result hides a failure on the hard records. If keys resolve a share p of the matchable records, a result with an overall recall between g and g + (1 - g) p meets the target g but misses it on the rest. Better keys widen this *window*.

## What produces what

| Part of the paper | Folder in `code/experiments/` | Results |
|---|---|---|
| **Delivered recall** in Tables S4, S6, S8, S30, S40 and Fig. S2; Tables S10 to S12, S16, S17, S24 and S31 (SUPG on the residual, sample sizes, oracle errors) | `delivered` | `results/delivered` |
| Fig. S2, Tables S4 to S6, S15, S22, S30, Fig. S1 (limits, calls, recall of the limit; experiment 6) | `r_confirm` | `results/r_confirm` |
| Table S40, natural pairs of sources with the first key, and Table S8 (experiment 7) | `n_confirm` | `results/n_confirm` |
| Table S41, higher overall targets, and Tables S13 and S23 (experiment 8) | `g_confirm` | `results/g_confirm` |
| Table S30 (rows marked with a dagger), Tables S14 and S22, more plausible tautomers and changed statement values (experiment 9) | `t_confirm` | `results/t_confirm` |
| **Skeleton similarity and key, contract fields, three rules for n, model numbers** (Table S30, row with a double dagger; last row of Table S40; Tables S18 to S21; experiment 10) | `s_confirm` | `results/s_confirm` |
| **TF-IDF and character trigrams on the natural pairs** (Table S29; experiment 11) | `u_confirm` | `results/u_confirm` |
| **Natural pairs after a further key, with an embedding and a learned score** (Sections 5.2 and 5.4, Tables S33 and S34; experiment 12) | `v_confirm` | `results/v_confirm` |
| **The window** at three targets, SUPG with an overall target, the learned score with a lower floor (Tables S35 to S37; experiment 13) | `x_confirm` | `results/x_confirm` |
| **One further key, SUPG with an overall target and on the residual, higher targets, larger sample** (Sections 5.2 and 5.4, Tables 2 and 3, Fig. 2, Tables S38, S39 and S43; experiment 14) | `y_confirm` | `results/y_confirm` |
| **Proposition 3, BARGAIN, a perfect score, one label budget for both keys** (Section 5.2, Table 1, Table S42; experiment 15) | `z_confirm` | `results/z_confirm` |
| **One cut through a fixed order, Proposition 4, five label budgets of BARGAIN** (Sections 3.7 and 5.4, last column of Table 1, first AHR-Join row of Table 2, Table S44; experiment 16) | `q_confirm` | `results/q_confirm` |
| **Outside the guarantee, the price of the further key, one cut with an oracle that errs** (Sections 5.4 and 5.6, Tables S45 to S47; descriptive, after all plans) | `z_confirm/code/dense_z_confirm.py`, `q_confirm/code/errors_q_confirm.py` | `results/z_confirm/dense.json`, `results/q_confirm/errors.json`, `results/q_confirm/more.json` |
| **The same records behind both keys, all residual partners, the price of the target alone, the exact quantile** (Sections 5.2 and 5.4, Tables S49 and S50, Section S12; descriptive, after all plans) | `q_confirm/code/same_records.py`, `q_confirm/code/every_partner.py`, `y_confirm/code/check_quantile.py` | `results/q_confirm/same_records.json`, `results/q_confirm/every_partner.json`, `results/y_confirm/quantile_check.json` |
| **Negative bounds in the formulas of SUPG** (Section 5.2, Section S21; descriptive, after all plans) | `z_confirm/code/negative_bounds.py` | `results/z_confirm/negative_bounds.json` |
| Checks: SUPG against the original program; the engine with one cut against a literal program | `z_confirm/code/check_supg_natural.py`, `q_confirm/code/check_engine_cut.py` | `results/z_confirm/supg_check.json`, `results/q_confirm/engine_check.json` |
| Tautomer key on all records, planned comparison (Table S30, row of the tautomer key; Section S6), oracle errors (Table S3), qualifiers (experiment 5) | `w_confirm` | `results/w_confirm` |
| Final recall against survival, BARGAIN test (experiment 2) | `k_confirm` | `results/k_confirm` |
| Scope and procedure of the test (experiment 1) | `c1_confirm` | `results/c1_confirm` |
| Tables S25, S26 and S32: identity keys, the complete engine, nine DAVIS molecules; tautomer key split by identifiability (Table S30); counts of the workloads (Section S4) | `key_baselines` | `results/key_baselines` |
| Table S7 (SUPG; experiment 3) | `b_confirm` | `results/b_confirm` |
| Table S9 (Splink, Dedupe, similarity order; experiment 4) | `b2_confirm` | `results/b2_confirm` |
| Numerical checks of Proposition 1, of the condition on tolerated failures, of the rules for n and of the printed bound; bias of the estimated residual share (Section 3.2: `python check_share.py --output share.json`) | `proof_checks` | `results/proof_checks` |

Each `*_confirm` folder holds the plan (`plan.toml`) and its hash (`plan.lock.json`), fixed before the new seeds ran.
Plans 1 to 5 are in Korean; `PLANS_EN.md` translates their hypotheses and criteria. Supplementary Table S1 gives the
outcomes. `python code/scripts/verify_plan_locks.py` checks all hashes: plans 7 and 11 to 16 hash the file `plan.toml`, the others the parsed plan as JSON
with sorted keys. `run_engine_rows.py` runs the complete engine; the other folders compute scores and ranks once and
evaluate all policies on them. `check_engine.py` in `r_confirm` and `n_confirm`, and `--mode check` in `k_confirm` and
`w_confirm`, compare this runner with the released engine; all agree. The files in `results/engine_checks/round16` come from the
engine of this release, and `engine_files.json` lists the hash of each of its modules; the number generator stops if a module here differs.
(This repository leaves out modules that the paper does not use, so a hash over the whole folder differs.) The largest comparisons come from
`python code/experiments/delivered/check_engine_large.py --data DATA --pairs PAIRS --output FILE` (about 20 minutes, up to 0.6 GB). Result files
that carry an older code hash were made before later changes to the engine, which concern refusal, status fields, warnings, checks of the input and the
sample-size rule. The repeated checks show that these changes left the reported numbers as they were.

**Known limits of the engine.** (1) Calibration does not repeat a question, but execution may ask again about a loose link that the oracle has
already rejected (rare; every call is counted). The comment "no pair is asked about twice" in `engine.py` holds for calibration only. (2) The loose key of
statements cuts the main triple at the first hyphen, so a value such as "Jean-12" can cost extra calls; it never adds a wrong link. We left the
code as it is, because the hashes above tie the reported numbers to exactly these files. (3) **The block field must be called `target`.** `qualifier_keys`
accepts other names, but blocks are then not formed: every query is compared with all records, and a query without a block value is matched instead of getting an
empty block with a warning. (4) **Remove molecule records without a structure, or give each a unique marker.** Two records whose representation is empty, or
the same placeholder such as `N/A`, are linked as `raw_exact` without a question to the oracle if the block holds one such record, and no certificate covers this
error. The statement adapter guards against it. (5) The contract hash covers the fields of the contract and `config_label` of the canonicalizer, not its code.
**A canonicalizer of your own must set `config_label`**, with a new value for each change of similarity or keys; without it nothing in the hash tells two of them
apart. The skeleton variant of experiment 10 replaces functions at run time and is *not* covered by the hash; its locked plan names it.

**What the certificate says.** `trace.recall_lower_bound` is the statistic of the last test that passed, not a 95% lower bound on the recall of the
selected limit: the limit is chosen with the same sample. The certificate promises the target `gamma` and nothing more.
**Seeds.** Draw `seed` at random for every batch, store it with the contract before the batch is seen, and do not repeat a refused run with another seed.

`n_confirm/plan_changes.md` and `t_confirm/plan_changes.md` each describe a bug that was fixed after the first run; both outputs are kept (`results/n_confirm/before_year_fix/`, `results/t_confirm/before_loader_fix/`). In two `env.txt` files a local path
was replaced by `<workspace>`.

`delivered` repeats the seeds and samples of plans 2, 5, 6 and 7 and counts the partners that calibration has found, which
the runners of these plans leave out. `compare_delivered.py` checks that everything else equals the stored results
(one seed of plan 2 needs one oracle call less in some policies; all recalls are equal).
The plans were locked with a hash before the runs (plans 1 to 4 approved by the author, plans 5 to 16 locked by the AI assistant under a general instruction; the author has checked and adopted the outcomes of plans 4 to 16 and the later descriptive computations, see `results/*/adoption.json`); they were not deposited with a registry.

`JoinContract()` keeps older defaults of the library. Use `residual_contract()` for the contract of the paper.

## Try it without any download

```bash
PYTHONPATH=code/src python code/scripts/example_synthetic.py      # a synthetic batch: a certificate, a refusal, a higher target; a few seconds
```

## Reproduce

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-repro.txt                                 # RDKit version matters; all runs except Splink and Dedupe
python -m pytest -q code/experiments/w_confirm/code                   # unit tests of the main experiment
PYTHONPATH=code/src python -m pytest -q code/tests                    # engine tests, refusal included
python tools/make_ins_numbers.py --results results --out /tmp/numbers # must equal docs/paper_numbers
```

`code/scripts/download_public_benchmarks.py` fetches BindingDB, DAVIS and WD50K with hash checks. `DATA` below is that folder and `CSV` its
`BindingDB_Kd.csv`; `PAIRS` holds the natural pairs (end of this section). Plan 5, for example:

```bash
cd code/experiments/w_confirm/code
python run_w_confirm.py --mode check --data DATA --output check.json
python run_w_confirm.py --mode statements --data DATA --check-file check.json --output statements.json
python run_w_confirm.py --mode chemistry  --data DATA --check-file check.json --output chemistry.json
python analyze_w_confirm.py statements.json chemistry.json --output judgement.json
```

Tables S25, S26 and S32, and the workload counts (a few minutes each):

```bash
cd code/experiments/key_baselines
python run_engine_rows.py --data CSV --output engine_rows.json          # rows of AHR-Join, skeleton key, three candidates checked
python run_key_baselines.py --data CSV --output result.json             # keys alone, block scans
python run_key_rules.py --data CSV --output key_rules.json              # links of one loose key confirmed
python run_tautomer_split.py --data CSV --output tautomer_split.json
python run_released_preset.py --data CSV --output released_preset.json  # AHR-Join with loose keys confirmed before calibration
python run_natural_pairs.py --data DATA --out natural_pairs.json        # structures with the same PubChem identifier
python run_natural_other.py --data DATA --out natural_other.json        # DAVIS molecules without one
python run_workload_counts.py --data CSV --output workload_counts.json
```

Experiments 1 and 2:

```bash
cd code/experiments/c1_confirm/code
python run_c1_confirm.py --mode confirm --code ../../.. --data CSV --output c1.json && python analyze_c1_confirm.py c1.json --output judgement.json
cd ../../k_confirm/code
python run_k_confirm.py --mode check --data CSV --output check.json
python run_k_confirm.py --mode confirm --data CSV --check-file check.json --output k.json && python analyze_k_confirm.py k.json --output judgement.json
```

Experiments 3 and 4 (Tables S7 and S9) train Splink and Dedupe and need a second environment, because these tools ask for newer packages (numpy 2.5.5):

```bash
python3.12 -m venv .venv-tools && .venv-tools/bin/pip install -r code/experiments/b_confirm/code/requirements-tools.txt
cd code/experiments/b_confirm/code                                      # b2_confirm works the same way, with run_b2_confirm.py --mode reproduce, check, gates, confirm
python run_b_confirm.py --mode reproduce --data CSV --output g1.json
python gate_supg.py --data CSV --supg FOLDER_OF_THE_PUBLIC_SUPG_CODE --output g2.json
python run_b_confirm.py --mode dry --data CSV --tool-python TOOLS/bin/python --output g4.json
python run_b_confirm.py --mode gates --data CSV --records g1.json g2.json g4.json --output gates.json
python run_b_confirm.py --mode confirm --data CSV --tool-python TOOLS/bin/python --gates gates.json --output b.json
python analyze_b_confirm.py b.json --output judgement.json
```

Experiment 10 (the full chemistry file takes longest):

```bash
cd code/experiments/s_confirm/code
python run_s_confirm.py --mode confirm --part natural --data PAIRS --output OUT10/natural.json
python run_s_confirm.py --mode confirm --part fields --data DATA --output OUT10/fields.json       # also: chemistry, full, forms
python analyze_s_confirm.py OUT10
python check_engine_skeleton.py --data DATA --output skeleton_engine_check.json    # engine against runner with the skeleton similarity and key
python count_skeleton_fallback.py --data CSV --output skeleton_fallback.json      # structures without a skeleton fingerprint (Section S4)
```

Experiment 11 (a few minutes with 8 processes; it first repeats the natural cases of experiment 10 and compares):

```bash
cd code/experiments/u_confirm/code
python run_u_confirm.py --data PAIRS --reference ../../../../results/s_confirm/natural.json --output OUT11/natural.json
python analyze_u_confirm.py OUT11
```

Experiment 12 (about 6 minutes, most of it for the embedding):

```bash
cd code/experiments/v_confirm/code
mkdir OUT12 && python run_v_confirm.py --data PAIRS --work WORKFOLDER --profiles OUT12/profiles.npz --output OUT12/natural.json
python analyze_v_confirm.py OUT12                                       # verdicts against the locked criteria
python describe_v_confirm.py OUT12                                      # after the verdicts: overall target with the conversion of BaS
```

The first step needs macOS with the Swift compiler, because the embedding ships with the system (`embed.swift`); another version of macOS may bring another model. The similarity files that experiments 15 and 16 read are written by this step as well; they are too large for this repository, so these experiments cannot be repeated without macOS. The policies of experiment 14 except SUPG, and all numbers and tables, need no such file.
Without `--data` and `--work` the runner starts from the stored ranks (`results/v_confirm/profiles.npz`, no source text) and repeats all samples and verdicts on any system in under a minute:
`python run_v_confirm.py --profiles ../../../../results/v_confirm/profiles.npz --output OUT12/natural.json`.

Experiment 13 starts from these stored ranks:

```bash
cd code/experiments/x_confirm/code
python run_x_confirm.py --profiles ../../../../results/v_confirm/profiles.npz --output OUT13                                 # window, risk, SUPG; no source files needed
python run_x_confirm.py --profiles ../../../../results/v_confirm/profiles.npz --data PAIRS --work WORKFOLDER --output OUT13  # also the learned score with floor .01 (about 9 minutes, macOS)
python analyze_x_confirm.py OUT13                                       # verdicts against the locked criteria
python describe_x_confirm.py --profiles ../../../../results/v_confirm/profiles.npz --data PAIRS --output OUT13/supg_similarity.json   # after the verdicts: SUPG with the similarity as proxy
cd ../../y_confirm/code
python run_y_confirm.py --profiles ../../../../results/y_confirm/profiles.npz --output OUT14        # experiment 14: all policies except SUPG; no source files needed
python run_y_confirm.py --data PAIRS --work WORKFOLDER14 --output OUT14                              # everything (macOS)
python analyze_y_confirm.py OUT14                                       # verdicts against the locked criteria
cd ../../z_confirm/code
python run_z_confirm.py --profiles ../../../../results/y_confirm/profiles.npz --work WORKFOLDER14 --output OUT15   # experiment 15 (needs the similarities that the line above wrote)
python analyze_z_confirm.py OUT15
cd ../../q_confirm/code
python run_q_confirm.py --profiles ../../../../results/y_confirm/profiles.npz --work WORKFOLDER14 --output OUT16   # experiment 16 (about 4 minutes)
python analyze_q_confirm.py OUT16                                       # verdicts against the locked criteria
python more_q_confirm.py --profiles ../../../../results/y_confirm/profiles.npz --work WORKFOLDER14 --output OUT16  # after the verdicts: 2,000 further samples per case and the exact probability of Proposition 4
python errors_q_confirm.py --profiles ../../../../results/y_confirm/profiles.npz --work WORKFOLDER14 --output OUT16  # after the verdicts: one cut and the list with an oracle that errs (Table S47)
python check_engine_cut.py --data PAIRS --output engine_check.json    # the released engine with one cut against a separate literal program, complete joins of three natural pairs
cd ../../z_confirm/code
python dense_z_confirm.py --profiles ../../../../results/y_confirm/profiles.npz --work WORKFOLDER14 --output OUT15   # after the verdicts: BARGAIN with beta = .02 (Tables 2 and S45)
python check_supg_natural.py --supg SUPG_SOURCE --profiles ../../../../results/y_confirm/profiles.npz --work WORKFOLDER14 --output supg_check.json  # our SUPG against the original program (stanford-futuredata/supg, commit cff4e7e)
```

The checks of the proofs: `cd code/experiments/proof_checks`, then `python check_hypergeometric.py --output hypergeometric.json` and
`python check_round16.py --output round16.json`.

The limits, calls and wrong certificates of the main tables come from `r_confirm` (about 6 minutes for A, B and the statements and 16 for the full file with 6
processes on an 18-core laptop) and `n_confirm` (under a minute):

```bash
cd code/experiments/r_confirm/code
python run_r_confirm.py --mode confirm --part statements --data DATA --output statements.json   # also: chemistry, full
python analyze_r_confirm.py FOLDER_WITH_THE_THREE_FILES
python check_engine.py --data DATA --output engine_check.json                                    # about 2 minutes
cd ../../n_confirm/code
python run_n_confirm.py --data PAIRS --output n_confirm.json
python analyze_n_confirm.py n_confirm.json --output judgement.json
```

Experiments 8 and 9 (about 10 to 20 minutes each with 6 processes; the statements take under a minute):

```bash
cd code/experiments/g_confirm/code
python run_g_confirm.py --mode confirm --part statements --data DATA --output OUT8/statements.json   # also: chemistry, full, natural (--data PAIRS)
python analyze_g_confirm.py OUT8
cd ../../t_confirm/code
python run_t_confirm.py --mode confirm --part statements --data DATA --output OUT9/statements.json   # also: chemistry, natural_forms
python analyze_t_confirm.py OUT9
```

Delivered recall, the wider SUPG comparison and the oracle errors (Tables S10 to S12, S16, S17, S24 and S31):

```bash
cd code/experiments/delivered
python run_delivered.py --part chemistry --data DATA --output OUT/chemistry.json   # also: natural (--data PAIRS), k, statements, full, w_statements, w_chemistry, tautomer
python run_more.py --part statements --data DATA --output OUT/more_statements.json # also: natural (--data PAIRS), full
python run_choices.py --data DATA --pairs PAIRS --output OUT/choices.json         # larger samples for higher targets, SUPG with the similarity as proxy; --part scholar100 for DBLP-Scholar with n = 100, --part acm for more sizes on DBLP-ACM; about 30 minutes with 12 processes
python describe_scholar_key.py --pairs PAIRS --output OUT/scholar_key.json       # the title as a stronger key on DBLP-Scholar
python run_errors.py --data DATA --output OUT/errors.json
python run_bounds.py --data PAIRS --statements DATA --output OUT/bounds.json
python compare_delivered.py --results ../../../results --delivered OUT
```

`results/n_confirm/natural_keys.json` (other exact keys on DBLP-ACM) comes from `n_confirm/code/describe_keys.py`.

`PAIRS` holds the public files of the DeepMatcher collection (https://github.com/anhaidgroup/deepmatcher/blob/master/Datasets.md):
`dblp_acm/raw`, `amazon_google/raw` and `abt_buy/raw` with the unpacked raw data, and `dblp_scholar` with the processed tables.
`results/n_confirm/data_SHA256SUMS.txt` lists the hashes of the downloads. We found no licence statement for these files
and do not redistribute them.

## Use the contract of the paper

```python
from txagentrag.join import AHRJoinEngine, residual_contract

contract = residual_contract(qualifier_keys=("target",))                 # n follows the estimated number of partners, no cap on verification
contract = residual_contract(sample_divisor=0)                           # always n = 100
contract = residual_contract(max_limit=10)                               # certify at most 10 candidates per query, or refuse
result = AHRJoinEngine(contract).join(left, right, oracle=oracle)        # result.trace.certificate_status

from txagentrag.join.cut import OneCutJoinEngine                         # one cut through score / sqrt(place) instead of a list of limits
result = OneCutJoinEngine(residual_contract()).join(left, right, oracle=oracle)   # no refusal; always a certificate or "exhaustive"
```

`JoinContract()` without arguments keeps older defaults of the library (survival instead of final recall, thresholds down to
.75, approximate matches not all verified). The statements of the paper hold for `residual_contract` only. If you calibrate
on a separate sample, `trace.certificate_scope` says `separate_sample`: the guarantee of the paper covers the batch that was
sampled.
