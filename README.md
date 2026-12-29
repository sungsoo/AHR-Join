# AHR-Join: certified recall after exact keys in entity resolution

Code, locked experiment plans and result files for the manuscript *When Overall Recall Guarantees Miss the Hard Records:
Certified Recall After Exact Keys in Entity Resolution*.

AHR-Join resolves records with exact identity keys first. It then samples the residual, selects the candidates to verify so that
recall on it is certified to reach the target: either by **one cut** through a fixed order of all candidate pairs (recommended; it always yields a certificate), or by the smallest of a **list of
limits** on the candidates per query (it may refuse and then withholds the approximate matches).
The paper also shows when a target on the whole result hides a failure on the hard records. If keys resolve a share p of the matchable records, a result with an overall recall between g and g + (1 - g) p meets the target g but misses it on the rest. Better keys widen this *window*.

## What produces what

Numbers with S refer to the supplement of the paper, numbers with R to `docs/stress_tests.pdf`, a report on stress tests with generated differences; no claim of the paper rests on it.

| Part of the paper | Folder in `code/experiments/` | Results |
|---|---|---|
| **Delivered recall** in Tables S13, R1, R5, R7 and R9 and Fig. R2; Tables R2, R11, R12, R13, R17, R18 and R25 (SUPG on the residual, sample sizes, errors of the verifier) | `delivered` | `results/delivered` |
| Fig. R2, Tables R1, R5, R6, R7, R16 and R23, Fig. R1 (limits, calls, recall of the limit; experiment 6) | `r_confirm` | `results/r_confirm` |
| Table S13, natural pairs of sources with the first key, and Table R9 (experiment 7) | `n_confirm` | `results/n_confirm` |
| Table S14, higher overall targets, and Tables R14 and R24 (experiment 8) | `g_confirm` | `results/g_confirm` |
| Table R1 (rows marked with a dagger), Tables R15 and R23, more plausible tautomers and changed statement values (experiment 9) | `t_confirm` | `results/t_confirm` |
| **Skeleton similarity and key, contract fields, three rules for n, model numbers** (Table R1, row with a double dagger; last row of Table S13; Tables R19, R20, R21 and R22; experiment 10) | `s_confirm` | `results/s_confirm` |
| **TF-IDF and character trigrams on the natural pairs** (Table S5; experiment 11) | `u_confirm` | `results/u_confirm` |
| **Natural pairs after a further key, with an embedding and a learned score** (Sections 5.2 and 5.3, Tables S6 and S7; experiment 12) | `v_confirm` | `results/v_confirm` |
| **The window** at three targets, SUPG with an overall target, the learned score with a lower floor (Tables S8, S9 and S10; experiment 13) | `x_confirm` | `results/x_confirm` |
| **One further key, SUPG with an overall target and on the residual, higher targets, larger sample** (Sections 5.2, 5.3 and 6, Table S21, Fig. S1, Tables S11, S12 and S16; experiment 14) | `y_confirm` | `results/y_confirm` |
| **Proposition 3, BARGAIN, a perfect score, one label budget for both keys** (Section 5.2, Fig. 2, Tables S52 and S15; experiment 15) | `z_confirm` | `results/z_confirm` |
| **One cut through a fixed order, Proposition 4, five label budgets of BARGAIN** (Sections 3.7 and 5.3, last column of Table S52, first AHR-Join row of Table S21, Table S17; experiment 16) | `q_confirm` | `results/q_confirm` |
| **Free keys and a large residual** (Sections 5.2 and 5.3, columns "DBLP-Scholar, free keys" of Table 1, Fig. 2, rows "free" of Tables S52 and S53, Table S47, Section S18; experiment 17) | `h_confirm` | `results/h_confirm` |
| **Two local language models as the verifier and as the order** (Section 5.5, Table S29, Section S19; experiment 18) | `l_confirm` | `results/l_confirm` |
| **Outside the guarantee, the price of the further key, one cut with a verifier that errs** (Sections 5.2 to 5.5, rows BARGAIN-A of Table S21 and column "A" of Table S52, Tables S18, S19 and S20; descriptive, after plans 1 to 16) | `z_confirm/code/dense_z_confirm.py`, `q_confirm/code/errors_q_confirm.py` | `results/z_confirm/dense.json`, `results/q_confirm/errors.json`, `results/q_confirm/more.json` |
| **The same records behind both keys, all residual partners, the price of the target alone, the exact quantile** (Sections 5.3 and 6, Tables S22 and S23, Section S8; descriptive, after plans 1 to 16) | `q_confirm/code/same_records.py`, `q_confirm/code/every_partner.py`, `y_confirm/code/check_quantile.py` | `results/q_confirm/same_records.json`, `results/q_confirm/every_partner.json`, `results/y_confirm/quantile_check.json` |
| **Negative bounds in the formulas of SUPG** (Sections S16 and S17; descriptive, after plans 1 to 16) | `z_confirm/code/negative_bounds.py` | `results/z_confirm/negative_bounds.json` |
| **What one cut saves, BARGAIN-A and more budgets of SUPG, one cut in the engine on the large pair, other rules for the language models** (Sections 5.2 to 5.5, Table S53, rows BARGAIN-A of Table S47 and column "A" of Table S52, Tables S31, S32, S33, S34, S35 and S36, Section S20; descriptive, after plans 1 to 18; `variants.py` ran before plan 19 and suggested it) | `h_confirm/code/residual_costs.py`, `variants.py`, `notes.py`, `check_engine_free.py`, `l_confirm/code/rules.py` | `results/h_confirm/residual_costs.json`, `variants.json`, `notes.json`, `engine_large.json`, `results/l_confirm/rules.json` |
| **One score for the candidates, another for the order** (Sections 3.7, 5.3 and 5.5, Table 1, columns "two" of Table S53, Section S21; experiment 19). After the verdict, descriptive: `adaptive.py` (BARGAIN-A with five orders and five budgets, Tables S39 and S40), `below.py` (all residual partners, queries opened, spread of the costs, Table S41), `same_candidates.py` (language models and string similarities on the same candidates, Table S42), `fewest.py` (candidates above each floor, Table S43, and the score with the fewest candidates selecting, a rule that we do not recommend), `raised.py` (a higher target that covers the partners below the floor, Table S44). Before the plan: `explore_orders.py` (ten scores as the order, with and without the factor, on the first half) | `o_confirm` | `results/o_confirm` |
| **All settings taken over, a new domain** (Sections 5.1 to 5.4 and 6, columns "Movies" of Table 1, Fig. 2, rows "Movies" of Tables S52 and S53, Section S22, Tables S45, S46 and S47; experiment 20). After the verdict, descriptive: `coverage.py` (what shows a user that a score hides many partners below its floor), `original_bargain.py` (the released code of BARGAIN beside ours on nine tasks, Table S48) and `region.py` (why they differ on one of them) | `m_confirm` | `results/m_confirm` |
| **What the floor hides, a comparison field by field, a pilot** (Section 5.4, Section S23, Tables S49 and S50; experiment 21). After the verdict, descriptive: `floors.py` (other floors for titles alone and by field, Table S51; computed with the reference links known) | `f_confirm` | `results/f_confirm` |
| **A procedure with a pilot of 30 partners that chooses among seven ways to select candidates, then one cut** (Sections 3.7 and 5.4, Table 2 "Pilot chooses", Section S25, Tables S54 and S55; experiment 22) | `e_confirm` | `results/e_confirm` |
| **Rankings in turn: one cut for all partners that any ranking holds (Proposition 5)**, what the choice by a pilot costs (Section 5.4, Tables 2 and S56; descriptive, after the verdicts of plan 22) | `e_confirm/code/whole_list.py`, `e_confirm/code/check_whole_list.py` | `results/e_confirm/whole_list.json`, `independent_whole_list.json`, `engine_whole_list.json` |
| The cheapest complete search that a user could pick who knew the links (Section S25, last column of Table S56; descriptive). It replaces the field "cheapest check in hindsight" of `whole_list.json`, whose search left out the scores on the whole record except the learned one and tried title, name and field floors from .4 upwards only, and so missed cheaper searches | `e_confirm/code/hindsight.py` | `results/e_confirm/hindsight.json` |
| Pairs that one cut through the common order selects, against single rankings (Sections 3.7 and 5.4, Table S58; descriptive). The field "largest ratio of selected pairs" in `whole_list.json` compares depths at five marks only; the paper no longer uses it | `e_confirm/code/turns.py` | `results/e_confirm/turns.json` |
| Six label budgets for SUPG and BARGAIN-U with two scores (Section 5.3, Table S57; descriptive) | `e_confirm/code/budgets.py` | `results/e_confirm/budgets.json` |
| Checks: SUPG against the original program; the engine with one cut against a literal program | `z_confirm/code/check_supg_natural.py`, `q_confirm/code/check_engine_cut.py` | `results/z_confirm/supg_check.json`, `results/q_confirm/engine_check.json` |
| Tautomer key on all records, planned comparison (Table R1, row of the tautomer key; Section R5), errors of the verifier (Table R4), qualifiers (experiment 5) | `w_confirm` | `results/w_confirm` |
| Final recall against survival, BARGAIN test (experiment 2) | `k_confirm` | `results/k_confirm` |
| Scope and procedure of the test (experiment 1) | `c1_confirm` | `results/c1_confirm` |
| Tables R3, R26 and R27: identity keys, the complete engine, nine DAVIS molecules; tautomer key split by identifiability (Table R1); counts of the workloads (Section S3) | `key_baselines` | `results/key_baselines` |
| Table R8 (SUPG; experiment 3) | `b_confirm` | `results/b_confirm` |
| Table R10 (Splink, Dedupe, similarity order; experiment 4) | `b2_confirm` | `results/b2_confirm` |
| Numerical checks of Proposition 1, of the condition on tolerated failures, of the rules for n and of the printed bound; bias of the estimated residual share (Section 3.2: `python check_share.py --output share.json`) | `proof_checks` | `results/proof_checks` |

**Names.** Plans, programs and result files say "BARGAIN" or "beta = 0" for the variant that the paper calls BARGAIN-U (uniform sample), and "beta = .02" for BARGAIN-A (the adaptive sample that its authors propose).
Comments in programs, locked plans and result files may use the section and table numbers of earlier versions of the paper; the table above uses the current ones.
Plan 14 calls the risk of a list of limits "Proposition 2(b)"; the paper now gives it in Supplementary Section S5.

Each `*_confirm` folder holds the plan (`plan.toml`) and its hash (`plan.lock.json`), fixed before the new seeds ran.
Plans 1 to 5 are in Korean; `PLANS_EN.md` translates their hypotheses and criteria. Supplementary Table S1 gives the
outcomes. `python code/scripts/verify_plan_locks.py` checks all hashes (plan 17 was locked twice, see its lock file; so was plan 16, first with sha256 `7f5728902d761c42676f91bd220512eda7296ebf982b9dbee129d7277ce94617`, seven seconds before the final lock and before any run: in the comment on the exploration "ratio .45 to .96" became "ratio .47 to .96"): plans 7 and 11 to 22 hash the file `plan.toml`, the others the parsed plan as JSON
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
The plans were locked with a hash before the runs (plans 1 to 4 approved by the author, plans 5 to 22 locked by the AI assistant under a general instruction; the author has checked and adopted the outcomes of plans 4 to 22 and the later descriptive computations with them, among them the comparison with the released code of BARGAIN, see `results/*/adoption.json`); they were not deposited with a registry.

**What is reported.** Table S1 lists every hypothesis of every plan with its outcome, supported or not, and each result file is here. Of those that failed, Section 5 of the paper names two and Section 6 nine; Table S1 has them all. For plans 17 to 19 the author asked the assistant to build the text only on the results that support the hypotheses, and Section 5 follows this request; their three failed hypotheses are therefore in Section 6 and in Table S1. Three `adoption.json` files (`h_confirm`, `l_confirm`, `o_confirm`) mention the request. The adoption records quote short replies of the author in Korean: "확인했고 모두 채택" means "checked, and all adopted", "확인했고 채택" "checked and adopted". The records of plans 4 and 5 (`b2_confirm`, `w_confirm`) also hold Korean remarks of the assistant. In English: the author did not adopt each result one by one at first; after the report of the results the author asked the assistant to work in the review comments without further questions, and the assistant took the adoption of the results to be part of this mandate; the author can reverse it. (The author checked and adopted them later, as the same files say.) The rule that splits the budget by rank was chosen after the results of `b_confirm`; the record asks to state this as a limit of the manuscript, and it now stands in the stress-test report. The unsupported H3 of plan 5 was to stay in the manuscript; it now stands in Table S1. The means of H1, H4 and H5 were recomputed from the result files and agree. The record of plan 3 (`b_confirm`) says in Korean that H3 and H4 met their locked criteria but were held back, because a later analysis showed that the size of the difference depends much on the planned way to spend the budget, and that H2 is reported as not supported; see the note to Table S1.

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

Tables R3, R26 and R27, and the workload counts (a few minutes each):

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

Experiments 3 and 4 (Tables R8 and R10) train Splink and Dedupe and need a second environment, because these tools ask for newer packages (numpy 2.5.5):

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
python count_skeleton_fallback.py --data CSV --output skeleton_fallback.json      # structures without a skeleton fingerprint (Section S3)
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
python errors_q_confirm.py --profiles ../../../../results/y_confirm/profiles.npz --work WORKFOLDER14 --output OUT16  # after the verdicts: one cut and the list with a verifier that errs (Table S20)
python check_engine_cut.py --data PAIRS --output engine_check.json    # the released engine with one cut against a separate literal program, complete joins of three natural pairs
cd ../../z_confirm/code
python dense_z_confirm.py --profiles ../../../../results/y_confirm/profiles.npz --work WORKFOLDER14 --output OUT15   # after the verdicts: BARGAIN with beta = .02 (Table S18)
python check_supg_natural.py --supg SUPG_SOURCE --profiles ../../../../results/y_confirm/profiles.npz --work WORKFOLDER14 --output supg_check.json  # our SUPG against the original program (stanford-futuredata/supg, commit cff4e7e)
```

Experiments 17 and 18 (12 minutes with 5 processes; the language models need about two hours on a laptop with an M5 Max, everything else a few minutes):

```bash
cd code/experiments/h_confirm/code
python run_h_confirm.py --data PAIRS --vectors WORKFOLDER14 --work WORKFOLDER17 --output OUT17      # keys, then all policies (needs the vectors that run_y_confirm.py --data wrote); --keys-only for the chain of keys alone
python analyze_h_confirm.py OUT17 ../../../../results/q_confirm                                     # verdicts against the locked criteria
python residual_costs.py --profiles ../../../../results/y_confirm/profiles.npz --work WORKFOLDER14 --free-profiles ../../../../results/h_confirm/profiles.npz --free-work WORKFOLDER17 --output OUT24   # after the verdicts, for Supplementary Section S20: what decides the saving, partners below the floor
python variants.py --profiles ../../../../results/y_confirm/profiles.npz --work WORKFOLDER14 --free-profiles ../../../../results/h_confirm/profiles.npz --free-work WORKFOLDER17 --output OUT24         # the adaptive variant of BARGAIN (beta = .02) and SUPG on the residual with five label budgets
python notes.py --output OUT24                                                                      # delivered recall in closed form, choosing among cuts, two forms of BARGAIN's variance
python check_engine_free.py --data PAIRS --output OUT24                                             # one cut in the released engine on all queries of DBLP--Scholar
cd ../../l_confirm/code
python run_l_confirm.py simulate --output ../../../../results/l_confirm                             # all joins from the stored answers of the models; needs no model and no source text
python analyze_l_confirm.py ../../../../results/l_confirm                                           # verdicts against the locked criteria
python rules.py --answers ../../../../results/l_confirm --output OUT18                                # after the verdicts: two rules and 25 thresholds for a model as the verifier
python run_l_confirm.py ask --data PAIRS --output OUT18 --server http://127.0.0.1:11434 --model qwen2.5:7b-instruct --case acm   # asks a local Ollama server again; other versions of the model may answer differently
```

Experiment 19 (under two minutes from the stored candidates; no source text needed):

```bash
cd code/experiments/o_confirm/code
mkdir OUT19 && cp ../../../../results/o_confirm/pairs_*.npz OUT19                                   # the candidates of nine cases with five scores each
python run_o_confirm.py simulate --output OUT19                                                     # one cut with seven orders, SUPG, BARGAIN-U and BARGAIN-A
python analyze_o_confirm.py OUT19 ../../../../results/l_confirm/models.json                         # verdicts against the locked criteria
python adaptive.py OUT19 OUT19/adaptive.json                                                        # after the verdicts: BARGAIN-A with other orders and budgets
python below.py ../../../../results/o_confirm ../../../../results/h_confirm/residual_costs.json OUT19/below.json   # after the verdicts: all residual partners, queries opened, spread of the costs
python same_candidates.py --data PAIRS --vectors WORKFOLDER14 --models ../../../../results/l_confirm --pairs OUT19 --output OUT19/same_candidates.json   # after the verdicts: models against string similarities on the same candidates
python fewest.py --data PAIRS --vectors WORKFOLDER14 --profiles ../../../../results/y_confirm/profiles.npz --free-profiles ../../../../results/h_confirm/profiles.npz --pairs OUT19 --output OUT19/fewest.json   # after the verdicts: the score with the fewest candidates selects
python raised.py ../../../../results/o_confirm ../../../../results/h_confirm/residual_costs.json OUT19/raised.json   # after the verdicts: a higher target that covers the partners below the floor
python explore_orders.py ../../../../results/o_confirm/first_half.npz                              # the exploration before the plan: ten scores as the order on the first half of the queries
python run_o_confirm.py prepare --data PAIRS --vectors WORKFOLDER14 --free WORKFOLDER17 --profiles ../../../../results/y_confirm/profiles.npz --free-profiles ../../../../results/h_confirm/profiles.npz --output NEW   # makes the candidates again (macOS)
python check_engine_order.py --data PAIRS --pairs OUT19 --output OUT19/engine_check.json            # the released engine with a second score, complete joins against a literal loop
python check_independent.py PAIRS/dblp_scholar OUT19 OUT19/independent_check.json                   # a program without any code of the project
```

Experiment 20 (two minutes, and six for each complete join in the engine). SOURCE holds `imdb.csv`, `dbpedia.csv` and `gt.csv` of the folder `data/ccer/D10` of https://github.com/AI-team-UoA/pyJedAI (Apache-2.0); we do not redistribute them:

```bash
cd code/experiments/m_confirm/code
python run_m_confirm.py convert --source SOURCE --work WORKFOLDER20                                 # two tables with the columns of the other pairs
python run_m_confirm.py score --data PAIRS --vectors WORKFOLDER14 --work WORKFOLDER20               # free links and candidates; does not open the reference links (macOS)
python run_m_confirm.py simulate --work WORKFOLDER20 --output OUT20                                 # opens them; all policies
python analyze_m_confirm.py OUT20                                                                   # verdicts against the locked criteria
python count_titles.py SOURCE OUT20/titles.json                                                      # queries without a title
python export_pairs.py WORKFOLDER20 OUT20/pairs_movies.npz                                          # the candidates of the learned score without source text (stored in results/m_confirm)
python coverage.py --work WORKFOLDER20 --output OUT20/coverage.json                                 # after the verdict: what shows a user that partners lie below the floor
python check_independent.py SOURCE ../../../../results/m_confirm/pairs_movies.npz OUT20/independent_check.json   # a program without any code of the project
python check_engine.py --work WORKFOLDER20 --pairs ../../../../results/m_confirm --output OUT20/engine_check.json
python original_bargain.py --code BARGAIN_CLONE --pairs ../../../../results/o_confirm --output OUT20/original_eight.json --case scholar_free   # the released code of BARGAIN (https://github.com/ucbepic/BARGAIN, commit 3502b1a4, MIT) beside ours; needs only stored candidates and the clone
python region.py --code BARGAIN_CLONE --pairs ../../../../results/o_confirm --output OUT20/region.json
```

Experiment 21 (about ten minutes; WORKFOLDER20 and SOURCE as above):

```bash
cd code/experiments/f_confirm/code
python run_f_confirm.py prepare --work WORKFOLDER20 --output WORKFOLDER21                            # the similarity by field and its candidates; does not use the reference links
python run_f_confirm.py simulate --output WORKFOLDER21 --results OUT21                              # all policies on the fresh half and on all queries
python run_f_confirm.py pilot --output WORKFOLDER21 --data PAIRS --profiles ../../../../results/y_confirm/profiles.npz --free-profiles ../../../../results/h_confirm/profiles.npz --results OUT21   # the pilot on all nine tasks
python analyze_f_confirm.py OUT21                                                                   # verdicts against the locked criteria
python floors.py --work WORKFOLDER20 --data PAIRS --profiles ../../../../results/y_confirm/profiles.npz --free-profiles ../../../../results/h_confirm/profiles.npz --output OUT21/floors.json   # after the verdicts: other floors
python export_pairs.py WORKFOLDER21 OUT21/pairs_fields.npz                                          # the candidates without source text (stored in results/f_confirm)
python check_independent.py SOURCE ../../../../results/f_confirm/pairs_fields.npz OUT21/independent_check.json   # a program without any code of the project
python check_engine.py --work WORKFOLDER20 --pairs ../../../../results/f_confirm --output OUT21/engine_check.json
```

Experiment 22 (seconds; it runs from the stored candidate pairs, without the source data; `prepare` makes them again):

```bash
cd code/experiments/e_confirm/code
python run_e_confirm.py simulate --work ../../../../results/e_confirm --output OUT22           # all runs and the verdicts against the locked criteria
python check_independent.py --runs 400 --work ../../../../results/e_confirm --results OUT22/procedure.json --output OUT22/independent_check.json   # a program without any code of the project
python run_e_confirm.py prepare --data PAIRS --work20 WORKFOLDER20 --work WORKFOLDER22               # the candidate pairs of the seven ways
python whole_list.py --work ../../../../results/e_confirm --output whole_list.json              # after the verdicts: rankings in turn, a strict pilot, the cost of the choice
python hindsight.py --data PAIRS --work14 WORKFOLDER14 --work17 WORKFOLDER17 --work20 WORKFOLDER20 --work ../../../../results/e_confirm --output hindsight.json   # after the verdicts: the cheapest complete search for somebody who knows the links
python turns.py --work ../../../../results/e_confirm --output turns.json                        # after the verdicts: pairs that a cut through the common order selects
python budgets.py --results ../../../../results --output budgets.json                           # after the verdicts: other label budgets for SUPG and BARGAIN-U with two scores
python check_whole_list.py --work ../../../../results/e_confirm --results whole_list.json --output independent_whole_list.json   # a separate program
python check_whole_list.py --work ../../../../results/e_confirm --engine --output engine_whole_list.json                         # the released engine against a plain loop, nine complete joins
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

Delivered recall, the wider SUPG comparison and the errors of the verifier (Tables R2, R11, R12, R13, R17, R18 and R25):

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
engine = OneCutJoinEngine(residual_contract(floor=.01, threshold=.011), order=my_score, order_name="my score, version 1")   # the similarity of the canonicalizer selects the candidates, my_score(l, r) orders them

from txagentrag.join.lists import ListsJoinEngine                        # several rankings take turns: one certificate for the partners that any of them holds
lists = {"titles": [(left_key, right_key), ...], "fields": [...]}        # each: the candidate pairs of all queries, best first
result = ListsJoinEngine(residual_contract(), lists).join(left, right, oracle=oracle)
```

`JoinContract()` without arguments keeps older defaults of the library (survival instead of final recall, thresholds down to
.75, approximate matches not all verified). The statements of the paper hold for `residual_contract` only. If you calibrate
on a separate sample, `trace.certificate_scope` says `separate_sample`: the guarantee of the paper covers the batch that was
sampled.
