# The locked plans in English

Plans 1 to 5 were written and locked in Korean; plan 6 in English. The locked files stay as they are, because their hashes
cover the text. This page translates the hypotheses and the criterion under which each counts as **not supported**.
Unless noted, the unit is one seed (the mean over its calibration samples), tests are paired t tests, intervals are 95% t
intervals with Holm correction within a plan, and a criterion about workloads A and B must hold on both.

Common stop rules: no verdict if a check of the implementation fails; after a bug fix every affected run is repeated with
the same seeds and the earlier output is kept; seeds are not added or dropped after looking at results; any change of a
criterion, seed or sample size needs a relock with a reason and a note in the paper.

## Plan 1, `c1_confirm`, seeds 101-120 (certifies survival above the threshold)
| | Claim | Not supported if |
|---|---|---|
| H1 | The policy that spends slack has lower residual recall than separate certification, and stays below .95 | mean difference < .05, or the interval contains 0, or the upper limit of the policy's mean residual recall is >= .95 |
| H2 | The difference grows when the exact share rises from .5 to .9 (workload A) | the growth is < .05 on average, or its interval contains 0 |
| H3 | Total calls are at most half of a full scan | upper limit of the call ratio > .50 |
| H4 | The BARGAIN test on the residual gives practically the same recall | the equivalence interval is not inside +-.02 |

## Plan 2, `k_confirm`, seeds 201-240 (certifies final recall)
| | Claim | Not supported if |
|---|---|---|
| H1 | Including the verification limit in the certificate raises final residual recall on A | mean difference < .02, or the interval contains 0, or the lower limit of mean recall is < .95 |
| H2 | Total calls are at most half of a full scan | upper limit of the call ratio > .50 |
| H3 | The cost grows by at most 10% against the earlier definition | upper limit of (call ratio - 1) > .10 |
| H4 | The policy that spends slack has lower final residual recall | mean difference < .05, or the interval contains 0 |

## Plan 3, `b_confirm`, seeds 301-380 (SUPG: 200 samples per seed; tools: 5 samples per seed)
| | Claim | Not supported if |
|---|---|---|
| H1 | SUPG on the whole join has lower residual recall than AHR-Join | mean difference < .05, or the interval contains 0 |
| H2 | With the same calibration budget, AHR-Join costs at most 10% more than SUPG on the residual (two workloads, two proxies) | in any of the four cases the upper limit of (call ratio - 1) > .10 |
| H3 | With the same labels and verification budget, AHR-Join does not find less than Splink with verification | lower limit of the difference <= -.02 |
| H4 | The same for Dedupe | lower limit of the difference <= -.02 |
| H5 | Without verification, links chosen by tool scores have lower precision (two workloads, two tools) | in any of the four cases mean difference < .02, or the interval contains 0 |

## Plan 4, `b2_confirm`, seeds 401-440 (budget spent rank by rank; planned after seeing plan 3)
| | Claim | Not supported if |
|---|---|---|
| R1 | AHR-Join does not find more than .02 less than Splink with verification | lower limit of the difference <= -.02 |
| R2 | The same for Dedupe | lower limit of the difference <= -.02 |
| R3 | Price of the guarantee: not more than .02 less than uncertified verification in similarity order | lower limit of the difference <= -.02 |

## Plan 5, `w_confirm`, seeds 501-520 (full chemistry file: 501-512)
| | Claim | Not supported if |
|---|---|---|
| H1 | Statements at exact share .8: the policy that spends slack has lower final residual recall | mean difference < .05, or the interval contains 0 |
| H2 | Wrong certificates occur in at most 5% of the samples | in any of four workloads the upper limit of the mean rate > .05 (refusals do not count as errors and are reported) |
| H3 | All statements: total calls are at most half of a scan | upper limit of the call ratio > .50 |
| H4 | Qualifiers raise recall when three candidates are verified | mean difference < .02, or the interval contains 0 |
| H5 | With the tautomer key, overall recall exceeds .95 without any residual match | lower limit of overall recall <= .95 |

## Plan 6, `r_confirm`, seeds 701-720 (full chemistry file: 701-708)
In English in `code/experiments/r_confirm/plan.toml`.

## Plan 7, `n_confirm`, four natural pairs of sources (fixed data, seed 901)
In English in `code/experiments/n_confirm/plan.toml`; `plan_changes.md` describes one bug fix after the first run.

## Plan 8, `g_confirm`, seeds 1001-1020 (full chemistry file: 1001-1008; natural pairs: fixed data)
In English in `code/experiments/g_confirm/plan.toml`.

## Plan 9, `t_confirm`, seeds 1101-1120 (full chemistry file: 1101-1108)
In English in `code/experiments/t_confirm/plan.toml`.

## Plan 10, `s_confirm`, seeds 1201-1220 (full chemistry file: 1201-1208; natural pairs: fixed data)
In English in `code/experiments/s_confirm/plan.toml`. H5 (Abt-Buy with the model number as key) was fixed before any score or rank with this key was computed.

## Plan 11, `u_confirm`, five natural cases, two further similarities (fixed data, seed 1301)
In English in `code/experiments/u_confirm/plan.toml`. Locked before any score or rank with TF-IDF or character trigrams was computed; no other setting was tried.

## Plan 12, `v_confirm`, natural pairs with a further key and five scores (fixed data, seed 1501)
In English in `code/experiments/v_confirm/plan.toml`. Locked after exploration on Abt-Buy and one half of DBLP-Scholar and before any key, score, rank or recall of the new settings was computed on the confirmation data. H2 is not supported.

## Plan 13, `x_confirm`, the window (the same four pairs, seed 1601)
In English in `code/experiments/x_confirm/plan.toml`. Locked after exploration at the target .95, whose results were known from plan 12, and before the targets .90 and .97, SUPG with an overall target and the lower floor were run. H4 is not supported.

## Plan 14, `y_confirm`, one further key, SUPG and the alternatives (the same pairs, DBLP-Scholar with all queries, seed 1701)
In English in `code/experiments/y_confirm/plan.toml`. Locked after exploration on Abt-Buy and one half of DBLP-Scholar.

## Plan 15, `z_confirm`, Proposition 3, BARGAIN, a perfect score and the label budget (the same pairs, seed 1801)
In English in `code/experiments/z_confirm/plan.toml`. Locked after exploration on one half of DBLP-Scholar.

## Plan 16, `q_confirm`, one cut through a fixed order (the same pairs, seed 1901)
In English in `code/experiments/q_confirm/plan.toml`. Locked after exploration on one half of DBLP-Scholar. H1 is not supported: 6 of 100 runs fell short in one case; `more_q_confirm.py` repeats all cases with 2,000 other samples (seed 1902), after the verdicts.

## Plan 17, `h_confirm`, free keys and a large residual (DBLP-Scholar, all queries and the second half, seed 2001)
In English in `code/experiments/h_confirm/plan.toml`. Locked after exploration on the first half of the queries. A first lock was replaced two minutes later, before any result, because it stated two numbers of the exploration wrongly. H6 is not supported: free keys do not lower the total number of questions.

## Plan 18, `l_confirm`, two language models as the verifier and as the order (three cases, seed 2101)
In English in `code/experiments/l_confirm/plan.toml`. Locked after a few hundred questions on the first half of DBLP-Scholar. H5 is not supported: with the order of Qwen and an overall target SUPG fell short in 1.5% of the runs on DBLP-Scholar, where it asked nearly as many questions as a scan, and in 47.5% on DBLP-ACM; the other six combinations fell short in more than half of the runs.

## Plan 19, `o_confirm`, one score selects the candidates, another orders them (nine cases, seed 2301)
In English in `code/experiments/o_confirm/plan.toml`. Locked after exploration on the first half of the DBLP-Scholar queries. H7 is not supported: aimed at the residual, BARGAIN-A fell short in at most 2% of the runs in each of the seven other tasks.

## Plan 20, `m_confirm`, everything frozen, a new domain (movies of IMDb and DBpedia, seed 2401)
In English in `code/experiments/m_confirm/plan.toml`. Locked before the reference links of this pair were read; the plan lists what was seen before. H5 is not supported: with one score for both jobs one cut asked 42% to 55% of the questions of a scan, and the plan had allowed at most 50%.

## Plan 21, `f_confirm`, what the floor hides, and a comparison field by field (movies and the eight other tasks, seeds 2601 and 2602)
In English in `code/experiments/f_confirm/plan.toml`. Locked after exploration on one half of the residual queries of plan 20 and before the similarity by field met the reference links of the other half or of any other pair. H6 is not supported: on DBLP-ACM behind the first key the pilot showed an advantage of the similarity by field in 16.7% of the repeats, and the plan had allowed at most 5%.

## Plan 22, `e_confirm`, the whole procedure: count, pilot, choice, one cut (nine tasks, seed 2701)
In English in `code/experiments/e_confirm/plan.toml`. Locked after exploration on one half of the residual queries of every task and before the procedure ran on the other halves or on all queries. The numbers of partners above every floor were known when the list of ways was written. All four hypotheses are supported.
