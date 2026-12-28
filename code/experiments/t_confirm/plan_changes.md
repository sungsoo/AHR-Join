# Changes after the lock (2026-12-27)

The plan (`plan.toml`) is unchanged. One bug in the runner was fixed after the first run; two simulated reviewers found it.

- **Bug.** `rr.chemistry` replaces the loader of the chemistry file when it is asked for the full file and does not restore it.
  The runner sent full-file jobs and workload-A jobs to the same worker processes, so all 40 runs labelled "A" used the full
  file (42,212 instead of 3,545 queries).
- **Fix.** Each workload gets worker processes of its own, and the runner stops if the numbers of queries are wrong.
- **Rerun.** The whole chemistry part was run again with the same seeds. The 32 runs on the full file are identical except for
  run times. The 40 runs on A are new. The first output is kept in `results/t_confirm/before_loader_fix/`.
- **Consequence.** No hypothesis uses workload A, so no verdict changed. Only two rows of Supplementary Table S14 did.
- **Other experiments.** The stored numbers of queries are right in all other result files.
