# Reproduce

`bash reproduce/run_all.sh` runs stages 00-08 (see the table in README.md). Each stage is resumable: when a
stage prints exit code 3 it stopped at its time budget (`AHR_STAGE_BUDGET`, default 50 s) and running the same
command continues it. Exit code 2 means a prerequisite is missing (the message names it).

Expected outcome: every deterministic value, including the workload SHA-256, equals `results/`; only timing,
throughput, and memory values differ across machines. `RUN_REPORT.md` in the run folder summarizes the run,
and `share-<run-id>.zip` collects the report, logs, and result files.
