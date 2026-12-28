# Changes after the lock (2026-12-27)

The plan (`plan.toml`) is unchanged. One bug in the runner was fixed after the first run.

- **Bug.** The processed DBLP-Scholar table writes years as `1997.0`. The runner removed the dot and compared `19970` with
  `1997`, so the exact key, "equal normalised title and equal year", matched no Scholar record. We noticed this when we
  looked for the reason of an exact share of zero.
- **Fix.** Years are read as numbers. Keys, similarity, floor, sample rule, seed and criteria are as locked.
- **Rerun.** As the plan demands, all four pairs were run again. The first output is kept in
  `results/n_confirm/before_year_fix/`. The other three pairs write years as integers or have none.
