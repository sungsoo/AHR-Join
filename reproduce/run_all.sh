#!/usr/bin/env bash
# Run every stage in order from a normal Terminal (no Claude Code needed).
#   bash reproduce/run_all.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd -P)"
for id in 00 01 02 03 04 05 06 07 08; do
  while true; do
    AHR_STAGE_BUDGET="${AHR_STAGE_BUDGET:-100000}" bash "$HERE/run_stage.sh" "$id"
    rc=$?
    [ "$rc" -eq 3 ] && continue
    break
  done
  if [ "$rc" -ne 0 ]; then echo "stopped at stage $id (rc=$rc)"; exit "$rc"; fi
done
echo "ALL STAGES DONE"
