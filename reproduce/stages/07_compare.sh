#!/usr/bin/env bash
# Stage 07: compare the rerun with the frozen v20 evidence (read-only on both) and run every
# reported-number check without stopping at the first failure.
STAGE_ID=07; . "$(dirname "$0")/../lib.sh"; require_venv
cmp() { "$VPY" "$CODE_DIR/tools/compare_runs.py" --frozen "$CODE_DIR/results" --rerun "$RUN_DIR/results" --out "$RUN_DIR/report"; }
step compare cmp || exit 1
finish_stage
