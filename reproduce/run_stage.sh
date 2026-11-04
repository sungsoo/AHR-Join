#!/usr/bin/env bash
# Usage: bash reproduce/run_stage.sh <00..08> [--force]
#        bash reproduce/run_stage.sh status
# Exit codes: 0 done | 3 partially done (run again) | 2 prerequisite missing (fix, then run again) | 1 failed
set -u
HERE="$(cd "$(dirname "$0")" && pwd -P)"
if [ "${1:-}" = "status" ]; then
  # shellcheck disable=SC1091
  . "$HERE/lib.sh"
  echo "workspace : $WS"; echo "code      : $CODE_DIR"; echo "paper     : ${PAPER_DIR:-<not found>}"; echo "run       : $RUN_DIR"
  for f in "$HERE"/stages/[0-9][0-9]_*.sh; do
    b="$(basename "$f" .sh)"; id="${b%%_*}"
    if [ -f "$RUN_DIR/.done/$id" ]; then s="done"; else s="todo"; fi
    printf '  %s  %-22s %s\n' "$id" "$b" "$s"
  done
  exit 0
fi
ID="${1:-}"; FORCE="${2:-}"
SCRIPT="$(ls "$HERE"/stages/"${ID}"_*.sh 2>/dev/null | head -n 1)"
if [ -z "$ID" ] || [ -z "$SCRIPT" ]; then echo "usage: bash reproduce/run_stage.sh <00..08|status> [--force]"; exit 64; fi
# shellcheck disable=SC1091
. "$HERE/lib.sh"
if [ "$FORCE" = "--force" ]; then
  rm -f "$RUN_DIR/.done/$ID" "$RUN_DIR"/.steps/"$ID".*
fi
if [ -f "$RUN_DIR/.done/$ID" ]; then log "stage $ID already done (use --force to redo)"; exit 0; fi
log "stage $ID: $(basename "$SCRIPT" .sh) | run $RUN_ID | budget ${STAGE_BUDGET}s"
T0="$(date +%s)"
bash "$SCRIPT"
RC=$?
DT=$(( $(date +%s) - T0 ))
printf '%s\t%s\t%s\t%s\n' "$ID" "$RC" "$DT" "$(date +%Y-%m-%dT%H:%M:%S)" >> "$RUN_DIR/status.tsv"
case "$RC" in
  0) touch "$RUN_DIR/.done/$ID"; log "STAGE $ID DONE (${DT}s)";;
  3) log "STAGE $ID PARTIAL (${DT}s): run 'bash $(basename "$CODE_DIR")/reproduce/run_stage.sh $ID' again";;
  2) log "STAGE $ID BLOCKED: prerequisite missing (see message above)";;
  *) log "STAGE $ID FAILED rc=$RC (see $RUN_DIR/logs/)";;
esac
exit "$RC"
