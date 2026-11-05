#!/usr/bin/env bash
# Shared helpers for the AHR-Join v1 Mac reproduction kit. Compatible with macOS /bin/bash 3.2.
# Layout (workspace = folder that contains the unpacked integrated package):
#   <ws>/<repo>/          repository root: paper/ + code/ + results/ (this kit lives in <repo>/reproduce/)
#   <ws>/<repo>/paper/    paper sources
#   <ws>/.venv-ahr-v17/                   pinned Python environment (stage 03)
#   <ws>/data/public/                    public benchmarks (stage 05)
#   <ws>/runs/<run-id>/                  everything this kit writes (logs, results, reports)
# The kit never writes into the package folder.

AHR_KIT_VERSION="v17"
MAC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
CODE_DIR="$(cd "$MAC_DIR/.." && pwd -P)"
WS="${AHR_WORKSPACE:-$(cd "$CODE_DIR/.." && pwd -P)}"
PAPER_DIR="${AHR_PAPER_DIR:-$CODE_DIR/paper}"   # CODE_DIR = package root (the repository)
VENV="${AHR_VENV:-$WS/.venv-ahr-v17}"
DATA_DIR="${AHR_DATA_DIR:-$WS/data/public}"
RUNS="$WS/runs"
mkdir -p "$RUNS"
if [ -n "${AHR_RUN_ID:-}" ]; then
  RUN_ID="$AHR_RUN_ID"
elif [ -f "$RUNS/CURRENT" ]; then
  RUN_ID="$(cat "$RUNS/CURRENT")"
else
  RUN_ID="mac-$(date +%Y%m%d-%H%M%S)"
fi
echo "$RUN_ID" > "$RUNS/CURRENT"
RUN_DIR="$RUNS/$RUN_ID"
mkdir -p "$RUN_DIR/logs" "$RUN_DIR/.steps" "$RUN_DIR/.done" "$RUN_DIR/results" "$RUN_DIR/env" "$RUN_DIR/tmp"
VPY="$VENV/bin/python"
export PYTHONDONTWRITEBYTECODE=1   # keep the package folders free of __pycache__
export MPLBACKEND=Agg
STAGE_BUDGET="${AHR_STAGE_BUDGET:-50}"   # seconds; stop starting new steps after this, exit 3
STAGE_T0="$(date +%s)"
PARTIAL=0
SOFT_FAILS=0

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

budget_exceeded() {
  local now; now="$(date +%s)"
  [ $((now - STAGE_T0)) -ge "$STAGE_BUDGET" ]
}

# step <name> <command...>   hard step: failure stops the stage (exit 1)
# soft_step <name> <cmd...>  soft step: failure is recorded, stage continues
_run_step() {
  local hard="$1"; shift
  local name="$1"; shift
  local mark="$RUN_DIR/.steps/${STAGE_ID}.${name}"
  local slog="$RUN_DIR/logs/${STAGE_ID}_${name}.log"
  if [ -f "$mark" ]; then log "skip  $name (already done)"; return 0; fi
  if [ -f "$mark.failed" ] && [ "$hard" = "soft" ]; then log "skip  $name (soft failure recorded; use --force to retry)"; return 0; fi
  if budget_exceeded; then PARTIAL=1; log "defer $name (stage budget ${STAGE_BUDGET}s used; run this stage again)"; return 0; fi
  local t0 rc dt
  t0="$(date +%s)"; log "start $name"
  ( "$@" ) > "$slog" 2>&1
  rc=$?
  dt=$(( $(date +%s) - t0 ))
  printf '%s\t%s\t%s\t%s\t%s\n' "$STAGE_ID" "$name" "$rc" "$dt" "$(date +%Y-%m-%dT%H:%M:%S)" >> "$RUN_DIR/steps.tsv"
  if [ "$rc" -ne 0 ]; then
    log "FAIL  $name rc=$rc (${dt}s) -> $slog"
    tail -n 15 "$slog" | sed 's/^/      | /'
    if [ "$hard" = "hard" ]; then return "$rc"; fi
    touch "$mark.failed"; SOFT_FAILS=$((SOFT_FAILS + 1)); return 0
  fi
  rm -f "$mark.failed"; touch "$mark"; log "done  $name (${dt}s)"
  return 0
}
step()      { _run_step hard "$@"; }
soft_step() { _run_step soft "$@"; }

finish_stage() {
  if [ "$PARTIAL" -eq 1 ]; then
    log "stage $STAGE_ID partially done: run the same command again to continue"
    exit 3
  fi
  if [ "$SOFT_FAILS" -gt 0 ]; then
    log "stage $STAGE_ID finished with $SOFT_FAILS recorded soft failure(s) (see logs/)"
  fi
  exit 0
}

require_venv() {
  if [ ! -x "$VPY" ]; then log "venv missing: run stage 03 first"; exit 2; fi
}

find_python312() {
  local c
  for c in "${AHR_PYTHON:-}" python3.12 /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 \
           "$HOME/.pyenv/shims/python3.12" /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12; do
    [ -z "$c" ] && continue
    if command -v "$c" >/dev/null 2>&1; then
      if "$c" -c 'import sys; raise SystemExit(0 if sys.version_info[:2]==(3,12) else 1)' 2>/dev/null; then
        command -v "$c"; return 0
      fi
    fi
  done
  return 1
}

is_mac() { [ "$(uname -s)" = "Darwin" ]; }
