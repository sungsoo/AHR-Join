#!/usr/bin/env bash
# Stage 00: check the Mac before anything is installed. Writes runs/<id>/preflight.json.
STAGE_ID=00; . "$(dirname "$0")/../lib.sh"
missing=""; warn=""
add_missing() { missing="${missing}${missing:+; }$1"; }
add_warn()    { warn="${warn}${warn:+; }$1"; }

os="$(uname -s)"; arch="$(uname -m)"; macver=""
if is_mac; then macver="$(sw_vers -productVersion 2>/dev/null)"; fi
if ! is_mac && [ "${AHR_ALLOW_NON_MAC:-0}" != "1" ]; then add_missing "macOS required (found $os)"; fi
if is_mac && [ "$arch" != "arm64" ]; then add_missing "Apple Silicon (arm64) required: pins were checked for macosx arm64 wheels only (found $arch)"; fi

PY="$(find_python312 || true)"
[ -n "$PY" ] || add_missing "Python 3.12 (brew install python@3.12)"
for c in make curl tar unzip shasum; do command -v "$c" >/dev/null 2>&1 || add_missing "$c"; done
free_kb="$(df -k "$WS" | awk 'NR==2 {print $4}')"
[ "${free_kb:-0}" -ge 4000000 ] || add_warn "less than 4 GB free disk in workspace"
if ! curl -sSfI --max-time 15 https://raw.githubusercontent.com/migalkin/StarE/master/README.md >/dev/null 2>&1; then
  add_warn "github raw download test failed (stage 05 needs github.com and raw.githubusercontent.com)"
fi
if ! curl -sSfI --max-time 15 https://pypi.org/simple/rdkit/ >/dev/null 2>&1; then
  add_warn "pypi.org not reachable (stage 03 needs it)"
fi

"${PY:-python3}" - "$RUN_DIR/preflight.json" "$os" "$arch" "$macver" "${PY:-}" "$missing" "$warn" "$WS" "$CODE_DIR" "${PAPER_DIR:-}" <<'P'
import json, sys
out, os_, arch, macver, py, missing, warn, ws, code, paper = sys.argv[1:11]
json.dump({"os": os_, "arch": arch, "macos": macver, "python312": py,
           "missing": [m for m in missing.split("; ") if m], "warnings": [w for w in warn.split("; ") if w],
           "workspace": ws, "code_dir": code, "paper_dir": paper}, open(out, "w"), indent=2)
P
log "workspace $WS"; log "python3.12 ${PY:-<none>}"; log "macOS ${macver:-n/a} $arch"
if [ -n "$warn" ]; then log "WARN: $warn"; fi
if [ -n "$missing" ]; then
  log "MISSING (install these yourself, then run stage 00 again):"
  echo "$missing" | tr ';' '\n' | sed 's/^ */  - /'
  exit 2
fi
log "preflight OK"
exit 0
