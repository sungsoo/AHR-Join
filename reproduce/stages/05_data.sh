#!/usr/bin/env bash
# Stage 05: download the public benchmarks into <ws>/data/public and verify their SHA-256 hashes.
# A file left half-written by an interrupted download fails the hash check; it is deleted and fetched again once.
STAGE_ID=05; . "$(dirname "$0")/../lib.sh"; require_venv
DL="$CODE_DIR/code/scripts/download_public_benchmarks.py"
fetch() {
  mkdir -p "$DATA_DIR"
  if "$VPY" "$DL" --out "$DATA_DIR" > "$RUN_DIR/tmp/download1.txt" 2>&1; then cat "$RUN_DIR/tmp/download1.txt"; return 0; fi
  cat "$RUN_DIR/tmp/download1.txt"
  bad="$(sed -n 's/.*hash mismatch: \(.*\)$/\1/p' "$RUN_DIR/tmp/download1.txt" | tr -d "'\")")"
  [ -n "$bad" ] && [ -f "$DATA_DIR/$bad" ] && { echo "removing corrupt $bad and retrying once"; rm -f "$DATA_DIR/$bad"; }
  "$VPY" "$DL" --out "$DATA_DIR"
}
record() { "$VPY" "$DL" --out "$DATA_DIR" | tee "$RUN_DIR/env/data_hashes.txt"; ! grep -q 'ok=False' "$RUN_DIR/env/data_hashes.txt"; }
step download fetch  || exit 1
step hashes   record || exit 1
finish_stage
