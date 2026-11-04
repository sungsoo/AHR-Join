#!/usr/bin/env bash
# Stage 01: verify the integrated package against its SHA256SUMS and check the version labels.
STAGE_ID=01; . "$(dirname "$0")/../lib.sh"
check_sums() { cd "$1" && shasum -a 256 -c SHA256SUMS --quiet; }
check_versions() {
  [ "$(cat "$CODE_DIR/VERSION")" = "v13" ] || { echo "code VERSION is $(cat "$CODE_DIR/VERSION")"; return 1; }
  [ "$(cat "$CODE_DIR/code/VERSION")" = "v13" ] || { echo "code/VERSION mismatch"; return 1; }
  grep -q '^version = "13.0.0"' "$CODE_DIR/code/pyproject.toml" || { echo "pyproject version mismatch"; return 1; }
  echo "package v13 / code v13 / pyproject 13.0.0"
}
step package_sha256 check_sums "$CODE_DIR" || exit 1
step versions     check_versions          || exit 1
finish_stage
