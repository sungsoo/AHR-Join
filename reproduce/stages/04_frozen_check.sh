#!/usr/bin/env bash
# Stage 04: confirm the repository as shipped on this Mac, before any rerun:
#   unit tests -> verification of every reported number in results/ (on a copy)
STAGE_ID=04; . "$(dirname "$0")/../lib.sh"; require_venv
TESTS="tests/test_ahr_join.py tests/test_v2_calibration.py tests/test_v4_review.py tests/test_v5_review.py tests/test_v6_review.py tests/test_v7_review.py tests/test_v8_robustness.py tests/test_v9_review.py"
unit_tests() {
  cd "$CODE_DIR/code" || return 1
  # shellcheck disable=SC2086
  PYTHONPATH=src "$VPY" -m pytest -q -p no:cacheprovider --disable-warnings -ra $TESTS
}
verify_frozen() {
  rm -rf "$RUN_DIR/frozen_copy"; cp -R "$CODE_DIR/results" "$RUN_DIR/frozen_copy"
  PYTHONPATH="$CODE_DIR/code/src" "$VPY" "$CODE_DIR/code/scripts/verify_reported_numbers.py" --results "$RUN_DIR/frozen_copy"
}
if [ "${AHR_SKIP_TORCH:-0}" = "1" ]; then soft_step unit_tests unit_tests; else step unit_tests unit_tests || exit 1; fi
step verify_frozen verify_frozen || exit 1
finish_stage
