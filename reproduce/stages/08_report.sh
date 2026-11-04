#!/usr/bin/env bash
# Stage 08: write runs/<id>/RUN_REPORT.md and a small zip to send back for review.
STAGE_ID=08; . "$(dirname "$0")/../lib.sh"; require_venv
rep() { "$VPY" "$CODE_DIR/tools/write_run_report.py" --run-dir "$RUN_DIR" --code-dir "$CODE_DIR" --paper-dir "$PAPER_DIR"; }
pack() {
  cd "$RUN_DIR" || return 1
  rm -f "share-$RUN_ID.zip"
  zip -qr "share-$RUN_ID.zip" RUN_REPORT.md preflight.json status.tsv steps.tsv env report/*.csv report/*.md report/*.json \
      results logs -x '*.pdf'
  # v8: include the compiled paper so the PDF itself can be reviewed (the rest of the zip excludes PDFs)
  [ -f paper_build/main.pdf ] && zip -q "share-$RUN_ID.zip" paper_build/main.pdf
  # v12: include the online citation check report
  [ -d report/citations ] && zip -qr "share-$RUN_ID.zip" report/citations
  ls -l "share-$RUN_ID.zip"
}
step report rep  || exit 1
step share  pack || exit 1
log "report: $RUN_DIR/RUN_REPORT.md"
log "share : $RUN_DIR/share-$RUN_ID.zip"
finish_stage
