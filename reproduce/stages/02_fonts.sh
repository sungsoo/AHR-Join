#!/usr/bin/env bash
# Stage 02: fonts. The repository ships no paper sources or figure fonts, so this stage only records that.
STAGE_ID=02; . "$(dirname "$0")/../lib.sh"
note() { echo "no paper sources in this repository: figure fonts are not needed"; }
step fonts_not_needed note || exit 1
finish_stage
