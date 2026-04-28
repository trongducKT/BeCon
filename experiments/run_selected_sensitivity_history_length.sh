#!/usr/bin/env bash
set -euo pipefail

: "${HISTORY_LENGTH_VALUES:=0 2 4 8 16}"
SELECTED_SENSITIVITY_STUDY="history_length"
SELECTED_SENSITIVITY_VALUES="$HISTORY_LENGTH_VALUES"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/selected_sensitivity_lib.sh"

selected_sensitivity_main
