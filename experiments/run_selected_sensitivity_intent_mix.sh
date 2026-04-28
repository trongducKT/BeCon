#!/usr/bin/env bash
set -euo pipefail

: "${INTENT_MIX_VALUES:=0.0 0.25 0.5 0.75 1.0}"
SELECTED_SENSITIVITY_STUDY="intent_mix"
SELECTED_SENSITIVITY_VALUES="$INTENT_MIX_VALUES"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/selected_sensitivity_lib.sh"

selected_sensitivity_main
