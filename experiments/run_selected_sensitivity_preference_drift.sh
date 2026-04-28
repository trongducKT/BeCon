#!/usr/bin/env bash
set -euo pipefail

: "${PREFERENCE_DRIFT_VALUES:=0.05 0.1 0.2 0.4}"
SELECTED_SENSITIVITY_STUDY="preference_drift"
SELECTED_SENSITIVITY_VALUES="$PREFERENCE_DRIFT_VALUES"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/selected_sensitivity_lib.sh"

selected_sensitivity_main
