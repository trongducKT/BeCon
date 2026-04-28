#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "$script_dir/run_selected_sensitivity_history_length.sh"
bash "$script_dir/run_selected_sensitivity_intent_mix.sh"
bash "$script_dir/run_selected_sensitivity_preference_drift.sh"
