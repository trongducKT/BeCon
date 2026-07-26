#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${RESULT_ROOT:=${RESULTS_BASE}/ablation/becon}"
: "${SEEDS:=1}"
: "${TOTAL_STEPS:=100000}"
: "${EVAL_INTERVAL:=20000}"
: "${SAVE_INTERVAL:=20000}"
: "${EVAL_EPISODES:=3}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${VARIANTS:=belief_feasible no_uncertainty_gate observed_only no_history_belief no_feasibility}"

SPECS=(
  "MO-Hopper-2d|2"
  "MO-Hopper-3d|3"
  "MO-Hopper-5d|5"
  "MO-HalfCheetah-2d|2"
  "MO-HalfCheetah-5d|5"
  "MO-Ant-2d|2"
  "MO-Ant-3d|3"
  "MO-Ant-4d|4"
  "MO-Ant-5d|5"
)

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"

for seed in $SEEDS; do
  for spec in "${SPECS[@]}"; do
    IFS="|" read -r env_id reward_dim <<< "$spec"
    exp_is_selected "$env_id" || continue
    for variant in $VARIANTS; do
      output_dir="$RESULT_ROOT/$(exp_sanitize_name "$env_id")/seed${seed}/$variant"
      echo "=== [ablation] env=$env_id reward_dim=$reward_dim seed=$seed variant=$variant output=$output_dir ==="
      exp_run_becon_variant "$variant" "$env_id" "$seed" "$output_dir" "$BUDGET" "$ACTION_COST_COEF"
    done
  done
done

echo "[ablation] complete: $RESULT_ROOT"
