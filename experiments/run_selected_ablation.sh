#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${RESULT_ROOT:=${RESULTS_BASE}/selected_ablation}"
: "${SEEDS:=1}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${VARIANTS:=belief_feasible no_uncertainty_gate observed_only no_history_belief no_feasibility}"

require_classic_deps() {
  if python -c "import Box2D" >/dev/null 2>&1; then
    return 0
  fi
  echo "run_selected_ablation.sh requires the Python package: Box2D" >&2
  exit 1
}

SPECS=(
  "MO-HalfCheetah-2d|2|100000|20000|20000|3"
  "MO-Walker2d-3d|3|100000|20000|20000|3"
  "MO-LunarLander-4d|4|100000|20000|20000|3"
  "MO-Ant-5d|5|100000|20000|20000|3"
)

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"
require_classic_deps

for seed in $SEEDS; do
  for spec in "${SPECS[@]}"; do
    IFS="|" read -r env_id reward_dim total_steps eval_interval save_interval eval_episodes <<< "$spec"
    exp_is_selected "$env_id" || continue

    export TOTAL_STEPS="$total_steps"
    export EVAL_INTERVAL="$eval_interval"
    export SAVE_INTERVAL="$save_interval"
    export EVAL_EPISODES="$eval_episodes"
    if [[ "$env_id" == MO-LunarLander-* ]]; then
      export CLASSIC_MAX_EPISODE_STEPS="${CLASSIC_MAX_EPISODE_STEPS:-500}"
    fi

    for variant in $VARIANTS; do
      output_dir="$RESULT_ROOT/$(exp_sanitize_name "$env_id")/seed${seed}/$variant"
      echo "=== [selected_ablation] env=$env_id reward_dim=$reward_dim seed=$seed variant=$variant output=$output_dir ==="
      exp_run_becon_variant "$variant" "$env_id" "$seed" "$output_dir" "$BUDGET" "$ACTION_COST_COEF"
    done
  done
done

echo "[selected_ablation] complete: $RESULT_ROOT"
