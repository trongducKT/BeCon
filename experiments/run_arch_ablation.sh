#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${RESULT_ROOT:=${RESULTS_BASE}/ablation/lcmorl_arch}"
: "${SEEDS:=1}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${BELIEF_ENCODERS:=gru mlp tcn transformer}"
: "${BASE_VARIANT:=belief_feasible}"
: "${TOTAL_STEPS:=500000}"
: "${EVAL_INTERVAL:=50000}"
: "${SAVE_INTERVAL:=50000}"
: "${EVAL_EPISODES:=3}"
export PYTHONUNBUFFERED=1

if [[ -n "${PYTHONWARNINGS:-}" ]]; then
  export PYTHONWARNINGS="${PYTHONWARNINGS},ignore:pkg_resources is deprecated as an API:UserWarning"
else
  export PYTHONWARNINGS="ignore:pkg_resources is deprecated as an API:UserWarning"
fi

SPECS=(
  "locomotion|MO-HalfCheetah-2d|MO-HalfCheetah-2d|2|${TOTAL_STEPS}|${EVAL_INTERVAL}|${SAVE_INTERVAL}|${EVAL_EPISODES}"
  "locomotion|MO-Walker2d-3d|MO-Walker2d-3d|3|${TOTAL_STEPS}|${EVAL_INTERVAL}|${SAVE_INTERVAL}|${EVAL_EPISODES}"
  "locomotion|MO-Ant-4d|MO-Ant-4d|4|${TOTAL_STEPS}|${EVAL_INTERVAL}|${SAVE_INTERVAL}|${EVAL_EPISODES}"
  "locomotion|MO-Ant-5d|MO-Ant-5d|5|${TOTAL_STEPS}|${EVAL_INTERVAL}|${SAVE_INTERVAL}|${EVAL_EPISODES}"
)

run_architecture_ablation() {
  local group="$1"
  local display_name="$2"
  local env_id="$3"
  local reward_dim="$4"
  local total_steps="$5"
  local eval_interval="$6"
  local save_interval="$7"
  local eval_episodes="$8"
  local seed="$9"
  local encoder="${10}"

  local env_dir
  local output_dir
  env_dir="$(exp_sanitize_name "$display_name")"
  output_dir="$RESULT_ROOT/$group/$env_dir/seed${seed}/${encoder}/${BASE_VARIANT}"

  echo "=== [arch_ablation] group=$group env=$display_name env_id=$env_id reward_dim=$reward_dim seed=$seed encoder=$encoder output=$output_dir ==="

  (
    export TOTAL_STEPS="$total_steps"
    export EVAL_INTERVAL="$eval_interval"
    export SAVE_INTERVAL="$save_interval"
    export EVAL_EPISODES="$eval_episodes"
    export LCMORL_BELIEF_ENCODER="$encoder"

    if [[ "$group" == "building" ]]; then
      export LCMORL_EVAL_PREFERENCE_SCHEME="${LCMORL_EVAL_PREFERENCE_SCHEME:-lcmorl}"
      export LCMORL_EVAL_PREFERENCES="${LCMORL_EVAL_PREFERENCES:-32}"
      export LCMORL_HISTORY_LENGTH="${LCMORL_HISTORY_LENGTH:-4}"
    fi

    exp_run_lcmorl_variant "$BASE_VARIANT" "$env_id" "$seed" "$output_dir" "$BUDGET" "$ACTION_COST_COEF"
  )
}

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"

for seed in $SEEDS; do
  for spec in "${SPECS[@]}"; do
    IFS="|" read -r group display_name env_id reward_dim total_steps eval_interval save_interval eval_episodes <<< "$spec"
    exp_is_selected "$display_name" "$env_id" || continue
    for encoder in $BELIEF_ENCODERS; do
      run_architecture_ablation "$group" "$display_name" "$env_id" "$reward_dim" "$total_steps" "$eval_interval" "$save_interval" "$eval_episodes" "$seed" "$encoder"
    done
  done
done

echo "[arch_ablation] complete: $RESULT_ROOT"
