#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${RESULT_ROOT:=${RESULTS_BASE}/classic}"
: "${SEEDS:=1}"
: "${TOTAL_STEPS:=1000000}"
: "${EVAL_INTERVAL:=50000}"
: "${SAVE_INTERVAL:=50000}"
: "${EVAL_EPISODES:=3}"
: "${CLASSIC_MAX_EPISODE_STEPS:=500}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${ALGORITHMS:=lcmorl cola q_pensieve cmorl}"

export CLASSIC_MAX_EPISODE_STEPS

exp_configure_device_args

require_classic_deps() {
  if python -c "import Box2D" >/dev/null 2>&1; then
    return 0
  fi
  echo "run_classic.sh requires the Python package: Box2D" >&2
  exit 1
}

run_cmorl_lunar() {
  local env_id="$1"
  local reward_dim="$2"
  local seed="$3"
  local output_dir="$4"
  local budget="$5"
  local action_cost_coef="$6"
  local ref_point_string
  local -a ref_point

  case "$reward_dim" in
    4) ref_point_string="${CMORL_LUNAR_REF_POINT_4D:-$(exp_build_ref_point "$env_id" "$reward_dim")}" ;;
    5) ref_point_string="${CMORL_LUNAR_REF_POINT_5D:-$(exp_build_ref_point "$env_id" "$reward_dim")}" ;;
    *)
      echo "Unsupported lunar reward dimension '$reward_dim' for C-MORL." >&2
      return 1
      ;;
  esac
  read -r -a ref_point <<< "$ref_point_string"

  mkdir -p "$output_dir"

  (
    cd "$REPO_ROOT"
    python C-MORL/morl/run.py \
      --env-name "$env_id" \
      --obj-num "$reward_dim" \
      --seed "$seed" \
      --num-time-steps "$TOTAL_STEPS" \
      --num-init-steps "${CMORL_LUNAR_INIT_STEPS:-50000}" \
      --ref-point "${ref_point[@]}" \
      --min-weight 0 \
      --max-weight 1 \
      --delta-weight "${CMORL_LUNAR_DELTA_WEIGHT:-1}" \
      --eval-delta-weight "${CMORL_LUNAR_EVAL_DELTA_WEIGHT:-0.5}" \
      --eval-num "${CMORL_LUNAR_EVAL_NUM:-$EVAL_EPISODES}" \
      --eval-gamma "${CMORL_LUNAR_EVAL_GAMMA:-0.99}" \
      --rl-eval-interval "${CMORL_LUNAR_RL_EVAL_INTERVAL:-1}" \
      --comparison-eval-interval "${CMORL_LUNAR_COMPARISON_EVAL_INTERVAL:-$EVAL_INTERVAL}" \
      --policy-buffer "${CMORL_LUNAR_POLICY_BUFFER:-200}" \
      --num-select "${CMORL_LUNAR_NUM_SELECT:-6}" \
      --update-method cmorl-ipo \
      --obj-rms \
      --ob-rms \
      --raw \
      --comparison-budget "$budget" \
      --comparison-action-cost-coef "$action_cost_coef" \
      --save-dir "$output_dir" \
      "${EXP_CMORL_DEVICE_ARGS[@]}"
  )
}

# display_name|reward_dim|lcmorl_env|cola_env|q_pensieve_env|cmorl_env
SPECS=(
  "MO-LunarLander-4d|4|MO-LunarLander-4d|MO-LunarLander-4d|MO-LunarLander-4d|MO-LunarLander-4d"
  "MO-LunarLander-5d|5|MO-LunarLander-5d|MO-LunarLander-5d|MO-LunarLander-5d|MO-LunarLander-5d"
)

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"
require_classic_deps

for seed in $SEEDS; do
  for spec in "${SPECS[@]}"; do
    IFS="|" read -r display_name reward_dim lcmorl_env cola_env qp_env cmorl_env <<< "$spec"
    exp_is_selected "$display_name" "$lcmorl_env" "$cola_env" "$qp_env" "$cmorl_env" || continue

    output_root="$RESULT_ROOT/$(exp_sanitize_name "$display_name")/seed${seed}"
    echo "=== [classic] env=$display_name reward_dim=$reward_dim seed=$seed output=$output_root ==="

    if exp_alg_enabled "lcmorl"; then
      if [[ "$lcmorl_env" != "-" ]]; then
        exp_run_lcmorl "$lcmorl_env" "$seed" "$output_root/lcmorl" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "classic" "$display_name" "lcmorl" "no classic-control runner is wired in this repo"
      fi
    fi

    if exp_alg_enabled "cola"; then
      if [[ "$cola_env" != "-" ]]; then
        exp_run_cola "$cola_env" "$seed" "$output_root/cola" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "classic" "$display_name" "cola" "no classic-control runner is wired in this repo"
      fi
    fi

    if exp_alg_enabled "q_pensieve"; then
      if [[ "$qp_env" != "-" ]]; then
        exp_run_qpensieve "$qp_env" "$seed" "$output_root/q_pensieve" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "classic" "$display_name" "q_pensieve" "no local runner mapping"
      fi
    fi

    if exp_alg_enabled "cmorl"; then
      if [[ "$cmorl_env" != "-" ]]; then
        run_cmorl_lunar "$cmorl_env" "$reward_dim" "$seed" "$output_root/cmorl" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "classic" "$display_name" "cmorl" "no local runner mapping"
      fi
    fi
  done
done

echo "[classic] complete: $RESULT_ROOT"
