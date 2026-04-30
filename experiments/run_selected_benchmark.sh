#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${RESULT_ROOT:=${RESULTS_BASE}/selected_benchmark}"
: "${SEEDS:=1}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${ALGORITHMS:=becon cola q_pensieve cmorl gpi_ls}"

exp_configure_device_args

require_classic_deps() {
  if python -c "import Box2D" >/dev/null 2>&1; then
    return 0
  fi
  echo "run_selected_benchmark.sh requires the Python package: Box2D" >&2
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

# group|display_name|reward_dim|becon_env|cola_env|q_pensieve_env|cmorl_env|total_steps|eval_interval|save_interval|eval_episodes
SPECS=(
  "locomotion|MO-HalfCheetah-2d|2|MO-HalfCheetah-2d|MO-HalfCheetah-2d|MO-HalfCheetah-2d|MO-HalfCheetah-2d|500000|50000|50000|3"
  "locomotion|MO-Walker2d-3d|3|MO-Walker2d-3d|MO-Walker2d-3d|MO-Walker2d-3d|MO-Walker2d-3d|500000|50000|50000|3"
  "classic|MO-LunarLander-4d|4|MO-LunarLander-4d|MO-LunarLander-4d|MO-LunarLander-4d|MO-LunarLander-4d|1000000|50000|50000|3"
  "locomotion|MO-Ant-5d|5|MO-Ant-5d|MO-Ant-5d|MO-Ant-5d|MO-Ant-5d|500000|50000|50000|3"
)

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"
require_classic_deps

for seed in $SEEDS; do
  for spec in "${SPECS[@]}"; do
    IFS="|" read -r group display_name reward_dim becon_env cola_env qp_env cmorl_env total_steps eval_interval save_interval eval_episodes <<< "$spec"
    exp_is_selected "$display_name" "$becon_env" "$cola_env" "$qp_env" "$cmorl_env" || continue

    export TOTAL_STEPS="$total_steps"
    export EVAL_INTERVAL="$eval_interval"
    export SAVE_INTERVAL="$save_interval"
    export EVAL_EPISODES="$eval_episodes"
    if [[ "$group" == "classic" ]]; then
      export CLASSIC_MAX_EPISODE_STEPS="${CLASSIC_MAX_EPISODE_STEPS:-500}"
    fi

    output_root="$RESULT_ROOT/$(exp_sanitize_name "$display_name")/seed${seed}"
    echo "=== [selected_benchmark] group=$group env=$display_name reward_dim=$reward_dim seed=$seed output=$output_root ==="

    if exp_alg_enabled "becon"; then
      exp_run_becon "$becon_env" "$seed" "$output_root/becon" "$BUDGET" "$ACTION_COST_COEF"
    fi

    if exp_alg_enabled "cola"; then
      exp_run_cola "$cola_env" "$seed" "$output_root/cola" "$BUDGET" "$ACTION_COST_COEF"
    fi

    if exp_alg_enabled "q_pensieve"; then
      exp_run_qpensieve "$qp_env" "$seed" "$output_root/q_pensieve" "$BUDGET" "$ACTION_COST_COEF"
    fi

    if exp_alg_enabled "gpi_ls"; then
      exp_run_gpils "$becon_env" "$reward_dim" "$seed" "$output_root/gpi_ls" "$BUDGET" "$ACTION_COST_COEF"
    fi

    if exp_alg_enabled "cmorl"; then
      if [[ "$group" == "classic" ]]; then
        run_cmorl_lunar "$cmorl_env" "$reward_dim" "$seed" "$output_root/cmorl" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_run_cmorl_paper "$cmorl_env" "$reward_dim" "$seed" "$output_root/cmorl" "$BUDGET" "$ACTION_COST_COEF"
      fi
    fi
  done
done

echo "[selected_benchmark] complete: $RESULT_ROOT"
