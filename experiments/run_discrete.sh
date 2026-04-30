#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${RESULT_ROOT:=${RESULTS_BASE}/discrete}"
: "${SEEDS:=1}"
: "${TOTAL_STEPS:=1000000}"
: "${EVAL_INTERVAL:=50000}"
: "${SAVE_INTERVAL:=50000}"
: "${EVAL_EPISODES:=3}"
: "${DISCRETE_MAX_EPISODE_STEPS:=${CLASSIC_MAX_EPISODE_STEPS:-500}}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${ALGORITHMS:=becon cola q_pensieve cmorl gpi_ls}"

export CLASSIC_MAX_EPISODE_STEPS="$DISCRETE_MAX_EPISODE_STEPS"
export PYTHONUNBUFFERED=1

if [[ -n "${PYTHONWARNINGS:-}" ]]; then
  export PYTHONWARNINGS="${PYTHONWARNINGS},ignore:pkg_resources is deprecated as an API:UserWarning"
else
  export PYTHONWARNINGS="ignore:pkg_resources is deprecated as an API:UserWarning"
fi

exp_configure_device_args

require_discrete_deps() {
  if python -c "import Box2D" >/dev/null 2>&1; then
    return 0
  fi
  echo "run_discrete.sh requires the Python package: Box2D for MO-Lunar-Lander-4d." >&2
  exit 1
}

run_cmorl_discrete() {
  local env_id="$1"
  local reward_dim="$2"
  local seed="$3"
  local output_dir="$4"
  local budget="$5"
  local action_cost_coef="$6"
  local ref_point_string
  local -a ref_point
  local delta_weight
  local eval_delta_weight
  local eval_gamma
  local -a cmorl_extra_args=()

  ref_point_string="${CMORL_DISCRETE_REF_POINT:-${CMORL_CLASSIC_REF_POINT:-$(exp_build_ref_point "$env_id" "$reward_dim")}}"
  read -r -a ref_point <<< "$ref_point_string"

  case "$env_id" in
    Minecart-ContinuousProxy-v0)
      delta_weight="${CMORL_DISCRETE_DELTA_WEIGHT:-${CMORL_CLASSIC_DELTA_WEIGHT:-0.5}}"
      eval_delta_weight="${CMORL_DISCRETE_EVAL_DELTA_WEIGHT:-${CMORL_CLASSIC_EVAL_DELTA_WEIGHT:-0.5}}"
      eval_gamma="${CMORL_DISCRETE_EVAL_GAMMA:-${CMORL_CLASSIC_EVAL_GAMMA:-0.98}}"
      ;;
    *)
      delta_weight="${CMORL_DISCRETE_DELTA_WEIGHT:-${CMORL_CLASSIC_DELTA_WEIGHT:-1}}"
      eval_delta_weight="${CMORL_DISCRETE_EVAL_DELTA_WEIGHT:-${CMORL_CLASSIC_EVAL_DELTA_WEIGHT:-0.5}}"
      eval_gamma="${CMORL_DISCRETE_EVAL_GAMMA:-${CMORL_CLASSIC_EVAL_GAMMA:-0.99}}"
      ;;
  esac

  [[ -n "${CMORL_DISCRETE_NUM_STEPS:-}" ]] && cmorl_extra_args+=(--num-steps "$CMORL_DISCRETE_NUM_STEPS")
  [[ -n "${CMORL_DISCRETE_NUM_PROCESSES:-}" ]] && cmorl_extra_args+=(--num-processes "$CMORL_DISCRETE_NUM_PROCESSES")
  [[ -n "${CMORL_DISCRETE_NUM_MINI_BATCH:-}" ]] && cmorl_extra_args+=(--num-mini-batch "$CMORL_DISCRETE_NUM_MINI_BATCH")
  [[ -n "${CMORL_DISCRETE_UPDATE_ITER:-}" ]] && cmorl_extra_args+=(--update-iter "$CMORL_DISCRETE_UPDATE_ITER")

  mkdir -p "$output_dir"

  (
    cd "$REPO_ROOT"
    python C-MORL/morl/run.py \
      --env-name "$env_id" \
      --obj-num "$reward_dim" \
      --seed "$seed" \
      --num-time-steps "$TOTAL_STEPS" \
      --num-init-steps "${CMORL_DISCRETE_INIT_STEPS:-${CMORL_CLASSIC_INIT_STEPS:-50000}}" \
      --ref-point "${ref_point[@]}" \
      --min-weight 0 \
      --max-weight 1 \
      --delta-weight "$delta_weight" \
      --eval-delta-weight "$eval_delta_weight" \
      --eval-num "${CMORL_DISCRETE_EVAL_NUM:-${CMORL_CLASSIC_EVAL_NUM:-$EVAL_EPISODES}}" \
      --eval-gamma "$eval_gamma" \
      --rl-eval-interval "${CMORL_DISCRETE_RL_EVAL_INTERVAL:-${CMORL_CLASSIC_RL_EVAL_INTERVAL:-1}}" \
      --comparison-eval-interval "${CMORL_DISCRETE_COMPARISON_EVAL_INTERVAL:-${CMORL_CLASSIC_COMPARISON_EVAL_INTERVAL:-$EVAL_INTERVAL}}" \
      --policy-buffer "${CMORL_DISCRETE_POLICY_BUFFER:-${CMORL_CLASSIC_POLICY_BUFFER:-200}}" \
      --num-select "${CMORL_DISCRETE_NUM_SELECT:-${CMORL_CLASSIC_NUM_SELECT:-6}}" \
      "${cmorl_extra_args[@]}" \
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

# display_name|reward_dim|becon_env|cola_env|q_pensieve_env|cmorl_env
SPECS=(
  "Minecart|3|Minecart-ContinuousProxy-v0|Minecart-ContinuousProxy-v0|Minecart-ContinuousProxy-v0|Minecart-ContinuousProxy-v0"
  "Fruit-Tree|6|Fruit-Tree-ContinuousProxy-v0|Fruit-Tree-ContinuousProxy-v0|Fruit-Tree-ContinuousProxy-v0|Fruit-Tree-ContinuousProxy-v0"
  "MO-SuperMarioBros|5|MO-SuperMarioBros-ContinuousProxy-v0|MO-SuperMarioBros-ContinuousProxy-v0|MO-SuperMarioBros-ContinuousProxy-v0|MO-SuperMarioBros-ContinuousProxy-v0"
  "MO-Lunar-Lander-4d|4|MO-Lunar-Lander-4d|MO-Lunar-Lander-4d|MO-Lunar-Lander-4d|MO-Lunar-Lander-4d"
)

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"
require_discrete_deps

for seed in $SEEDS; do
  for spec in "${SPECS[@]}"; do
    IFS="|" read -r display_name reward_dim becon_env cola_env qp_env cmorl_env <<< "$spec"
    exp_is_selected "$display_name" "$becon_env" "$cola_env" "$qp_env" "$cmorl_env" || continue

    output_root="$RESULT_ROOT/$(exp_sanitize_name "$display_name")/seed${seed}"
    echo "=== [discrete] env=$display_name reward_dim=$reward_dim seed=$seed output=$output_root ==="

    if exp_alg_enabled "becon"; then
      if [[ "$becon_env" != "-" ]]; then
        exp_run_becon "$becon_env" "$seed" "$output_root/becon" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "discrete" "$display_name" "becon" "no discrete proxy runner is wired in this repo"
      fi
    fi

    if exp_alg_enabled "cola"; then
      if [[ "$cola_env" != "-" ]]; then
        exp_run_cola "$cola_env" "$seed" "$output_root/cola" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "discrete" "$display_name" "cola" "no discrete proxy runner is wired in this repo"
      fi
    fi

    if exp_alg_enabled "q_pensieve"; then
      if [[ "$qp_env" != "-" ]]; then
        exp_run_qpensieve "$qp_env" "$seed" "$output_root/q_pensieve" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "discrete" "$display_name" "q_pensieve" "no local runner mapping"
      fi
    fi

    if exp_alg_enabled "gpi_ls"; then
      if [[ "$becon_env" != "-" ]]; then
        exp_run_gpils "$becon_env" "$reward_dim" "$seed" "$output_root/gpi_ls" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "discrete" "$display_name" "gpi_ls" "no local runner mapping"
      fi
    fi

    if exp_alg_enabled "cmorl"; then
      if [[ "$cmorl_env" != "-" ]]; then
        run_cmorl_discrete "$cmorl_env" "$reward_dim" "$seed" "$output_root/cmorl" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "discrete" "$display_name" "cmorl" "no local runner mapping"
      fi
    fi
  done
done

echo "[discrete] complete: $RESULT_ROOT"
