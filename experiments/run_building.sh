#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${RESULT_ROOT:=${RESULTS_BASE}/building}"
: "${SEEDS:=1}"
: "${TOTAL_STEPS:=1000000}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${ALGORITHMS:=becon cola q_pensieve cmorl gpi_ls}"

exp_configure_device_args

require_building_deps() {
  if python -c "import pvlib" >/dev/null 2>&1; then
    return 0
  fi
  echo "run_building.sh requires the Python package: pvlib" >&2
  exit 1
}

run_becon_building_9d() {
  local seed="$1"
  local output_dir="$2"
  local budget="$3"
  local action_cost_coef="$4"

  mkdir -p "$output_dir"

  (
    export BECON_EVAL_PREFERENCE_SCHEME="${BECON_EVAL_PREFERENCE_SCHEME:-becon}"
    export BECON_EVAL_PREFERENCES="${BECON_EVAL_PREFERENCES:-32}"
    export BECON_HISTORY_LENGTH="${BECON_HISTORY_LENGTH:-4}"
    exp_run_becon "building_9d" "$seed" "$output_dir" "$budget" "$action_cost_coef"
  )
}

run_cola_building_9d() {
  local seed="$1"
  local output_dir="$2"
  local budget="$3"
  local action_cost_coef="$4"
  exp_run_cola "building_9d" "$seed" "$output_dir" "$budget" "$action_cost_coef"
}

run_qpensieve_building_9d() {
  local seed="$1"
  local output_dir="$2"
  local budget="$3"
  local action_cost_coef="$4"
  exp_run_qpensieve "building_9d" "$seed" "$output_dir" "$budget" "$action_cost_coef"
}

run_cmorl_building_9d() {
  local seed="$1"
  local output_dir="$2"
  local budget="$3"
  local action_cost_coef="$4"
  local ref_point_string

  mkdir -p "$output_dir"
  ref_point_string="${CMORL_BUILDING_REF_POINT:-$(exp_build_ref_point "building_9d" "9")}"

  (
    cd "$REPO_ROOT"
    python C-MORL/morl/run.py \
      --env-name building_9d \
      --obj-num 9 \
      --seed "$seed" \
      --num-time-steps "$TOTAL_STEPS" \
      --num-init-steps "${CMORL_BUILDING_INIT_STEPS:-50000}" \
      --ref-point ${ref_point_string} \
      --min-weight 0 \
      --max-weight 1 \
      --delta-weight "${CMORL_BUILDING_DELTA_WEIGHT:-1}" \
      --eval-delta-weight "${CMORL_BUILDING_EVAL_DELTA_WEIGHT:-0.5}" \
      --eval-num "${CMORL_BUILDING_EVAL_NUM:-10}" \
      --eval-gamma "${CMORL_BUILDING_EVAL_GAMMA:-1.0}" \
      --comparison-eval-interval "${CMORL_BUILDING_COMPARISON_EVAL_INTERVAL:-$EVAL_INTERVAL}" \
      --num-select "${CMORL_BUILDING_NUM_SELECT:-6}" \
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

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"
require_building_deps

for seed in $SEEDS; do
  if ! exp_is_selected "Building-9d" "building_9d"; then
    continue
  fi

  output_root="$RESULT_ROOT/Building-9d/seed${seed}"
  echo "=== [building] env=Building-9d seed=$seed output=$output_root ==="

  if exp_alg_enabled "becon"; then
    run_becon_building_9d "$seed" "$output_root/becon" "$BUDGET" "$ACTION_COST_COEF"
  fi

  if exp_alg_enabled "cola"; then
    run_cola_building_9d "$seed" "$output_root/cola" "$BUDGET" "$ACTION_COST_COEF"
  fi

  if exp_alg_enabled "q_pensieve"; then
    run_qpensieve_building_9d "$seed" "$output_root/q_pensieve" "$BUDGET" "$ACTION_COST_COEF"
  fi

  if exp_alg_enabled "gpi_ls"; then
    exp_run_gpils "building_9d" "9" "$seed" "$output_root/gpi_ls" "$BUDGET" "$ACTION_COST_COEF"
  fi

  if exp_alg_enabled "cmorl"; then
    run_cmorl_building_9d "$seed" "$output_root/cmorl" "$BUDGET" "$ACTION_COST_COEF"
  fi
done

echo "[building] complete: $RESULT_ROOT"
