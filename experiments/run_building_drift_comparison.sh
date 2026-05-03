#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${RESULT_ROOT:=${RESULTS_BASE}/building_drift_comparison}"
: "${SEEDS:=1}"
: "${TOTAL_STEPS:=1000000}"
: "${EVAL_INTERVAL:=50000}"
: "${SAVE_INTERVAL:=50000}"
: "${EVAL_EPISODES:=3}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${ALGORITHMS:=becon cola q_pensieve cmorl gpi_ls}"
: "${BECON_DRIFT_VARIANT:=belief_feasible}"

# Shared hidden-intent/drift stress setting, matching run_drift_comparison.sh.
: "${BECON_PREFERENCE_MODE:=drift}"
: "${BECON_PREFERENCE_REFRESH_STEPS:=50}"
: "${BECON_PREFERENCE_DRIFT:=0.25}"
: "${BECON_PREFERENCE_OBSERVATION_NOISE:=0.15}"
: "${BECON_DYNAMIC_BUDGET:=1}"
: "${BECON_BUDGET_MIN:=0.005}"
: "${BECON_BUDGET_MAX:=0.020}"
: "${BECON_BUDGET_REFRESH_STEPS:=50}"
: "${BECON_BUDGET_DRIFT:=0.30}"
: "${BECON_BUDGET_OBSERVATION_DELAY:=20}"
: "${BECON_BUDGET_OBSERVATION_NOISE:=0.0}"
: "${BECON_HISTORY_LENGTH:=4}"
: "${BECON_INTENT_MIX:=0.5}"
: "${BECON_INTENT_COEF:=1.0}"
: "${BECON_INTENT_TRANSITION_COEF:=0.5}"
: "${BECON_BELIEF_KL_COEF:=0.001}"
: "${BECON_ACTIVE_QUERY_COEF:=0.1}"
: "${BECON_CONTRASTIVE_COEF:=0.1}"
: "${BECON_STORY_EVAL_EPISODES:=5}"
: "${BECON_STORY_EVAL_ADAPTATION_WINDOW:=20}"
: "${BECON_EVAL_PREFERENCES:=32}"
: "${BECON_EVAL_PREFERENCE_SCHEME:=becon}"

export \
  BECON_PREFERENCE_MODE \
  BECON_PREFERENCE_REFRESH_STEPS \
  BECON_PREFERENCE_DRIFT \
  BECON_PREFERENCE_OBSERVATION_NOISE \
  BECON_DYNAMIC_BUDGET \
  BECON_BUDGET_MIN \
  BECON_BUDGET_MAX \
  BECON_BUDGET_REFRESH_STEPS \
  BECON_BUDGET_DRIFT \
  BECON_BUDGET_OBSERVATION_DELAY \
  BECON_BUDGET_OBSERVATION_NOISE \
  BECON_HISTORY_LENGTH \
  BECON_INTENT_MIX \
  BECON_INTENT_COEF \
  BECON_INTENT_TRANSITION_COEF \
  BECON_BELIEF_KL_COEF \
  BECON_ACTIVE_QUERY_COEF \
  BECON_CONTRASTIVE_COEF \
  BECON_STORY_EVAL_EPISODES \
  BECON_STORY_EVAL_ADAPTATION_WINDOW \
  BECON_EVAL_PREFERENCES \
  BECON_EVAL_PREFERENCE_SCHEME

COMPARISON_DRIFT_EVAL=1
COMPARISON_DRIFT_STORY_EPISODES="$BECON_STORY_EVAL_EPISODES"
COMPARISON_DRIFT_PREFERENCE_MODE="$BECON_PREFERENCE_MODE"
COMPARISON_DRIFT_PREFERENCE_REFRESH_STEPS="$BECON_PREFERENCE_REFRESH_STEPS"
COMPARISON_DRIFT_PREFERENCE_DRIFT="$BECON_PREFERENCE_DRIFT"
COMPARISON_DRIFT_PREFERENCE_OBSERVATION_NOISE="$BECON_PREFERENCE_OBSERVATION_NOISE"
COMPARISON_DRIFT_DYNAMIC_BUDGET="$BECON_DYNAMIC_BUDGET"
COMPARISON_DRIFT_BUDGET_MIN="$BECON_BUDGET_MIN"
COMPARISON_DRIFT_BUDGET_MAX="$BECON_BUDGET_MAX"
COMPARISON_DRIFT_BUDGET_REFRESH_STEPS="$BECON_BUDGET_REFRESH_STEPS"
COMPARISON_DRIFT_BUDGET_DRIFT="$BECON_BUDGET_DRIFT"
COMPARISON_DRIFT_BUDGET_OBSERVATION_DELAY="$BECON_BUDGET_OBSERVATION_DELAY"
COMPARISON_DRIFT_BUDGET_OBSERVATION_NOISE="$BECON_BUDGET_OBSERVATION_NOISE"
COMPARISON_DRIFT_STORY_ADAPTATION_WINDOW="$BECON_STORY_EVAL_ADAPTATION_WINDOW"

export \
  COMPARISON_DRIFT_EVAL \
  COMPARISON_DRIFT_STORY_EPISODES \
  COMPARISON_DRIFT_PREFERENCE_MODE \
  COMPARISON_DRIFT_PREFERENCE_REFRESH_STEPS \
  COMPARISON_DRIFT_PREFERENCE_DRIFT \
  COMPARISON_DRIFT_PREFERENCE_OBSERVATION_NOISE \
  COMPARISON_DRIFT_DYNAMIC_BUDGET \
  COMPARISON_DRIFT_BUDGET_MIN \
  COMPARISON_DRIFT_BUDGET_MAX \
  COMPARISON_DRIFT_BUDGET_REFRESH_STEPS \
  COMPARISON_DRIFT_BUDGET_DRIFT \
  COMPARISON_DRIFT_BUDGET_OBSERVATION_DELAY \
  COMPARISON_DRIFT_BUDGET_OBSERVATION_NOISE \
  COMPARISON_DRIFT_STORY_ADAPTATION_WINDOW

export PYTHONUNBUFFERED=1

exp_configure_device_args

require_building_deps() {
  if python -c "import pvlib" >/dev/null 2>&1; then
    return 0
  fi
  echo "run_building_drift_comparison.sh requires the Python package: pvlib" >&2
  exit 1
}

run_becon_building_9d() {
  local seed="$1"
  local output_dir="$2"
  local budget="$3"
  local action_cost_coef="$4"
  exp_run_becon_variant "$BECON_DRIFT_VARIANT" "building_9d" "$seed" "$output_dir" "$budget" "$action_cost_coef"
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
  echo "=== [building_drift_comparison] env=Building-9d reward_dim=9 seed=$seed output=$output_root ==="
  echo "=== [building_drift_comparison] BECON variant=$BECON_DRIFT_VARIANT pref_mode=$BECON_PREFERENCE_MODE pref_drift=$BECON_PREFERENCE_DRIFT obs_noise=$BECON_PREFERENCE_OBSERVATION_NOISE dynamic_budget=$BECON_DYNAMIC_BUDGET ==="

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

summary_metrics="hv,ut,ed,front_size,mean_cost,violation_rate,feasible_hv,feasible_ut,story_full_scalarized_return_per_step,story_observed_only_scalarized_return_per_step,story_history_gain,story_full_post_change_utility,story_full_violation_rate,story_full_mean_cost,story_full_observed_pref_l1,story_full_observed_budget_mae"
python experiments/summarize_comparison_runs.py \
  --root "$RESULT_ROOT" \
  --metrics "$summary_metrics" \
  --output-prefix building_drift_comparison_summary

echo "[building_drift_comparison] complete: $RESULT_ROOT"
