#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${RESULT_ROOT:=${RESULTS_BASE}/drift_comparison}"
: "${SEEDS:=1}"
: "${TOTAL_STEPS:=300000}"
: "${EVAL_INTERVAL:=50000}"
: "${SAVE_INTERVAL:=50000}"
: "${EVAL_EPISODES:=3}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${ALGORITHMS:=becon cola q_pensieve cmorl gpi_ls}"
: "${BECON_DRIFT_VARIANT:=belief_feasible}"

# Shared hidden-intent/drift stress setting for the BECON runner.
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
: "${BECON_HISTORY_LENGTH:=8}"
: "${BECON_INTENT_MIX:=0.5}"
: "${BECON_INTENT_COEF:=1.0}"
: "${BECON_INTENT_TRANSITION_COEF:=0.5}"
: "${BECON_BELIEF_KL_COEF:=0.001}"
: "${BECON_ACTIVE_QUERY_COEF:=0.1}"
: "${BECON_CONTRASTIVE_COEF:=0.1}"
: "${BECON_STORY_EVAL_EPISODES:=5}"
: "${BECON_STORY_EVAL_ADAPTATION_WINDOW:=20}"
: "${BECON_EVAL_PREFERENCES:=201}"
: "${BECON_EVAL_PREFERENCE_SCHEME:=cola}"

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

# display_name|reward_dim|becon_env|cola_env|q_pensieve_env|cmorl_env
SPECS=(
  "MO-HalfCheetah-2d|2|MO-HalfCheetah-2d|MO-HalfCheetah-2d|MO-HalfCheetah-2d|MO-HalfCheetah-2d"
  "MO-Ant-3d|3|MO-Ant-3d|MO-Ant-3d|MO-Ant-3d|MO-Ant-3d"
  "MO-Ant-4d|4|MO-Ant-4d|MO-Ant-4d|MO-Ant-4d|MO-Ant-4d"
  "MO-HalfCheetah-5d|5|MO-HalfCheetah-5d|MO-HalfCheetah-5d|MO-HalfCheetah-5d|MO-HalfCheetah-5d"
)

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"

for seed in $SEEDS; do
  for spec in "${SPECS[@]}"; do
    IFS="|" read -r display_name reward_dim becon_env cola_env qp_env cmorl_env <<< "$spec"
    exp_is_selected "$display_name" "$becon_env" "$cola_env" "$qp_env" "$cmorl_env" || continue

    output_root="$RESULT_ROOT/$(exp_sanitize_name "$display_name")/seed${seed}"
    echo "=== [drift_comparison] env=$display_name reward_dim=$reward_dim seed=$seed output=$output_root ==="
    echo "=== [drift_comparison] BECON variant=$BECON_DRIFT_VARIANT pref_mode=$BECON_PREFERENCE_MODE pref_drift=$BECON_PREFERENCE_DRIFT obs_noise=$BECON_PREFERENCE_OBSERVATION_NOISE dynamic_budget=$BECON_DYNAMIC_BUDGET ==="

    if exp_alg_enabled "becon"; then
      exp_run_becon_variant "$BECON_DRIFT_VARIANT" "$becon_env" "$seed" "$output_root/becon" "$BUDGET" "$ACTION_COST_COEF"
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
      exp_run_cmorl_paper "$cmorl_env" "$reward_dim" "$seed" "$output_root/cmorl" "$BUDGET" "$ACTION_COST_COEF"
    fi
  done
done

summary_metrics="hv,ut,ed,front_size,mean_cost,violation_rate,feasible_hv,feasible_ut,story_full_scalarized_return_per_step,story_observed_only_scalarized_return_per_step,story_history_gain,story_full_post_change_utility,story_full_violation_rate,story_full_mean_cost,story_full_observed_pref_l1,story_full_observed_budget_mae"
python experiments/summarize_comparison_runs.py \
  --root "$RESULT_ROOT" \
  --metrics "$summary_metrics" \
  --output-prefix drift_comparison_summary

echo "[drift_comparison] complete: $RESULT_ROOT"
