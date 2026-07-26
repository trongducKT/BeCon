#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${RESULT_ROOT:=${REPO_ROOT}/main_results/comparison_runs/ablation/fixed_alpha_fusion}"
: "${SEEDS:=1}"
: "${TOTAL_STEPS:=300000}"
: "${EVAL_INTERVAL:=50000}"
: "${SAVE_INTERVAL:=50000}"
: "${EVAL_EPISODES:=3}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${FIXED_ALPHA_VALUES:=0.1 0.3 0.7}"

# Match the hidden-intent/drift stress setting used by the rebuttal fusion ablations.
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
  BECON_INTENT_COEF \
  BECON_INTENT_TRANSITION_COEF \
  BECON_BELIEF_KL_COEF \
  BECON_ACTIVE_QUERY_COEF \
  BECON_CONTRASTIVE_COEF \
  BECON_STORY_EVAL_EPISODES \
  BECON_STORY_EVAL_ADAPTATION_WINDOW \
  BECON_EVAL_PREFERENCES \
  BECON_EVAL_PREFERENCE_SCHEME

export PYTHONUNBUFFERED=1

# display_name|reward_dim|becon_env
SPECS=(
  "MO-HalfCheetah-2d|2|MO-HalfCheetah-2d"
  "MO-Ant-4d|4|MO-Ant-4d"
  "MO-HalfCheetah-5d|5|MO-HalfCheetah-5d"
)

alpha_label() {
  printf '%s' "$1" | tr -c '0-9A-Za-z_-' 'p'
}

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"

for seed in $SEEDS; do
  for spec in "${SPECS[@]}"; do
    IFS="|" read -r display_name reward_dim becon_env <<< "$spec"
    exp_is_selected "$display_name" "$becon_env" || continue

    for alpha in $FIXED_ALPHA_VALUES; do
      label="$(alpha_label "$alpha")"
      output_dir="$RESULT_ROOT/$(exp_sanitize_name "$display_name")/seed${seed}/fixed_alpha_${label}"
      echo "=== [fixed_alpha_fusion_sweep] env=$display_name reward_dim=$reward_dim seed=$seed alpha=$alpha output=$output_dir ==="
      BECON_INTENT_MIX="$alpha" exp_run_becon_variant "fixed_alpha_fusion" "$becon_env" "$seed" "$output_dir" "$BUDGET" "$ACTION_COST_COEF"
    done
  done
done

summary_metrics="hv,ut,ed,front_size,mean_cost,violation_rate,feasible_hv,feasible_ut,feasible_front_size,story_full_scalarized_return_per_step,story_observed_only_scalarized_return_per_step,story_history_gain,story_full_post_change_utility,story_full_violation_rate,story_full_mean_cost,story_full_observed_pref_l1,story_full_belief_pref_l1,story_full_fused_pref_l1,story_full_observed_budget_mae,story_full_belief_budget_mae,story_full_fused_budget_mae,story_full_belief_uncertainty_mean,story_full_adaptive_mix_mean"
python experiments/summarize_comparison_runs.py \
  --root "$RESULT_ROOT" \
  --metrics "$summary_metrics" \
  --output-prefix fixed_alpha_fusion_sweep_summary

echo "[fixed_alpha_fusion_sweep] complete: $RESULT_ROOT"
