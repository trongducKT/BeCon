#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${RESULT_ROOT:=${RESULTS_BASE}/hidden_intent_inference}"
: "${SEEDS:=1}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${VARIANTS:=belief_feasible observed_only no_history_belief no_feasibility}"

# Stress-test hidden intent inference: the latent preference/budget remain clean,
# but the controller observes noisy preferences and delayed budgets.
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

SPECS=(
  "MO-HalfCheetah-2d|2|150000|30000|30000|3"
  "MO-Ant-4d|4|200000|40000|40000|3"
  "MO-HalfCheetah-5d|5|200000|40000|40000|3"
)

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"

for seed in $SEEDS; do
  for spec in "${SPECS[@]}"; do
    IFS="|" read -r env_id reward_dim total_steps eval_interval save_interval eval_episodes <<< "$spec"
    exp_is_selected "$env_id" || continue

    export TOTAL_STEPS="$total_steps"
    export EVAL_INTERVAL="$eval_interval"
    export SAVE_INTERVAL="$save_interval"
    export EVAL_EPISODES="$eval_episodes"

    for variant in $VARIANTS; do
      output_dir="$RESULT_ROOT/$(exp_sanitize_name "$env_id")/seed${seed}/$variant"
      echo "=== [hidden_intent] env=$env_id reward_dim=$reward_dim seed=$seed variant=$variant output=$output_dir ==="
      exp_run_becon_variant "$variant" "$env_id" "$seed" "$output_dir" "$BUDGET" "$ACTION_COST_COEF"
    done
  done
done

summary_metrics="feasible_hv,feasible_ut,mean_cost,violation_rate,story_full_observed_pref_l1,story_full_belief_pref_l1,story_full_fused_pref_l1,story_full_observed_budget_mae,story_full_belief_budget_mae,story_full_fused_budget_mae,story_history_gain,story_history_cost_delta,story_history_violation_delta"
python experiments/summarize_becon_ablation.py \
  --root "$RESULT_ROOT" \
  --metrics "$summary_metrics" \
  --output-prefix hidden_intent_summary

echo "[hidden_intent] complete: $RESULT_ROOT"
