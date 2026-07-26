#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${SOURCE_ROOT:=${REPO_ROOT}/main_results/comparison_runs/main/locomotion}"
: "${RESULT_ROOT:=${REPO_ROOT}/main_results/comparison_runs/eval/theorem_diagnostics_checkpoints}"
: "${SEEDS:=1}"
: "${CHECKPOINT_STEPS:=100000 300000 500000 1000000}"
: "${EVAL_EPISODES:=3}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"

# Fixed drift/story protocol for fair checkpoint-to-checkpoint comparison.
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
: "${BECON_STORY_EVAL_EPISODES:=5}"
: "${BECON_STORY_EVAL_ADAPTATION_WINDOW:=20}"

export PYTHONUNBUFFERED=1

# display_name|reward_dim|becon_env
SPECS=(
  "MO-Ant-4d|4|MO-Ant-4d"
  "MO-Ant-5d|5|MO-Ant-5d"
)

checkpoint_for_step() {
  local run_dir="$1"
  local step="$2"
  find "$run_dir" -type f -name "checkpoint_${step}.pt" 2>/dev/null | sort -V | head -n 1
}

step_label() {
  case "$1" in
    100000) echo "0p1M" ;;
    300000) echo "0p3M" ;;
    500000) echo "0p5M" ;;
    1000000) echo "1M" ;;
    *) printf '%s' "$1" | tr -c '0-9A-Za-z_-' 'p' ;;
  esac
}

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"

echo "=== [theorem_diagnostics] source=$SOURCE_ROOT output=$RESULT_ROOT steps=$CHECKPOINT_STEPS seeds=$SEEDS ==="

for seed in $SEEDS; do
  for spec in "${SPECS[@]}"; do
    IFS="|" read -r display_name reward_dim becon_env <<< "$spec"
    env_dir="$(exp_sanitize_name "$display_name")"
    exp_is_selected "$display_name" "$becon_env" || continue

    run_dir="$SOURCE_ROOT/$env_dir/seed${seed}/becon"
    if [[ ! -d "$run_dir" ]]; then
      exp_skip "theorem_diagnostics" "$display_name" "becon" "missing source run dir: $run_dir"
      continue
    fi

    for step in $CHECKPOINT_STEPS; do
      checkpoint="$(checkpoint_for_step "$run_dir" "$step")"
      if [[ -z "$checkpoint" ]]; then
        exp_skip "theorem_diagnostics" "$display_name" "becon" "missing checkpoint step=$step under $run_dir"
        continue
      fi

      label="$(step_label "$step")"
      output_dir="$RESULT_ROOT/$env_dir/seed${seed}/checkpoint_${label}"
      echo "=== [theorem_diagnostics] env=$display_name reward_dim=$reward_dim seed=$seed step=$step checkpoint=$checkpoint output=$output_dir ==="
      python -m BECON.eval_checkpoint \
        --checkpoint "$checkpoint" \
        --story-only \
        --eval-episodes "$EVAL_EPISODES" \
        --story-eval-episodes "$BECON_STORY_EVAL_EPISODES" \
        --story-eval-adaptation-window "$BECON_STORY_EVAL_ADAPTATION_WINDOW" \
        --preference-mode "$BECON_PREFERENCE_MODE" \
        --preference-refresh-steps "$BECON_PREFERENCE_REFRESH_STEPS" \
        --preference-drift "$BECON_PREFERENCE_DRIFT" \
        --preference-observation-noise "$BECON_PREFERENCE_OBSERVATION_NOISE" \
        --dynamic-budget \
        --budget "$BUDGET" \
        --budget-min "$BECON_BUDGET_MIN" \
        --budget-max "$BECON_BUDGET_MAX" \
        --budget-refresh-steps "$BECON_BUDGET_REFRESH_STEPS" \
        --budget-drift "$BECON_BUDGET_DRIFT" \
        --budget-observation-delay "$BECON_BUDGET_OBSERVATION_DELAY" \
        --budget-observation-noise "$BECON_BUDGET_OBSERVATION_NOISE" \
        --action-cost-coef "$ACTION_COST_COEF" \
        --output-dir "$output_dir" \
        --step "$step" \
        --device "$DEVICE"
    done
  done
done

summary_metrics="delta_omega,delta_budget,epsilon_cost,delta_fused,delta_exp,delta_inf,story_full_delta_omega_exp,story_full_delta_omega_inf,story_full_delta_omega_fused,story_full_delta_budget_exp,story_full_delta_budget_inf,story_full_delta_budget_fused,gate_alpha_mean,uncertainty_mean,uncertainty_delta_omega_inf_spearman,sr"
python experiments/summarize_comparison_runs.py \
  --root "$RESULT_ROOT" \
  --metrics "$summary_metrics" \
  --output-prefix theorem_diagnostics_checkpoints_summary

echo "[theorem_diagnostics] complete: $RESULT_ROOT"
