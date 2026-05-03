#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

default_source_root="${REPO_ROOT}/main_results/comparison_runs/main/locomotion"
if [[ ! -d "$default_source_root" ]]; then
  default_source_root="${RESULTS_BASE}/locomotion"
fi

: "${SOURCE_ROOT:=$default_source_root}"
: "${RESULT_ROOT:=${RESULTS_BASE}/drift_eval_from_locomotion}"
: "${SEEDS:=1}"
: "${EVAL_EPISODES:=3}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${ALGORITHMS:=cola q_pensieve gpi_ls}"
: "${EVAL_CHECKPOINT_STEP:=latest}"

# Match the drift-story setting used by experiments/run_drift_comparison.sh.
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

latest_checkpoint() {
  local run_dir="$1"
  find "$run_dir" -type f -name "checkpoint_*.pt" 2>/dev/null | sort -V | tail -n 1
}

checkpoint_for_step() {
  local run_dir="$1"
  local step="$2"
  if [[ "$step" == "latest" ]]; then
    latest_checkpoint "$run_dir"
    return 0
  fi
  find "$run_dir" -type f -name "checkpoint_${step}.pt" 2>/dev/null | sort -V | tail -n 1
}

run_eval_checkpoint() {
  local algorithm="$1"
  local checkpoint="$2"
  local output_dir="$3"

  case "$algorithm" in
    cola)
      python COLA/eval_checkpoint.py \
        --checkpoint "$checkpoint" \
        --eval-episodes "$EVAL_EPISODES" \
        --output-dir "$output_dir/results" \
        --device "$DEVICE" \
        --comparison-budget "$BUDGET" \
        --comparison-action-cost-coef "$ACTION_COST_COEF"
      ;;
    q_pensieve)
      python Q-Pensieve/eval_checkpoint.py \
        --checkpoint "$checkpoint" \
        --eval-episodes "$EVAL_EPISODES" \
        --output-dir "$output_dir/results" \
        --device "$DEVICE"
      ;;
    gpi_ls)
      python -m GPI_LS.eval_checkpoint \
        --checkpoint "$checkpoint" \
        --eval-episodes "$EVAL_EPISODES" \
        --output-dir "$output_dir" \
        --device "$DEVICE" \
        --budget "$BUDGET" \
        --action-cost-coef "$ACTION_COST_COEF"
      ;;
    becon)
      python -m BECON.eval_checkpoint \
        --checkpoint "$checkpoint" \
        --eval-episodes "$EVAL_EPISODES" \
        --output-dir "$output_dir" \
        --device "$DEVICE"
      ;;
    cmorl)
      exp_skip "drift_eval_from_locomotion" "$output_dir" "$algorithm" "offline drift trajectory eval is not wired for C-MORL checkpoints"
      ;;
    *)
      echo "Unknown algorithm '$algorithm'." >&2
      return 1
      ;;
  esac
}

# display_name|reward_dim
SPECS=(
  "MO-HalfCheetah-2d|2"
  "MO-Ant-3d|3"
  "MO-Ant-4d|4"
  "MO-HalfCheetah-5d|5"
)

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"

echo "=== [drift_eval_from_locomotion] source=$SOURCE_ROOT output=$RESULT_ROOT algorithms=$ALGORITHMS checkpoint=$EVAL_CHECKPOINT_STEP ==="

for seed in $SEEDS; do
  for spec in "${SPECS[@]}"; do
    IFS="|" read -r display_name reward_dim <<< "$spec"
    exp_is_selected "$display_name" || continue

    env_dir="$(exp_sanitize_name "$display_name")"
    for algorithm in $ALGORITHMS; do
      exp_alg_enabled "$algorithm" || continue

      source_run_dir="$SOURCE_ROOT/$env_dir/seed${seed}/$algorithm"
      output_dir="$RESULT_ROOT/$env_dir/seed${seed}/$algorithm"
      if [[ ! -d "$source_run_dir" ]]; then
        exp_skip "drift_eval_from_locomotion" "$display_name" "$algorithm" "missing source run dir: $source_run_dir"
        continue
      fi

      checkpoint="$(checkpoint_for_step "$source_run_dir" "$EVAL_CHECKPOINT_STEP")"
      if [[ -z "$checkpoint" ]]; then
        exp_skip "drift_eval_from_locomotion" "$display_name" "$algorithm" "missing checkpoint step=$EVAL_CHECKPOINT_STEP under $source_run_dir"
        continue
      fi

      mkdir -p "$output_dir"
      echo "=== [drift_eval_from_locomotion] env=$display_name reward_dim=$reward_dim seed=$seed algorithm=$algorithm checkpoint=$checkpoint output=$output_dir ==="
      run_eval_checkpoint "$algorithm" "$checkpoint" "$output_dir"
    done
  done
done

summary_metrics="hv,ut,ed,front_size,mean_cost,violation_rate,feasible_hv,feasible_ut,story_full_scalarized_return_per_step,story_observed_only_scalarized_return_per_step,story_history_gain,story_full_post_change_utility,story_full_violation_rate,story_full_mean_cost,story_full_observed_pref_l1,story_full_observed_budget_mae"
python experiments/summarize_comparison_runs.py \
  --root "$RESULT_ROOT" \
  --metrics "$summary_metrics" \
  --output-prefix drift_eval_from_locomotion_summary

echo "[drift_eval_from_locomotion] complete: $RESULT_ROOT"
