#!/usr/bin/env bash
set -euo pipefail

user_algorithms_was_set="${ALGORITHMS+x}"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

default_source_root="${REPO_ROOT}/main_results/comparison_runs/main/locomotion"
if [[ ! -d "$default_source_root" ]]; then
  default_source_root="${RESULTS_BASE}/locomotion"
fi

: "${SOURCE_ROOT:=$default_source_root}"
: "${RESULT_ROOT:=${REPO_ROOT}/main_results/drift_comparison}"
: "${SEEDS:=1}"
: "${EVAL_EPISODES:=3}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
if [[ -z "$user_algorithms_was_set" ]]; then
  ALGORITHMS="cola q_pensieve gpi_ls"
fi
: "${EVAL_CHECKPOINT_STEPS:=latest}"
: "${SKIP_ENV_IDS:=MO-Ant-2d}"
: "${WRITE_SUMMARY:=0}"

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

exp_configure_device_args

latest_checkpoint() {
  local run_dir="$1"
  find "$run_dir" -type f -name "checkpoint_*.pt" 2>/dev/null | sort -V | tail -n 1
}

checkpoint_step() {
  local checkpoint="$1"
  basename "$checkpoint" | sed -E 's/^checkpoint_([0-9]+)\.pt$/\1/'
}

checkpoints_for_steps() {
  local run_dir="$1"
  local steps="$2"

  if [[ "$steps" == "latest" ]]; then
    latest_checkpoint "$run_dir"
    return 0
  fi

  if [[ "$steps" == "all" ]]; then
    local checkpoint step
    declare -A seen_steps=()
    while IFS= read -r checkpoint; do
      step="$(checkpoint_step "$checkpoint")"
      if [[ -z "${seen_steps[$step]:-}" ]]; then
        seen_steps[$step]=1
        echo "$checkpoint"
      fi
    done < <(find "$run_dir" -type f -name "checkpoint_*.pt" 2>/dev/null | sort -V)
    return 0
  fi

  local step
  for step in $steps; do
    find "$run_dir" -type f -name "checkpoint_${step}.pt" 2>/dev/null | sort -V | tail -n 1
  done
}

source_run_dir_for() {
  local env_dir="$1"
  local seed="$2"
  local algorithm="$3"
  local seed_dir="$SOURCE_ROOT/$env_dir/seed${seed}"
  local candidate="$seed_dir/$algorithm"

  if [[ -d "$candidate" ]]; then
    echo "$candidate"
    return 0
  fi

  if [[ -d "$seed_dir" ]]; then
    find "$seed_dir" -type d -name "$algorithm" 2>/dev/null | sort | head -n 1
  fi
}

exp_is_skipped_env() {
  local env_name="$1"
  local skipped
  for skipped in $SKIP_ENV_IDS; do
    if [[ "$env_name" == "$skipped" ]]; then
      return 0
    fi
  done
  return 1
}

run_eval_checkpoint() {
  local algorithm="$1"
  local checkpoint="$2"
  local output_dir="$3"
  local step="$4"

  case "$algorithm" in
    cola)
      python COLA/eval_checkpoint.py \
        --checkpoint "$checkpoint" \
        --eval-episodes "$EVAL_EPISODES" \
        --output-dir "$output_dir/results" \
        --step "$step" \
        --device "$DEVICE" \
        --comparison-budget "$BUDGET" \
        --comparison-action-cost-coef "$ACTION_COST_COEF"
      ;;
    q_pensieve)
      python Q-Pensieve/eval_checkpoint.py \
        --checkpoint "$checkpoint" \
        --eval-episodes "$EVAL_EPISODES" \
        --output-dir "$output_dir/results" \
        --step "$step" \
        --device "$DEVICE"
      ;;
    gpi_ls)
      python -m GPI_LS.eval_checkpoint \
        --checkpoint "$checkpoint" \
        --eval-episodes "$EVAL_EPISODES" \
        --output-dir "$output_dir" \
        --step "$step" \
        --results-only \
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

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"

echo "=== [drift_eval_from_locomotion] source=$SOURCE_ROOT output=$RESULT_ROOT algorithms=$ALGORITHMS checkpoints=$EVAL_CHECKPOINT_STEPS seeds=$SEEDS skip_envs=$SKIP_ENV_IDS ==="

for seed in $SEEDS; do
  while IFS= read -r dataset_dir; do
    display_name="$(basename "$dataset_dir")"
    env_dir="$(exp_sanitize_name "$display_name")"
    exp_is_selected "$display_name" "$env_dir" || continue
    if exp_is_skipped_env "$display_name"; then
      exp_skip "drift_eval_from_locomotion" "$display_name" "all" "SKIP_ENV_IDS"
      continue
    fi

    for algorithm in $ALGORITHMS; do
      exp_alg_enabled "$algorithm" || continue

      source_run_dir="$(source_run_dir_for "$env_dir" "$seed" "$algorithm")"
      output_dir="$RESULT_ROOT/$env_dir/seed${seed}/$algorithm"
      if [[ -z "$source_run_dir" || ! -d "$source_run_dir" ]]; then
        exp_skip "drift_eval_from_locomotion" "$display_name" "$algorithm" "missing source run dir: $source_run_dir"
        continue
      fi

      mapfile -t checkpoints < <(checkpoints_for_steps "$source_run_dir" "$EVAL_CHECKPOINT_STEPS")
      if [[ "${#checkpoints[@]}" -eq 0 ]]; then
        exp_skip "drift_eval_from_locomotion" "$display_name" "$algorithm" "missing checkpoints steps=$EVAL_CHECKPOINT_STEPS under $source_run_dir"
        continue
      fi

      mkdir -p "$output_dir"
      for checkpoint in "${checkpoints[@]}"; do
        [[ -z "$checkpoint" ]] && continue
        step="$(checkpoint_step "$checkpoint")"
        echo "=== [drift_eval_from_locomotion] env=$display_name seed=$seed algorithm=$algorithm step=$step checkpoint=$checkpoint output=$output_dir ==="
        run_eval_checkpoint "$algorithm" "$checkpoint" "$output_dir" "$step"
      done
    done
  done < <(find "$SOURCE_ROOT" -mindepth 1 -maxdepth 1 -type d | sort)
done

if [[ "$WRITE_SUMMARY" == "1" ]]; then
  summary_metrics="hv,ut,ed,front_size,mean_cost,violation_rate,feasible_hv,feasible_ut,story_full_scalarized_return_per_step,story_observed_only_scalarized_return_per_step,story_history_gain,story_full_post_change_utility,story_full_violation_rate,story_full_mean_cost,story_full_observed_pref_l1,story_full_observed_budget_mae"
  python experiments/summarize_comparison_runs.py \
    --root "$RESULT_ROOT" \
    --metrics "$summary_metrics" \
    --output-prefix drift_eval_from_locomotion_summary
fi

echo "[drift_eval_from_locomotion] complete: $RESULT_ROOT"
