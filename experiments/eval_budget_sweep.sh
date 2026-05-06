#!/usr/bin/env bash
set -euo pipefail

user_algorithms_was_set="${ALGORITHMS+x}"
user_seeds_was_set="${SEEDS+x}"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

default_source_root="${REPO_ROOT}/main_results/comparison_runs/main/locomotion"
if [[ ! -d "$default_source_root" ]]; then
  default_source_root="${RESULTS_BASE}/locomotion"
fi

: "${SOURCE_ROOT:=$default_source_root}"
: "${RESULT_ROOT:=${REPO_ROOT}/main_results/comparison_runs/ablation/budget_sweep}"
if [[ -z "$user_seeds_was_set" ]]; then
  SEEDS="1"
fi
if [[ -z "$user_algorithms_was_set" ]]; then
  ALGORITHMS="becon cola"
fi
: "${BUDGET_SWEEP_VALUES:=0.005 0.01 0.02}"
: "${EVAL_EPISODES:=3}"
: "${DEVICE:=auto}"
: "${ACTION_COST_COEF:=0.01}"
: "${EVAL_CHECKPOINT_STEPS:=latest}"
: "${WRITE_SUMMARY:=1}"

# This is an eval-only sweep. Do not attach drift-story metrics from the generic
# comparison evaluator even if the caller has drift env vars exported.
export COMPARISON_DRIFT_EVAL=0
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

budget_label() {
  local budget="$1"
  printf '%s' "$budget" | tr -c '0-9A-Za-z_-' 'p'
}

run_eval_checkpoint() {
  local algorithm="$1"
  local checkpoint="$2"
  local output_dir="$3"
  local step="$4"
  local budget="$5"

  case "$algorithm" in
    becon)
      python -m BECON.eval_checkpoint \
        --checkpoint "$checkpoint" \
        --eval-episodes "$EVAL_EPISODES" \
        --output-dir "$output_dir" \
        --step "$step" \
        --device "$DEVICE" \
        --budget "$budget" \
        --action-cost-coef "$ACTION_COST_COEF" \
        --disable-story-eval
      ;;
    cola)
      python COLA/eval_checkpoint.py \
        --checkpoint "$checkpoint" \
        --eval-episodes "$EVAL_EPISODES" \
        --output-dir "$output_dir/results" \
        --step "$step" \
        --device "$DEVICE" \
        --comparison-budget "$budget" \
        --comparison-action-cost-coef "$ACTION_COST_COEF"
      ;;
    *)
      exp_skip "budget_sweep" "-" "$algorithm" "only becon and cola are supported"
      ;;
  esac
}

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"

echo "=== [budget_sweep] source=$SOURCE_ROOT output=$RESULT_ROOT algorithms=$ALGORITHMS budgets=$BUDGET_SWEEP_VALUES checkpoints=$EVAL_CHECKPOINT_STEPS seeds=$SEEDS ==="

for seed in $SEEDS; do
  while IFS= read -r dataset_dir; do
    display_name="$(basename "$dataset_dir")"
    env_dir="$(exp_sanitize_name "$display_name")"
    exp_is_selected "$display_name" "$env_dir" || continue

    for algorithm in $ALGORITHMS; do
      if [[ "$algorithm" != "becon" && "$algorithm" != "cola" ]]; then
        exp_skip "budget_sweep" "$display_name" "$algorithm" "only becon and cola are supported"
        continue
      fi

      source_run_dir="$(source_run_dir_for "$env_dir" "$seed" "$algorithm")"
      if [[ -z "$source_run_dir" || ! -d "$source_run_dir" ]]; then
        exp_skip "budget_sweep" "$display_name" "$algorithm" "missing source run dir: $source_run_dir"
        continue
      fi

      mapfile -t checkpoints < <(checkpoints_for_steps "$source_run_dir" "$EVAL_CHECKPOINT_STEPS")
      if [[ "${#checkpoints[@]}" -eq 0 ]]; then
        exp_skip "budget_sweep" "$display_name" "$algorithm" "missing checkpoints steps=$EVAL_CHECKPOINT_STEPS under $source_run_dir"
        continue
      fi

      for budget in $BUDGET_SWEEP_VALUES; do
        label="$(budget_label "$budget")"
        output_dir="$RESULT_ROOT/$env_dir/seed${seed}/${algorithm}_budget_${label}"
        mkdir -p "$output_dir"

        for checkpoint in "${checkpoints[@]}"; do
          [[ -z "$checkpoint" ]] && continue
          step="$(checkpoint_step "$checkpoint")"
          echo "=== [budget_sweep] env=$display_name seed=$seed algorithm=$algorithm budget=$budget step=$step checkpoint=$checkpoint output=$output_dir ==="
          run_eval_checkpoint "$algorithm" "$checkpoint" "$output_dir" "$step" "$budget"
        done
      done
    done
  done < <(find "$SOURCE_ROOT" -mindepth 1 -maxdepth 1 -type d | sort)
done

if [[ "$WRITE_SUMMARY" == "1" ]]; then
  summary_metrics="budget,mean_cost,violation_rate,feasible_hv,feasible_ut,feasible_front_size,hv,ut,ed,front_size"
  python experiments/summarize_comparison_runs.py \
    --root "$RESULT_ROOT" \
    --metrics "$summary_metrics" \
    --output-prefix budget_sweep_summary
fi

echo "[budget_sweep] complete: $RESULT_ROOT"
