#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

default_source_root="${REPO_ROOT}/main_results/comparison_runs/main/locomotion"
if [[ ! -d "$default_source_root" ]]; then
  default_source_root="${REPO_ROOT}/main_results/comparison_runs/ablation/becon"
fi

: "${SOURCE_ROOT:=$default_source_root}"
: "${RESULT_ROOT:=${REPO_ROOT}/main_results/comparison_runs/eval/obs_noise_sweep}"
: "${SEEDS:=1}"
: "${VARIANTS:=belief_feasible}"
: "${OBS_NOISE_VALUES:=0 0.15 0.30 0.50}"
: "${EVAL_CHECKPOINT_STEPS:=latest}"
: "${EVAL_EPISODES:=3}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"

# Keep the drift process fixed while sweeping only observed-preference noise.
: "${BECON_STORY_EVAL_EPISODES:=5}"
: "${BECON_STORY_EVAL_ADAPTATION_WINDOW:=20}"
: "${BECON_EVAL_PREFERENCES:=201}"
: "${BECON_EVAL_PREFERENCE_SCHEME:=cola}"

export PYTHONUNBUFFERED=1

# display_name|reward_dim|becon_env
SPECS=(
  "MO-HalfCheetah-2d|2|MO-HalfCheetah-2d"
  "MO-Ant-4d|4|MO-Ant-4d"
  "MO-HalfCheetah-5d|5|MO-HalfCheetah-5d"
)

latest_checkpoint() {
  local run_dir="$1"
  find "$run_dir" -type f -name "checkpoint_*.pt" 2>/dev/null | sort -V | tail -n 1
}

source_run_dir_for() {
  local env_dir="$1"
  local seed="$2"
  local variant="$3"
  local seed_dir="$SOURCE_ROOT/$env_dir/seed${seed}"
  local candidate="$seed_dir/$variant"

  if [[ -d "$candidate" ]]; then
    echo "$candidate"
    return 0
  fi

  if [[ "$variant" == "belief_feasible" && -d "$seed_dir/becon" ]]; then
    echo "$seed_dir/becon"
    return 0
  fi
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

noise_label() {
  printf '%s' "$1" | tr -c '0-9A-Za-z_-' 'p'
}

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"

echo "=== [obs_noise_sweep] source=$SOURCE_ROOT output=$RESULT_ROOT variants=$VARIANTS sigmas=$OBS_NOISE_VALUES checkpoints=$EVAL_CHECKPOINT_STEPS seeds=$SEEDS ==="

for seed in $SEEDS; do
  for spec in "${SPECS[@]}"; do
    IFS="|" read -r display_name reward_dim becon_env <<< "$spec"
    env_dir="$(exp_sanitize_name "$display_name")"
    exp_is_selected "$display_name" "$becon_env" || continue

    for variant in $VARIANTS; do
      source_run_dir="$(source_run_dir_for "$env_dir" "$seed" "$variant")"
      if [[ ! -d "$source_run_dir" ]]; then
        exp_skip "obs_noise_sweep" "$display_name" "$variant" "missing source run dir: $source_run_dir"
        continue
      fi

      mapfile -t checkpoints < <(checkpoints_for_steps "$source_run_dir" "$EVAL_CHECKPOINT_STEPS")
      if [[ "${#checkpoints[@]}" -eq 0 ]]; then
        exp_skip "obs_noise_sweep" "$display_name" "$variant" "missing checkpoints steps=$EVAL_CHECKPOINT_STEPS under $source_run_dir"
        continue
      fi

      for checkpoint in "${checkpoints[@]}"; do
        [[ -z "$checkpoint" ]] && continue
        step="$(checkpoint_step "$checkpoint")"
        for sigma_obs in $OBS_NOISE_VALUES; do
          label="$(noise_label "$sigma_obs")"
          output_dir="$RESULT_ROOT/$env_dir/seed${seed}/${variant}_sigma_obs_${label}"
          echo "=== [obs_noise_sweep] env=$display_name reward_dim=$reward_dim seed=$seed variant=$variant step=$step sigma_obs=$sigma_obs checkpoint=$checkpoint output=$output_dir ==="
          python -m BECON.eval_checkpoint \
            --checkpoint "$checkpoint" \
            --eval-preferences "$BECON_EVAL_PREFERENCES" \
            --eval-preference-scheme "$BECON_EVAL_PREFERENCE_SCHEME" \
            --eval-episodes "$EVAL_EPISODES" \
            --story-eval-episodes "$BECON_STORY_EVAL_EPISODES" \
            --story-eval-adaptation-window "$BECON_STORY_EVAL_ADAPTATION_WINDOW" \
            --preference-observation-noise "$sigma_obs" \
            --budget "$BUDGET" \
            --action-cost-coef "$ACTION_COST_COEF" \
            --output-dir "$output_dir" \
            --step "$step" \
            --device "$DEVICE"
        done
      done
    done
  done
done

summary_metrics="delta_fused,delta_exp,delta_inf,sr,story_history_gain,story_full_scalarized_return_per_step,story_full_observed_pref_l1,story_full_belief_pref_l1,story_full_fused_pref_l1"
python experiments/summarize_comparison_runs.py \
  --root "$RESULT_ROOT" \
  --metrics "$summary_metrics" \
  --output-prefix obs_noise_sweep_summary

echo "[obs_noise_sweep] complete: $RESULT_ROOT"
