#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${RESULT_ROOT:=${RESULTS_BASE}/discrete_becon_improvement}"
: "${SEEDS:=1}"
: "${TOTAL_STEPS:=500000}"
: "${EVAL_INTERVAL:=50000}"
: "${SAVE_INTERVAL:=50000}"
: "${EVAL_EPISODES:=3}"
: "${DISCRETE_MAX_EPISODE_STEPS:=${CLASSIC_MAX_EPISODE_STEPS:-500}}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${VARIANTS:=becon discrete_no_cost discrete_plain discrete_curriculum discrete_updates2_low_entropy}"

export CLASSIC_MAX_EPISODE_STEPS="$DISCRETE_MAX_EPISODE_STEPS"
export PYTHONUNBUFFERED=1

if [[ -n "${PYTHONWARNINGS:-}" ]]; then
  export PYTHONWARNINGS="${PYTHONWARNINGS},ignore:pkg_resources is deprecated as an API:UserWarning"
else
  export PYTHONWARNINGS="ignore:pkg_resources is deprecated as an API:UserWarning"
fi

require_discrete_deps() {
  if python -c "import Box2D" >/dev/null 2>&1; then
    return 0
  fi
  echo "run_discrete_becon_improvement.sh requires the Python package: Box2D for MO-Lunar-Lander-4d." >&2
  exit 1
}

# display_name|reward_dim|becon_env
SPECS=(
  "Minecart|3|Minecart-ContinuousProxy-v0"
  "MO-LunarLander-4d|4|MO-Lunar-Lander-4d"
)

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"
require_discrete_deps

for seed in $SEEDS; do
  for spec in "${SPECS[@]}"; do
    IFS="|" read -r display_name reward_dim becon_env <<< "$spec"
    exp_is_selected "$display_name" "$becon_env" || continue

    output_root="$RESULT_ROOT/$(exp_sanitize_name "$display_name")/seed${seed}"
    echo "=== [discrete_becon_improvement] env=$display_name reward_dim=$reward_dim seed=$seed output=$output_root ==="

    for variant in $VARIANTS; do
      variant_budget="$BUDGET"
      variant_action_cost_coef="$ACTION_COST_COEF"
      case "$variant" in
        discrete_no_cost|discrete_plain|discrete_curriculum|discrete_updates2_low_entropy)
          variant_budget="0.0"
          variant_action_cost_coef="0.0"
          ;;
      esac

      output_dir="$output_root/$variant"
      echo "=== [discrete_becon_improvement] variant=$variant budget=$variant_budget action_cost_coef=$variant_action_cost_coef output=$output_dir ==="
      exp_run_becon_variant "$variant" "$becon_env" "$seed" "$output_dir" "$variant_budget" "$variant_action_cost_coef"
    done
  done
done

python experiments/summarize_becon_ablation.py \
  --root "$RESULT_ROOT" \
  --metrics "hv,ut,ed,front_size,mean_cost,violation_rate,feasible_hv,feasible_ut,story_history_gain" \
  --output-prefix discrete_becon_improvement_summary

echo "[discrete_becon_improvement] complete: $RESULT_ROOT"
