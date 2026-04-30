#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${RESULT_ROOT:=${RESULTS_BASE}/locomotion}"
: "${SEEDS:=1}"
: "${TOTAL_STEPS:=500000}"
: "${EVAL_INTERVAL:=50000}"
: "${SAVE_INTERVAL:=50000}"
: "${EVAL_EPISODES:=3}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${ALGORITHMS:=becon cola q_pensieve cmorl gpi_ls}"

# display_name|reward_dim|becon_env|cola_env|q_pensieve_env|cmorl_env
SPECS=(
  "MO-Hopper-2d|2|MO-Hopper-2d|MO-Hopper-2d|MO-Hopper-2d|MO-Hopper-2d"
  "MO-HalfCheetah-2d|2|MO-HalfCheetah-2d|MO-HalfCheetah-2d|MO-HalfCheetah-2d|MO-HalfCheetah-2d"
  "MO-HalfCheetah-5d|5|MO-HalfCheetah-5d|MO-HalfCheetah-5d|MO-HalfCheetah-5d|MO-HalfCheetah-5d"
  "MO-Ant-2d|2|MO-Ant-2d|MO-Ant-2d|MO-Ant-2d|MO-Ant-2d"
  "MO-Ant-3d|3|MO-Ant-3d|MO-Ant-3d|MO-Ant-3d|MO-Ant-3d"
  "MO-Ant-4d|4|MO-Ant-4d|MO-Ant-4d|MO-Ant-4d|MO-Ant-4d"
  "MO-Ant-5d|5|MO-Ant-5d|MO-Ant-5d|MO-Ant-5d|MO-Ant-5d"
  "MO-Walker2d-3d|3|MO-Walker2d-3d|MO-Walker2d-3d|MO-Walker2d-3d|MO-Walker2d-3d"
  "MO-Swimmer-2d|2|MO-Swimmer-2d|MO-Swimmer-2d|MO-Swimmer-2d|MO-Swimmer-2d"
  "MO-Humanoid|2|MO-Humanoid-2d|MO-Humanoid-2d|MO-Humanoid-2d|MO-Humanoid-2d"
)

exp_configure_device_args

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"

for seed in $SEEDS; do
  for spec in "${SPECS[@]}"; do
    IFS="|" read -r display_name reward_dim becon_env cola_env qp_env cmorl_env <<< "$spec"
    exp_is_selected "$display_name" "$becon_env" "$cola_env" "$qp_env" "$cmorl_env" || continue

    env_dir="$(exp_sanitize_name "$display_name")"
    output_root="$RESULT_ROOT/$env_dir/seed${seed}"

    echo "=== [locomotion] env=$display_name reward_dim=$reward_dim seed=$seed output=$output_root ==="

    if exp_alg_enabled "becon"; then
      if [[ "$becon_env" != "-" ]]; then
        exp_run_becon "$becon_env" "$seed" "$output_root/becon" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "locomotion" "$display_name" "becon" "no local runner mapping"
      fi
    fi

    if exp_alg_enabled "cola"; then
      if [[ "$cola_env" != "-" ]]; then
        exp_run_cola "$cola_env" "$seed" "$output_root/cola" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "locomotion" "$display_name" "cola" "no local runner mapping"
      fi
    fi

    if exp_alg_enabled "q_pensieve"; then
      if [[ "$qp_env" != "-" ]]; then
        exp_run_qpensieve "$qp_env" "$seed" "$output_root/q_pensieve" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "locomotion" "$display_name" "q_pensieve" "no local runner mapping"
      fi
    fi

    if exp_alg_enabled "gpi_ls"; then
      if [[ "$becon_env" != "-" ]]; then
        exp_run_gpils "$becon_env" "$reward_dim" "$seed" "$output_root/gpi_ls" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "locomotion" "$display_name" "gpi_ls" "no local runner mapping"
      fi
    fi

    if exp_alg_enabled "cmorl"; then
      if [[ "$cmorl_env" != "-" ]]; then
        exp_run_cmorl_paper "$cmorl_env" "$reward_dim" "$seed" "$output_root/cmorl" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "locomotion" "$display_name" "cmorl" "no local runner mapping"
      fi
    fi
  done
done

echo "[locomotion] complete: $RESULT_ROOT"
