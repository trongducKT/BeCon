#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${RESULT_ROOT:=${RESULTS_BASE}/games}"
: "${SEEDS:=1}"
: "${TOTAL_STEPS:=1000000}"
: "${EVAL_INTERVAL:=50000}"
: "${SAVE_INTERVAL:=50000}"
: "${EVAL_EPISODES:=3}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${ALGORITHMS:=lcmorl cola q_pensieve cmorl}"

export PYTHONUNBUFFERED=1

if [[ -n "${PYTHONWARNINGS:-}" ]]; then
  export PYTHONWARNINGS="${PYTHONWARNINGS},ignore:pkg_resources is deprecated as an API:UserWarning"
else
  export PYTHONWARNINGS="ignore:pkg_resources is deprecated as an API:UserWarning"
fi

exp_configure_device_args

exp_require_game_envs() {
  python - <<'PY'
import warnings
import sys

warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
    category=UserWarning,
)

missing = []
try:
    import mo_gymnasium as mo_gym  # noqa: F401
except ModuleNotFoundError:
    missing.append("mo-gymnasium")

try:
    import gym_super_mario_bros  # noqa: F401
except ModuleNotFoundError:
    missing.append("gym-super-mario-bros")

if missing:
    raise SystemExit(
        "run_games.sh requires these Python packages in the active environment: "
        + ", ".join(missing)
    )
PY
}

exp_require_game_envs

# display_name|reward_dim|lcmorl_env|cola_env|q_pensieve_env|cmorl_env
SPECS=(
  "Minecart|3|Minecart-ContinuousProxy-v0|Minecart-ContinuousProxy-v0|Minecart-ContinuousProxy-v0|Minecart-ContinuousProxy-v0"
  "MO-SuperMarioBros|5|MO-SuperMarioBros-ContinuousProxy-v0|MO-SuperMarioBros-ContinuousProxy-v0|MO-SuperMarioBros-ContinuousProxy-v0|MO-SuperMarioBros-ContinuousProxy-v0"
)

cd "$REPO_ROOT"
mkdir -p "$RESULT_ROOT"

for seed in $SEEDS; do
  for spec in "${SPECS[@]}"; do
    IFS="|" read -r display_name reward_dim lcmorl_env cola_env qp_env cmorl_env <<< "$spec"
    exp_is_selected "$display_name" "$lcmorl_env" "$cola_env" "$qp_env" "$cmorl_env" || continue

    env_dir="$(exp_sanitize_name "$display_name")"
    output_root="$RESULT_ROOT/$env_dir/seed${seed}"
    echo "=== [games] env=$display_name reward_dim=$reward_dim seed=$seed output=$output_root ==="

    if exp_alg_enabled "lcmorl"; then
      if [[ "$lcmorl_env" != "-" ]]; then
        exp_run_lcmorl "$lcmorl_env" "$seed" "$output_root/lcmorl" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "games" "$display_name" "lcmorl" "LCMORL expects continuous-control style environments"
      fi
    fi

    if exp_alg_enabled "cola"; then
      if [[ "$cola_env" != "-" ]]; then
        exp_run_cola "$cola_env" "$seed" "$output_root/cola" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "games" "$display_name" "cola" "COLA has no local game benchmark integration"
      fi
    fi

    if exp_alg_enabled "q_pensieve"; then
      if [[ "$qp_env" != "-" ]]; then
        exp_run_qpensieve "$qp_env" "$seed" "$output_root/q_pensieve" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "games" "$display_name" "q_pensieve" "Q-Pensieve has no local game benchmark integration"
      fi
    fi

    if exp_alg_enabled "cmorl"; then
      if [[ "$cmorl_env" != "-" ]]; then
        exp_run_cmorl_paper "$cmorl_env" "$reward_dim" "$seed" "$output_root/cmorl" "$BUDGET" "$ACTION_COST_COEF"
      else
        exp_skip "games" "$display_name" "cmorl" "no local MORL runner is wired for this game"
      fi
    fi
  done
done

echo "[games] complete: $RESULT_ROOT"
