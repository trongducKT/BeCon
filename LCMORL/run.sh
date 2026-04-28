#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

MODE="${1:-full}"
ENV_ID="${ENV_ID:-MO-Ant-2d}"
SEED="${SEED:-1}"
DEVICE="${DEVICE:-cuda:0}"
TOTAL_STEPS="${TOTAL_STEPS:-300000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-50000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-100000}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./LCMORL/results}"

COMMON_ARGS=(
  --env-id "$ENV_ID"
  --total-steps "$TOTAL_STEPS"
  --batch-size 256
  --memory-size 1000000
  --start-steps 10000
  --updates-per-step 1
  --gamma 0.99
  --tau 0.005
  --latent-dim 64
  --actor-lr 3e-4
  --main-lr 3e-4
  --lagrange-lr 1e-4
  --eval-preferences 24
  --eval-episodes 3
  --log-interval 5000
  --eval-interval "$EVAL_INTERVAL"
  --save-interval "$SAVE_INTERVAL"
  --seed "$SEED"
  --device "$DEVICE"
  --action-cost-coef 0.05
  --budget 0.05
  --dynamic-budget
  --budget-min 0.02
  --budget-max 0.08
  --budget-refresh-steps 50
  --budget-drift 0.25
  --contrastive-coef 0.1
  --contrastive-temperature 0.1
  --projector-dim 64
  --num-atoms 51
  --value-min -500
  --value-max 500
)

run_case() {
  local name="$1"
  shift
  echo "[run] $name"
  python -m LCMORL.main "${COMMON_ARGS[@]}" --output-dir "$OUTPUT_ROOT/$name" "$@"
}

case "$MODE" in
  full)
    run_case "full_${ENV_ID}_seed${SEED}" \
      --constraint-coef 1.0 \
      --prioritized-replay \
      --use-pcgrad \
      --preference-mode drift \
      --preference-refresh-steps 50 \
      --preference-drift 0.2
    ;;
  no_intent)
    run_case "no_intent_${ENV_ID}_seed${SEED}" \
      --disable-intent \
      --intent-mix 0.0 \
      --intent-coef 0.0 \
      --intent-transition-coef 0.0 \
      --constraint-coef 1.0 \
      --prioritized-replay \
      --use-pcgrad \
      --preference-mode drift \
      --preference-refresh-steps 50 \
      --preference-drift 0.2
    ;;
  static_pref)
    run_case "static_pref_${ENV_ID}_seed${SEED}" \
      --constraint-coef 1.0 \
      --prioritized-replay \
      --use-pcgrad \
      --preference-mode episode
    ;;
  all)
    "$0" full
    "$0" no_intent
    "$0" static_pref
    ;;
  study_2d_4d)
    ABLA_ENVS="${ABLA_ENVS:-MO-Ant-2d MO-Ant-4d}"
    ABLA_MODES="${ABLA_MODES:-full no_intent static_pref}"
    for env in $ABLA_ENVS; do
      for mode in $ABLA_MODES; do
        echo "[study] env=$env mode=$mode steps=$TOTAL_STEPS seed=$SEED"
        ENV_ID="$env" \
        SEED="$SEED" \
        DEVICE="$DEVICE" \
        TOTAL_STEPS="$TOTAL_STEPS" \
        EVAL_INTERVAL="$EVAL_INTERVAL" \
        SAVE_INTERVAL="$SAVE_INTERVAL" \
        OUTPUT_ROOT="$OUTPUT_ROOT" \
        "$0" "$mode"
      done
    done
    ;;
  *)
    echo "Unknown mode: $MODE"
    echo "Usage: $0 [full|no_intent|static_pref|all|study_2d_4d]"
    exit 1
    ;;
esac
