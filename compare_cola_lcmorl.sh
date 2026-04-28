#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

ENV_ID="${ENV_ID:-MO-Ant-2d}"
SEED="${SEED:-1}"
TOTAL_STEPS="${TOTAL_STEPS:-300000}"
DEVICE="${DEVICE:-cuda:0}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
WANDB_MODE="${WANDB_MODE:-disabled}"
LCMORL_EVAL_PREFERENCES="${LCMORL_EVAL_PREFERENCES:-201}"
EVAL_INTERVAL="${EVAL_INTERVAL:-50000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-50000}"
EVAL_EPISODES="${EVAL_EPISODES:-3}"

COLA_LOG_DIR="${COLA_LOG_DIR:-$ROOT_DIR/COLA/logs/${ENV_ID}/MOSAC_with_Ep_recorder-set0-buf0-seed${SEED}_freq1000}"
COLA_RESULTS_DIR="${COLA_RESULTS_DIR:-$COLA_LOG_DIR/results}"
LCMORL_OUTPUT_DIR="${LCMORL_OUTPUT_DIR:-$ROOT_DIR/LCMORL/results/compare_${ENV_ID}_seed${SEED}_steps${TOTAL_STEPS}}"

if [[ "$DEVICE" == cpu* ]]; then
  COLA_DEVICE_ARGS=(--cpu)
else
  COLA_DEVICE_ARGS=(--cuda --cuda_device "$CUDA_DEVICE")
fi

echo "[compare] env=$ENV_ID seed=$SEED steps=$TOTAL_STEPS device=$DEVICE"
echo "[note] Script nay so sanh cong bang theo cung env/seed/step budget/device."
echo "[note] Cac thanh phan constraint rieng cua LCMORL duoc tat de baseline khong bi lech dieu kien."
echo "[note] LCMORL eval_preferences=$LCMORL_EVAL_PREFERENCES de khop mat do test voi COLA tren bai toan 2 objective."
echo "[note] Ca hai ben cung eval/save moi $EVAL_INTERVAL step va dung $EVAL_EPISODES eval episodes."

echo
echo "[1/2] Run COLA"
(
  cd "$ROOT_DIR/COLA"
  WANDB_MODE="$WANDB_MODE" python -u main.py \
    --env_id "$ENV_ID" \
    --seed "$SEED" \
    --num_steps "$TOTAL_STEPS" \
    --eval_interval "$EVAL_INTERVAL" \
    --save_interval "$SAVE_INTERVAL" \
    --eval_episodes "$EVAL_EPISODES" \
    --log_dir "$COLA_LOG_DIR" \
    --results_dir "$COLA_RESULTS_DIR" \
    "${COLA_DEVICE_ARGS[@]}" \
    --Use_Critic_Preference \
    --Use_Policy_Preference \
    --Policy_use_latent \
    --Policy_use_s \
    --Policy_use_w \
    --Critic_use_both \
    --Critic_use_s \
    --Critic_use_a \
    --latent_dim 50 \
    --regular_alpha 0.001 \
    --regular_bar 0.25
)

echo
echo "[2/2] Run LCMORL"
(
  cd "$ROOT_DIR"
  WANDB_MODE="$WANDB_MODE" python -u -m LCMORL.main \
    --env-id "$ENV_ID" \
    --seed "$SEED" \
    --total-steps "$TOTAL_STEPS" \
    --device "$DEVICE" \
    --eval-preferences "$LCMORL_EVAL_PREFERENCES" \
    --eval-preference-scheme cola \
    --prioritized-replay \
    --use-pcgrad \
    --num-atoms 51 \
    --contrastive-coef 0.1 \
    --constraint-coef 0.0 \
    --budget 0.0 \
    --action-cost-coef 0.0 \
    --preference-mode drift \
    --preference-refresh-steps 50 \
    --preference-drift 0.2 \
    --eval-episodes "$EVAL_EPISODES" \
    --eval-interval "$EVAL_INTERVAL" \
    --save-interval "$SAVE_INTERVAL" \
    --output-dir "$LCMORL_OUTPUT_DIR"
)

echo
echo "[done] COLA log dir: $COLA_LOG_DIR"
echo "[done] COLA results dir: $COLA_RESULTS_DIR"
echo "[done] LCMORL output dir: $LCMORL_OUTPUT_DIR"
echo "[done] LCMORL logs dir: $LCMORL_OUTPUT_DIR/logs"
echo "[done] LCMORL results dir: $LCMORL_OUTPUT_DIR/results"
