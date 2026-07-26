#!/usr/bin/env bash

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "Source this file from an experiment runner." >&2
  exit 1
fi

EXPERIMENTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${EXPERIMENTS_DIR}/.." && pwd)"

: "${RESULTS_BASE:=${REPO_ROOT}/comparison_runs}"
: "${SEEDS:=1}"
: "${TOTAL_STEPS:=1000000}"
: "${EVAL_INTERVAL:=50000}"
: "${SAVE_INTERVAL:=50000}"
: "${EVAL_EPISODES:=3}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${ALGORITHMS:=becon cola q_pensieve cmorl gpi_ls}"
: "${WANDB_MODE:=disabled}"
: "${WANDB_DISABLED:=true}"
: "${WANDB_SILENT:=true}"
: "${WANDB_CONSOLE:=off}"

export WANDB_MODE WANDB_DISABLED WANDB_SILENT WANDB_CONSOLE

exp_sanitize_name() {
  local name="$1"
  echo "$name" | tr '/:' '__'
}

exp_is_selected() {
  if [[ -z "${ENV_IDS:-}" ]]; then
    return 0
  fi

  local candidate selected
  for candidate in "$@"; do
    [[ -z "$candidate" || "$candidate" == "-" ]] && continue
    for selected in $ENV_IDS; do
      if [[ "$selected" == "$candidate" ]]; then
        return 0
      fi
    done
  done
  return 1
}

exp_alg_enabled() {
  local needle="$1"
  local entry
  for entry in $ALGORITHMS; do
    if [[ "$entry" == "$needle" ]]; then
      return 0
    fi
  done
  return 1
}

exp_cuda_index() {
  if [[ "$DEVICE" == *:* ]]; then
    echo "${DEVICE##*:}"
  else
    echo "${CUDA_DEVICE:-0}"
  fi
}

exp_has_constraint() {
  local budget="$1"
  local action_cost_coef="$2"
  awk "BEGIN { exit !(($budget + 0.0) > 0.0 || ($action_cost_coef + 0.0) > 0.0) }"
}

exp_build_ref_point() {
  local env_id="$1"
  local reward_dim="$2"
  python - <<'PY' "$env_id" "$reward_dim"
import sys
from comparison.common import resolve_reference_point

env_id = sys.argv[1]
reward_dim = int(sys.argv[2])
ref = resolve_reference_point(env_id, reward_dim)
print(" ".join(str(float(value)) for value in ref))
PY
}

exp_cmorl_schedule() {
  local reward_dim="$1"
  case "$reward_dim" in
    2) echo "2000|1|0.005" ;;
    3) echo "1333|1|0.05" ;;
    4) echo "1000|1|0.1" ;;
    5) echo "800|1|0.2" ;;
    *)
      echo "Unsupported reward dimension '$reward_dim' for the shared C-MORL schedule." >&2
      return 1
      ;;
  esac
}

exp_configure_device_args() {
  local cuda_index
  cuda_index="$(exp_cuda_index)"

  EXP_COLA_DEVICE_ARGS=(--cpu)
  EXP_QP_DEVICE_ARGS=(--cpu)
  EXP_CMORL_DEVICE_ARGS=(--cpu)

  if [[ "$DEVICE" == cuda* ]]; then
    EXP_COLA_DEVICE_ARGS=(--cuda --cuda_device "$cuda_index")
    EXP_QP_DEVICE_ARGS=(--cuda --cuda_device "$cuda_index")
    EXP_CMORL_DEVICE_ARGS=(--cuda --cuda-device "$cuda_index")
  fi
}

exp_skip() {
  local group="$1"
  local env_name="$2"
  local alg_name="$3"
  local reason="$4"
  printf '[skip] group=%s env=%s alg=%s reason=%s\n' "$group" "$env_name" "$alg_name" "$reason"
}

exp_run_becon_variant() {
  local variant="$1"
  local env_id="$2"
  local seed="$3"
  local output_dir="$4"
  local budget="$5"
  local action_cost_coef="$6"

  local intent_enabled=1
  local use_feasibility=1
  local preference_mode="${BECON_PREFERENCE_MODE:-drift}"
  local preference_refresh_steps="${BECON_PREFERENCE_REFRESH_STEPS:-50}"
  local preference_drift="${BECON_PREFERENCE_DRIFT:-0.2}"
  local preference_observation_noise="${BECON_PREFERENCE_OBSERVATION_NOISE:-0.0}"
  local dynamic_budget="${BECON_DYNAMIC_BUDGET:-0}"
  local budget_min="${BECON_BUDGET_MIN:-}"
  local budget_max="${BECON_BUDGET_MAX:-}"
  local budget_refresh_steps="${BECON_BUDGET_REFRESH_STEPS:-50}"
  local budget_drift="${BECON_BUDGET_DRIFT:-0.2}"
  local budget_observation_delay="${BECON_BUDGET_OBSERVATION_DELAY:-0}"
  local budget_observation_noise="${BECON_BUDGET_OBSERVATION_NOISE:-0.0}"
  local history_length="${BECON_HISTORY_LENGTH:-8}"
  local belief_encoder="${BECON_BELIEF_ENCODER:-gru}"
  local belief_transformer_heads="${BECON_BELIEF_TRANSFORMER_HEADS:-4}"
  local belief_transformer_layers="${BECON_BELIEF_TRANSFORMER_LAYERS:-2}"
  local belief_tcn_layers="${BECON_BELIEF_TCN_LAYERS:-2}"
  local belief_tcn_kernel_size="${BECON_BELIEF_TCN_KERNEL_SIZE:-3}"
  local intent_mix="${BECON_INTENT_MIX:-0.5}"
  local fusion_mode="${BECON_FUSION_MODE:-uncertainty}"
  local intent_coef="${BECON_INTENT_COEF:-1.0}"
  local belief_kl_coef="${BECON_BELIEF_KL_COEF:-0.001}"
  local active_query_coef="${BECON_ACTIVE_QUERY_COEF:-0.0}"
  local intent_transition_coef="${BECON_INTENT_TRANSITION_COEF:-0.0}"
  local contrastive_coef="${BECON_CONTRASTIVE_COEF:-0.0}"
  local curriculum_prob="${BECON_CURRICULUM_PROB:-0.0}"
  local curriculum_ucb_coef="${BECON_CURRICULUM_UCB_COEF:-1.0}"
  local adaptive_value_support=1
  local constraint_warmup_steps="${BECON_CONSTRAINT_WARMUP_STEPS:-10000}"
  local budget_utilization_coef="${BECON_BUDGET_UTILIZATION_COEF:-0.2}"
  local budget_utilization_target="${BECON_BUDGET_UTILIZATION_TARGET:-0.9}"
  local constraint_coef="${BECON_CONSTRAINT_COEF:-0.5}"
  local dual_mode="${BECON_DUAL_MODE:-context}"
  local fixed_dual_penalty="${BECON_FIXED_DUAL_PENALTY:-1.0}"
  local memory_size="${BECON_MEMORY_SIZE:-1000000}"
  local start_steps="${BECON_START_STEPS:-10000}"
  local updates_per_step="${BECON_UPDATES_PER_STEP:-1}"
  local batch_size="${BECON_BATCH_SIZE:-256}"
  local actor_lr="${BECON_ACTOR_LR:-3e-4}"
  local main_lr="${BECON_MAIN_LR:-3e-4}"
  local entropy_coef="${BECON_ENTROPY_COEF:-0.2}"
  local log_interval="${BECON_LOG_INTERVAL:-1000}"
  local eval_preferences="${BECON_EVAL_PREFERENCES:-201}"
  local eval_preference_scheme="${BECON_EVAL_PREFERENCE_SCHEME:-cola}"
  local story_eval_episodes="${BECON_STORY_EVAL_EPISODES:-1}"
  local story_eval_adaptation_window="${BECON_STORY_EVAL_ADAPTATION_WINDOW:-10}"
  local disable_story_eval="${BECON_DISABLE_STORY_EVAL:-0}"

  case "$variant" in
    becon|adaptive_becon|belief_feasible|full)
      ;;
    context_dual|full_context_dual)
      dual_mode="context"
      ;;
    global_dual)
      dual_mode="global"
      ;;
    budget_only_dual|budget_dual)
      dual_mode="budget"
      ;;
    belief_only_dual|belief_dual)
      dual_mode="belief"
      ;;
    no_dual|fixed_penalty|fixed_dual)
      dual_mode="fixed"
      ;;
    observed_only|no_fusion)
      intent_mix="0.0"
      ;;
    no_uncertainty_gate|fixed_fusion|fixed_alpha_fusion)
      fusion_mode="fixed"
      ;;
    shuffled_uncertainty|shuffled_uncertainty_gate)
      fusion_mode="shuffled_uncertainty"
      ;;
    recurrent_concat|gru_concat)
      fusion_mode="recurrent_concat"
      intent_coef="0.0"
      ;;
    no_history_belief|no_context_gate)
      intent_enabled=0
      intent_mix="0.0"
      intent_coef="0.0"
      belief_kl_coef="0.0"
      active_query_coef="0.0"
      intent_transition_coef="0.0"
      ;;
    no_feasibility)
      use_feasibility=0
      budget_utilization_coef="0.0"
      constraint_warmup_steps="0"
      ;;
    static_value_support)
      adaptive_value_support=0
      ;;
    no_budget_utilization)
      budget_utilization_coef="0.0"
      ;;
    no_constraint_warmup)
      constraint_warmup_steps="0"
      ;;
    discrete_no_cost)
      use_feasibility=0
      budget_utilization_coef="0.0"
      constraint_warmup_steps="0"
      constraint_coef="0.0"
      ;;
    discrete_plain)
      intent_enabled=0
      intent_mix="0.0"
      intent_coef="0.0"
      belief_kl_coef="0.0"
      active_query_coef="0.0"
      intent_transition_coef="0.0"
      contrastive_coef="0.0"
      use_feasibility=0
      budget_utilization_coef="0.0"
      constraint_warmup_steps="0"
      constraint_coef="0.0"
      preference_mode="episode"
      preference_drift="0.0"
      preference_observation_noise="0.0"
      dynamic_budget="0"
      budget_observation_delay="0"
      budget_observation_noise="0.0"
      disable_story_eval="1"
      ;;
    discrete_curriculum)
      intent_enabled=0
      intent_mix="0.0"
      intent_coef="0.0"
      belief_kl_coef="0.0"
      active_query_coef="0.0"
      intent_transition_coef="0.0"
      contrastive_coef="0.0"
      use_feasibility=0
      budget_utilization_coef="0.0"
      constraint_warmup_steps="0"
      constraint_coef="0.0"
      preference_mode="episode"
      preference_drift="0.0"
      preference_observation_noise="0.0"
      dynamic_budget="0"
      budget_observation_delay="0"
      budget_observation_noise="0.0"
      curriculum_prob="${BECON_DISCRETE_CURRICULUM_PROB:-0.5}"
      curriculum_ucb_coef="${BECON_DISCRETE_CURRICULUM_UCB_COEF:-1.0}"
      disable_story_eval="1"
      ;;
    discrete_updates2_low_entropy)
      intent_enabled=0
      intent_mix="0.0"
      intent_coef="0.0"
      belief_kl_coef="0.0"
      active_query_coef="0.0"
      intent_transition_coef="0.0"
      contrastive_coef="0.0"
      use_feasibility=0
      budget_utilization_coef="0.0"
      constraint_warmup_steps="0"
      constraint_coef="0.0"
      preference_mode="episode"
      preference_drift="0.0"
      preference_observation_noise="0.0"
      dynamic_budget="0"
      budget_observation_delay="0"
      budget_observation_noise="0.0"
      updates_per_step="${BECON_DISCRETE_UPDATES_PER_STEP:-2}"
      entropy_coef="${BECON_DISCRETE_ENTROPY_COEF:-0.05}"
      disable_story_eval="1"
      ;;
    *)
      echo "Unknown BECON variant '$variant'." >&2
      return 1
      ;;
  esac

  mkdir -p "$output_dir"

  local -a cmd=(
    python -m BECON.main
    --env-id "$env_id"
    --device "$DEVICE"
    --seed "$seed"
    --total-steps "$TOTAL_STEPS"
    --memory-size "$memory_size"
    --batch-size "$batch_size"
    --start-steps "$start_steps"
    --updates-per-step "$updates_per_step"
    --actor-lr "$actor_lr"
    --main-lr "$main_lr"
    --entropy-coef "$entropy_coef"
    --eval-interval "$EVAL_INTERVAL"
    --save-interval "$SAVE_INTERVAL"
    --eval-episodes "$EVAL_EPISODES"
    --eval-preferences "$eval_preferences"
    --eval-preference-scheme "$eval_preference_scheme"
    --story-eval-episodes "$story_eval_episodes"
    --story-eval-adaptation-window "$story_eval_adaptation_window"
    --preference-mode "$preference_mode"
    --preference-refresh-steps "$preference_refresh_steps"
    --preference-drift "$preference_drift"
    --preference-observation-noise "$preference_observation_noise"
    --budget-refresh-steps "$budget_refresh_steps"
    --budget-drift "$budget_drift"
    --budget-observation-delay "$budget_observation_delay"
    --budget-observation-noise "$budget_observation_noise"
    --history-length "$history_length"
    --belief-encoder "$belief_encoder"
    --belief-transformer-heads "$belief_transformer_heads"
    --belief-transformer-layers "$belief_transformer_layers"
    --belief-tcn-layers "$belief_tcn_layers"
    --belief-tcn-kernel-size "$belief_tcn_kernel_size"
    --adaptive-value-support
    --latent-coef "${BECON_LATENT_COEF:-1.0}"
    --contrastive-coef "$contrastive_coef"
    --curriculum-prob "$curriculum_prob"
    --curriculum-ucb-coef "$curriculum_ucb_coef"
    --active-query-coef "$active_query_coef"
    --intent-transition-coef "$intent_transition_coef"
    --intent-mix "$intent_mix"
    --fusion-mode "$fusion_mode"
    --intent-coef "$intent_coef"
    --belief-kl-coef "$belief_kl_coef"
    --constraint-coef "$constraint_coef"
    --dual-mode "$dual_mode"
    --fixed-dual-penalty "$fixed_dual_penalty"
    --budget "$budget"
    --action-cost-coef "$action_cost_coef"
    --log-interval "$log_interval"
    --output-dir "$output_dir"
  )

  if [[ "$dynamic_budget" == "1" ]]; then
    cmd+=(--dynamic-budget)
    [[ -n "$budget_min" ]] && cmd+=(--budget-min "$budget_min")
    [[ -n "$budget_max" ]] && cmd+=(--budget-max "$budget_max")
  fi

  if [[ "$disable_story_eval" == "1" ]]; then
    cmd+=(--disable-story-eval)
  fi

  if [[ "$intent_enabled" -eq 0 ]]; then
    cmd+=(--disable-intent --intent-mix 0.0 --intent-coef 0.0)
  fi

  if [[ "$adaptive_value_support" -eq 0 ]]; then
    cmd+=(--static-value-support)
  fi

  if [[ "$use_feasibility" -eq 0 ]]; then
    cmd+=(--disable-feasibility)
  fi

  if exp_has_constraint "$budget" "$action_cost_coef"; then
    cmd+=(
      --constraint-warmup-steps "$constraint_warmup_steps"
      --budget-utilization-coef "$budget_utilization_coef"
      --budget-utilization-target "$budget_utilization_target"
    )
  fi

  (
    cd "$REPO_ROOT"
    "${cmd[@]}"
  )
}

exp_run_becon() {
  local env_id="$1"
  local seed="$2"
  local output_dir="$3"
  local budget="$4"
  local action_cost_coef="$5"
  exp_run_becon_variant "becon" "$env_id" "$seed" "$output_dir" "$budget" "$action_cost_coef"
}

exp_run_cola() {
  local env_id="$1"
  local seed="$2"
  local output_dir="$3"
  local budget="$4"
  local action_cost_coef="$5"

  mkdir -p "$output_dir/logs"

  (
    cd "$REPO_ROOT"
    python COLA/main.py \
      --env_id "$env_id" \
      "${EXP_COLA_DEVICE_ARGS[@]}" \
      --seed "$seed" \
      --total-steps "$TOTAL_STEPS" \
      --eval_interval "$EVAL_INTERVAL" \
      --save_interval "$SAVE_INTERVAL" \
      --eval_episodes "$EVAL_EPISODES" \
      --Use_Critic_Preference \
      --Use_Policy_Preference \
      --Policy_use_latent \
      --Policy_use_s \
      --Policy_use_w \
      --Critic_use_both \
      --Critic_use_s \
      --Critic_use_a \
      --latent_dim "${COLA_LATENT_DIM:-50}" \
      --regular_alpha "${COLA_REGULAR_ALPHA:-0.001}" \
      --regular_bar "${COLA_REGULAR_BAR:-0.25}" \
      --comparison_budget "$budget" \
      --comparison_action_cost_coef "$action_cost_coef" \
      --log_dir "$output_dir/logs" \
      --results_dir "$output_dir/results"
  )
}

exp_run_qpensieve() {
  local env_id="$1"
  local seed="$2"
  local output_dir="$3"
  local budget="$4"
  local action_cost_coef="$5"

  mkdir -p "$output_dir/logs"

  (
    cd "$REPO_ROOT"
    python Q-Pensieve/main.py \
      --env_id "$env_id" \
      --seed "$seed" \
      "${EXP_QP_DEVICE_ARGS[@]}" \
      --prefer "${QP_PREFER:-4}" \
      --buf_num "${QP_BUF_NUM:-0}" \
      --q_freq "${QP_Q_FREQ:-1000}" \
      --total_steps "$TOTAL_STEPS" \
      --eval_interval "$EVAL_INTERVAL" \
      --save_interval "$SAVE_INTERVAL" \
      --eval_episodes "$EVAL_EPISODES" \
      --comparison_budget "$budget" \
      --comparison_action_cost_coef "$action_cost_coef" \
      --log_dir "$output_dir/logs" \
      --results_dir "$output_dir/results"
  )
}

exp_run_gpils() {
  local env_id="$1"
  local reward_dim="$2"
  local seed="$3"
  local output_dir="$4"
  local budget="$5"
  local action_cost_coef="$6"

  local ref_point_string
  local -a ref_point
  local timesteps_per_iter
  local eval_weights

  ref_point_string="${GPILS_REF_POINT:-$(exp_build_ref_point "$env_id" "$reward_dim")}"
  read -r -a ref_point <<< "$ref_point_string"
  timesteps_per_iter="${GPILS_TIMESTEPS_PER_ITER:-$EVAL_INTERVAL}"
  eval_weights="${GPILS_EVAL_WEIGHTS:-32}"

  mkdir -p "$output_dir"

  (
    cd "$REPO_ROOT"
    python -m GPI_LS.main \
      --env-id "$env_id" \
      --reward-dim "$reward_dim" \
      --seed "$seed" \
      --total-steps "$TOTAL_STEPS" \
      --gamma "${GPILS_GAMMA:-0.99}" \
      --device "$DEVICE" \
      --eval-interval "$EVAL_INTERVAL" \
      --save-interval "$SAVE_INTERVAL" \
      --eval-episodes "$EVAL_EPISODES" \
      --eval-preferences "${GPILS_EXPORT_EVAL_PREFERENCES:-$eval_weights}" \
      --budget "$budget" \
      --action-cost-coef "$action_cost_coef" \
      --ref-point "${ref_point[@]}" \
      --timesteps-per-iter "$timesteps_per_iter" \
      --num-eval-weights-for-front "$eval_weights" \
      --num-eval-weights-for-eval "${GPILS_EVAL_WEIGHTS_FOR_EVAL:-$eval_weights}" \
      --num-eval-episodes-for-front "${GPILS_FRONT_EVAL_EPISODES:-1}" \
      --learning-starts "${GPILS_LEARNING_STARTS:-100}" \
      --batch-size "${GPILS_BATCH_SIZE:-256}" \
      --buffer-size "${GPILS_BUFFER_SIZE:-1000000}" \
      --gradient-updates "${GPILS_GRADIENT_UPDATES:-1}" \
      --net-arch "${GPILS_NET_ARCH:-256,256}" \
      --initial-epsilon "${GPILS_INITIAL_EPSILON:-0.01}" \
      --final-epsilon "${GPILS_FINAL_EPSILON:-0.01}" \
      --log "${GPILS_LOG:-false}" \
      --output-dir "$output_dir"
  )
}

exp_run_cmorl_paper() {
  local env_id="$1"
  local reward_dim="$2"
  local seed="$3"
  local output_dir="$4"
  local budget="$5"
  local action_cost_coef="$6"

  local schedule
  local cmorl_num_steps
  local cmorl_num_processes
  local cmorl_eval_delta
  local ref_point_string
  local -a ref_point

  schedule="$(exp_cmorl_schedule "$reward_dim")"
  IFS="|" read -r cmorl_num_steps cmorl_num_processes cmorl_eval_delta <<< "$schedule"
  ref_point_string="$(exp_build_ref_point "$env_id" "$reward_dim")"
  read -r -a ref_point <<< "$ref_point_string"

  mkdir -p "$output_dir"

  (
    cd "$REPO_ROOT"
    python C-MORL/morl/run.py \
      --env-name "$env_id" \
      --obj-num "$reward_dim" \
      --seed "$seed" \
      --num-time-steps "$TOTAL_STEPS" \
      --num-init-steps "${CMORL_INIT_STEPS:-20000}" \
      --num-select "${CMORL_NUM_SELECT:-5}" \
      --num-steps "$cmorl_num_steps" \
      --num-processes "$cmorl_num_processes" \
      --update-iter "${CMORL_UPDATE_ITER:-1}" \
      --update-method cmorl-ipo \
      --delta-weight 0.5 \
      --eval-delta-weight "$cmorl_eval_delta" \
      --eval-num "$EVAL_EPISODES" \
      --rl-eval-interval "${CMORL_RL_EVAL_INTERVAL:-1}" \
      --comparison-eval-interval "${CMORL_COMPARISON_EVAL_INTERVAL:-$EVAL_INTERVAL}" \
      --ref-point "${ref_point[@]}" \
      --save-dir "$output_dir" \
      --comparison-budget "$budget" \
      --comparison-action-cost-coef "$action_cost_coef" \
      "${EXP_CMORL_DEVICE_ARGS[@]}"
  )
}
