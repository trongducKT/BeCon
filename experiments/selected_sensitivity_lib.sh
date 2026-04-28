source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

: "${RESULT_ROOT:=${RESULTS_BASE}/selected_sensitivity}"
: "${SEEDS:=1}"
: "${DEVICE:=auto}"
: "${BUDGET:=0.01}"
: "${ACTION_COST_COEF:=0.01}"
: "${SELECTED_SENSITIVITY_SPECS:=MO-HalfCheetah-2d|2|300000|50000|50000|3
MO-HalfCheetah-5d|5|300000|50000|50000|3
MO-Ant-4d|4|300000|50000|50000|3}"

selected_sensitivity_run_one() {
  local env_id="$1"
  local reward_dim="$2"
  local seed="$3"
  local value="$4"

  local value_tag="${value//./p}"
  local output_dir="$RESULT_ROOT/$SELECTED_SENSITIVITY_STUDY/$(exp_sanitize_name "$env_id")/seed${seed}/$value_tag"

  unset LCMORL_HISTORY_LENGTH LCMORL_INTENT_MIX LCMORL_PREFERENCE_DRIFT
  case "$SELECTED_SENSITIVITY_STUDY" in
    history_length)
      export LCMORL_HISTORY_LENGTH="$value"
      ;;
    intent_mix)
      export LCMORL_INTENT_MIX="$value"
      ;;
    preference_drift)
      export LCMORL_PREFERENCE_DRIFT="$value"
      ;;
    *)
      echo "Unknown sensitivity study '$SELECTED_SENSITIVITY_STUDY'." >&2
      return 1
      ;;
  esac

  echo "=== [selected_sensitivity] study=$SELECTED_SENSITIVITY_STUDY value=$value env=$env_id reward_dim=$reward_dim seed=$seed output=$output_dir ==="
  exp_run_lcmorl_variant "belief_feasible" "$env_id" "$seed" "$output_dir" "$BUDGET" "$ACTION_COST_COEF"
}

selected_sensitivity_main() {
  cd "$REPO_ROOT"
  mkdir -p "$RESULT_ROOT"

  for seed in $SEEDS; do
    while IFS="|" read -r env_id reward_dim total_steps eval_interval save_interval eval_episodes; do
      [[ -n "$env_id" ]] || continue
      exp_is_selected "$env_id" || continue

      export TOTAL_STEPS="$total_steps"
      export EVAL_INTERVAL="$eval_interval"
      export SAVE_INTERVAL="$save_interval"
      export EVAL_EPISODES="$eval_episodes"

      for value in $SELECTED_SENSITIVITY_VALUES; do
        selected_sensitivity_run_one "$env_id" "$reward_dim" "$seed" "$value"
      done
    done <<< "$SELECTED_SENSITIVITY_SPECS"
  done

  echo "[selected_sensitivity] study=$SELECTED_SENSITIVITY_STUDY complete: $RESULT_ROOT/$SELECTED_SENSITIVITY_STUDY"
}
