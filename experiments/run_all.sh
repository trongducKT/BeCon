#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${RUN_GROUPS:=locomotion discrete building ablation}"

for group in $RUN_GROUPS; do
  case "$group" in
    locomotion|discrete|building|ablation|arch_ablation|hidden_intent|drift_comparison|building_drift_comparison)
      ;;
    *)
      echo "Unknown group '$group'. Expected one of: locomotion discrete building ablation arch_ablation hidden_intent drift_comparison building_drift_comparison." >&2
      exit 1
      ;;
  esac

  echo "=== [run_all] group=$group ==="
  case "$group" in
    hidden_intent)
      bash "$REPO_ROOT/experiments/run_hidden_intent_inference.sh"
      ;;
    *)
      bash "$REPO_ROOT/experiments/run_${group}.sh"
      ;;
  esac
done

echo "[run_all] complete"
