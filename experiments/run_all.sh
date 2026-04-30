#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${RUN_GROUPS:=locomotion discrete building ablation}"

for group in $RUN_GROUPS; do
  case "$group" in
    locomotion|discrete|building|ablation|arch_ablation|hidden_intent)
      ;;
    *)
      echo "Unknown group '$group'. Expected one of: locomotion discrete building ablation arch_ablation hidden_intent." >&2
      exit 1
      ;;
  esac

  echo "=== [run_all] group=$group ==="
  if [[ "$group" == "hidden_intent" ]]; then
    bash "$REPO_ROOT/experiments/run_hidden_intent_inference.sh"
  else
    bash "$REPO_ROOT/experiments/run_${group}.sh"
  fi
done

echo "[run_all] complete"
