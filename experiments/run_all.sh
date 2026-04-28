#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${RUN_GROUPS:=locomotion classic games building ablation}"

for group in $RUN_GROUPS; do
  case "$group" in
    locomotion|classic|games|building|ablation|arch_ablation)
      ;;
    *)
      echo "Unknown group '$group'. Expected one of: locomotion classic games building ablation arch_ablation." >&2
      exit 1
      ;;
  esac

  echo "=== [run_all] group=$group ==="
  bash "$REPO_ROOT/experiments/run_${group}.sh"
done

echo "[run_all] complete"
