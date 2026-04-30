#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${RUN_GROUPS:=locomotion discrete building}"
: "${ALGORITHMS:=gpi_ls}"
export ALGORITHMS

for group in $RUN_GROUPS; do
  case "$group" in
    locomotion|discrete|building)
      ;;
    *)
      echo "Unknown GPI-LS group '$group'. Expected one of: locomotion discrete building." >&2
      exit 1
      ;;
  esac

  echo "=== [run_gpils_all] group=$group ==="
  bash "$REPO_ROOT/experiments/run_${group}.sh"
done

echo "[run_gpils_all] complete"
