#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"
export LOGICAL_SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES=${LOGICAL_SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES:-16}

exec "$REPO_ROOT/scripts/logical_main.sh" \
  "${QWEN3_4B_MODEL_PATH:-${SKILL_SP_MODEL_ROOT:?SKILL_SP_MODEL_ROOT must be set}/Qwen3-4B-Instruct-2507}" \
  qwen3-4b-ins
