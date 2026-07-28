#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

model_name=${1:?model_name is required}
save_name=${2:?save_name is required}
extra_args=("${@:3}")

: "${STORAGE_PATH:?STORAGE_PATH must be set}"
mkdir -p "$STORAGE_PATH/generated_question"

pids=()
max_attempts=${SKILL_SP_VLLM_SHARD_MAX_ATTEMPTS:-3}
retry_delay_seconds=${SKILL_SP_VLLM_RETRY_DELAY_SECONDS:-30}
retry_jitter_seconds=${SKILL_SP_VLLM_RETRY_JITTER_SECONDS:-10}

for numeric_var in max_attempts retry_delay_seconds retry_jitter_seconds; do
  if ! [[ "${!numeric_var}" =~ ^[0-9]+$ ]]; then
    echo "$numeric_var must be a non-negative integer, got: ${!numeric_var}" >&2
    exit 1
  fi
done
if [[ "$max_attempts" -le 0 ]]; then
  echo "SKILL_SP_VLLM_SHARD_MAX_ATTEMPTS must be positive, got: $max_attempts" >&2
  exit 1
fi

run_evaluation_shard() {
  local shard=$1
  local attempt=1
  local status=0
  local sleep_seconds=0

  while [[ "$attempt" -le "$max_attempts" ]]; do
    echo "Evaluation task $shard attempt $attempt/$max_attempts starting."
    if CUDA_VISIBLE_DEVICES=$shard python3 question_evaluate/evaluate.py --model "$model_name" --suffix "$shard" --save_name "$save_name" "${extra_args[@]}"; then
      echo "Evaluation task $shard finished on attempt $attempt/$max_attempts."
      return 0
    fi

    status=$?
    echo "Evaluation task $shard attempt $attempt/$max_attempts failed with exit code $status." >&2
    if [[ "$attempt" -ge "$max_attempts" ]]; then
      return "$status"
    fi

    sleep_seconds="$retry_delay_seconds"
    if [[ "$retry_jitter_seconds" -gt 0 ]]; then
      sleep_seconds=$((sleep_seconds + RANDOM % (retry_jitter_seconds + 1)))
    fi
    echo "Retrying evaluation task $shard in ${sleep_seconds}s." >&2
    sleep "$sleep_seconds"
    attempt=$((attempt + 1))
  done

  return 1
}

for i in {0..7}; do
  run_evaluation_shard "$i" &
  pids[$i]=$!
done

failed=0
for i in {0..7}; do
  if wait "${pids[$i]}"; then
    echo "Evaluation task $i completed."
  else
    echo "Evaluation task $i failed." >&2
    failed=1
  fi
done

if [[ "$failed" -ne 0 ]]; then
  exit 1
fi
