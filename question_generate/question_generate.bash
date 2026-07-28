#!/bin/bash
set -euo pipefail

# load the model name from the command line
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

model_name=${1:?model_name is required}
num_samples=${2:?num_samples is required}
save_name=${3:?save_name is required}
extra_args=("${@:4}")

: "${STORAGE_PATH:?STORAGE_PATH must be set}"
mkdir -p "$STORAGE_PATH/generated_question"

export VLLM_DISABLE_COMPILE_CACHE=1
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

prepare_skill_library() {
  local skill_mode="${SKILL_SP_ENABLED:-0}"
  local skill_library_path=""
  local package_library_path=""
  local i=0

  while [[ "$i" -lt "${#extra_args[@]}" ]]; do
    if [[ "${extra_args[$i]}" == "--skill_library_path" && $((i + 1)) -lt "${#extra_args[@]}" ]]; then
      skill_mode=1
      skill_library_path="${extra_args[$((i + 1))]}"
    elif [[ "${extra_args[$i]}" == "--package_library_path" && $((i + 1)) -lt "${#extra_args[@]}" ]]; then
      package_library_path="${extra_args[$((i + 1))]}"
    fi
    i=$((i + 1))
  done

  if [[ "$skill_mode" != "1" ]]; then
    return
  fi

  if [[ -n "$package_library_path" ]]; then
    export SKILL_SP_PACKAGE_LIBRARY_PATH="$package_library_path"
  fi

  python3 - "$skill_library_path" <<'PY'
import sys
from skill_library.library import ensure_skill_library

path = sys.argv[1] or None
print(f"Prepared skill library: {ensure_skill_library(path)}")
PY
}

prepare_skill_library

run_generation_shard() {
  local shard=$1
  local attempt=1
  local status=0
  local sleep_seconds=0

  while [[ "$attempt" -le "$max_attempts" ]]; do
    echo "Generation task $shard attempt $attempt/$max_attempts starting."
    set +e
    CUDA_VISIBLE_DEVICES=$shard python3 -m question_generate.question_generate --model "$model_name" --suffix "$shard" --num_samples "$num_samples" --save_name "$save_name" "${extra_args[@]}"
    status=$?
    set -e
    if [[ "$status" -eq 0 ]]; then
      echo "Generation task $shard finished on attempt $attempt/$max_attempts."
      return 0
    fi

    echo "Generation task $shard attempt $attempt/$max_attempts failed with exit code $status." >&2
    if [[ "$attempt" -ge "$max_attempts" ]]; then
      return "$status"
    fi

    sleep_seconds="$retry_delay_seconds"
    if [[ "$retry_jitter_seconds" -gt 0 ]]; then
      sleep_seconds=$((sleep_seconds + RANDOM % (retry_jitter_seconds + 1)))
    fi
    echo "Retrying generation task $shard in ${sleep_seconds}s." >&2
    sleep "$sleep_seconds"
    attempt=$((attempt + 1))
  done

  return 1
}

for i in {0..7}; do
  run_generation_shard "$i" &
  pids[$i]=$!
done

failed=0
for i in {0..7}; do
  if wait "${pids[$i]}"; then
    echo "Generation task $i completed."
  else
    echo "Generation task $i failed." >&2
    failed=1
  fi
done

if [[ "$failed" -ne 0 ]]; then
  exit 1
fi
