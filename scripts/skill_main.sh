#!/bin/bash
set -euo pipefail

Base_model=$1
Model_abbr=$2
max_prompt_length=${3:-${SKILL_SP_MAX_PROMPT_LENGTH:-16384}}
max_response_length=${4:-${SKILL_SP_MAX_RESPONSE_LENGTH:-16384}}
generate_max_tokens=${5:-${SKILL_SP_GENERATE_MAX_TOKENS:-$max_response_length}}
evaluate_max_tokens=${6:-${SKILL_SP_EVALUATE_MAX_TOKENS:-$max_response_length}}
reward_max_tokens=${7:-${SKILL_SP_REWARD_MAX_TOKENS:-$max_response_length}}
max_num_batched_tokens=${8:-${SKILL_SP_MAX_NUM_BATCHED_TOKENS:-$((max_prompt_length + max_response_length))}}
questioner_max_response_length=${SKILL_SP_QUESTIONER_MAX_RESPONSE_LENGTH:-$max_response_length}
questioner_max_num_batched_tokens=${SKILL_SP_QUESTIONER_MAX_NUM_BATCHED_TOKENS:-$((max_prompt_length + questioner_max_response_length))}
questioner_max_steps=${SKILL_SP_QUESTIONER_MAX_STEPS:-5}
solver_max_steps=${SKILL_SP_SOLVER_MAX_STEPS:-15}
num_iterations=${SKILL_SP_NUM_ITERATIONS:-5}

for numeric_var in questioner_max_steps solver_max_steps num_iterations; do
    if ! [[ "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
        echo "$numeric_var must be a positive integer, got: ${!numeric_var}" >&2
        exit 1
    fi
done

export SKILL_SP_MAX_PROMPT_LENGTH="$max_prompt_length"
export SKILL_SP_MAX_RESPONSE_LENGTH="$max_response_length"
export SKILL_SP_GENERATE_MAX_TOKENS="$generate_max_tokens"
export SKILL_SP_EVALUATE_MAX_TOKENS="$evaluate_max_tokens"
export SKILL_SP_REWARD_MAX_TOKENS="$reward_max_tokens"
export SKILL_SP_BENCHMARK_MAX_TOKENS="${SKILL_SP_BENCHMARK_MAX_TOKENS:-$evaluate_max_tokens}"
export SKILL_SP_MAX_NUM_BATCHED_TOKENS="$max_num_batched_tokens"
# The runtime library is usually on an object-store mount where rename and lock-directory visibility can lag.
export SKILL_SP_LOCAL_LOCK_DIR="${SKILL_SP_LOCAL_LOCK_DIR:-${TMPDIR:-/tmp}/skill-sp-skill-library-locks}"
export SKILL_SP_JSON_WRITE_MODE="${SKILL_SP_JSON_WRITE_MODE:-direct}"
export SKILL_SP_LIBRARY_READ_ATTEMPTS="${SKILL_SP_LIBRARY_READ_ATTEMPTS:-10}"

export SKILL_SP_ENABLED=1
skill_library_path=${SKILL_SP_LIBRARY_PATH:-${STORAGE_PATH}/skill_library/skills.json}
skill_library_path=$(python3 -c 'import sys; from skill_library.library import ensure_skill_library; print(ensure_skill_library(sys.argv[1]))' "$skill_library_path")
export SKILL_SP_LIBRARY_PATH="$skill_library_path"
export SKILL_SP_EXPLORE_QUESTIONER_MODEL_PATH="${SKILL_SP_EXPLORE_QUESTIONER_MODEL_PATH:-$Base_model}"

echo "Model_abbr: $Model_abbr"
echo "Lengths: prompt=$max_prompt_length response=$max_response_length generate=$generate_max_tokens evaluate=$evaluate_max_tokens reward=$reward_max_tokens max_num_batched_tokens=$max_num_batched_tokens"
echo "Questioner lengths: response=$questioner_max_response_length max_num_batched_tokens=$questioner_max_num_batched_tokens"
echo "Self-play schedule: iterations=$num_iterations questioner_steps=$questioner_max_steps solver_steps=$solver_max_steps"
python3 -m skill_library.library --path "$SKILL_SP_LIBRARY_PATH" --list
echo "Explore questioner model: $SKILL_SP_EXPLORE_QUESTIONER_MODEL_PATH"

echo "Running base model evaluation before skill self-play training"
bash evaluation/evaluate.bash "$Base_model" "$SKILL_SP_BENCHMARK_MAX_TOKENS"

bash scripts/skill_questioner_train_penalty.sh \
    "$Base_model" \
    "$Base_model" \
    "${Model_abbr}_questioner_v1" \
    0 \
    "$max_prompt_length" \
    "$questioner_max_response_length" \
    "$reward_max_tokens" \
    "$questioner_max_num_batched_tokens"

bash scripts/skill_solver_train.sh \
    "$Base_model" \
    "${STORAGE_PATH}/models/${Model_abbr}_questioner_v1/global_step_${questioner_max_steps}/actor/huggingface" \
    "${Model_abbr}_solver_v1" \
    0 \
    "$Base_model" \
    "$max_prompt_length" \
    "$max_response_length" \
    "$generate_max_tokens" \
    "$evaluate_max_tokens" \
    "$max_num_batched_tokens"

for ((i = 2; i <= num_iterations; i++)); do
    prev=$((i - 1))

    bash scripts/skill_questioner_train_penalty.sh \
        "${STORAGE_PATH}/models/${Model_abbr}_solver_v${prev}/global_step_${solver_max_steps}/actor/huggingface" \
        "${STORAGE_PATH}/models/${Model_abbr}_questioner_v${prev}/global_step_${questioner_max_steps}/actor/huggingface" \
        "${Model_abbr}_questioner_v${i}" \
        "$prev" \
        "$max_prompt_length" \
        "$questioner_max_response_length" \
        "$reward_max_tokens" \
        "$questioner_max_num_batched_tokens"

    bash scripts/skill_solver_train.sh \
        "${STORAGE_PATH}/models/${Model_abbr}_solver_v${prev}/global_step_${solver_max_steps}/actor/huggingface" \
        "${STORAGE_PATH}/models/${Model_abbr}_questioner_v${i}/global_step_${questioner_max_steps}/actor/huggingface" \
        "${Model_abbr}_solver_v${i}" \
        "$prev" \
        "$Base_model" \
        "$max_prompt_length" \
        "$max_response_length" \
        "$generate_max_tokens" \
        "$evaluate_max_tokens" \
        "$max_num_batched_tokens"
done
