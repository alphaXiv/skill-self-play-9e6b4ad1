#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

export GRANITE41_3B_MODEL_PATH="${GRANITE41_3B_MODEL_PATH:-${SKILL_SP_MODEL_ROOT:?SKILL_SP_MODEL_ROOT must be set}/granite-4.1-3b}"
export GRANITE41_3B_CONTEXT_LENGTH="${GRANITE41_3B_CONTEXT_LENGTH:-131072}"
export WANDB_PROJECT="${WANDB_PROJECT:-Skill-SP-logical-granite-4.1-3b}"
export SKILL_SP_TRAINER_PROJECT_NAME="${SKILL_SP_TRAINER_PROJECT_NAME:-$WANDB_PROJECT}"

export SKILL_SP_MAX_PROMPT_LENGTH=${SKILL_SP_MAX_PROMPT_LENGTH:-8192}
export SKILL_SP_MAX_RESPONSE_LENGTH=${SKILL_SP_MAX_RESPONSE_LENGTH:-8192}
export SKILL_SP_MAX_NUM_BATCHED_TOKENS=${SKILL_SP_MAX_NUM_BATCHED_TOKENS:-$((SKILL_SP_MAX_PROMPT_LENGTH + SKILL_SP_MAX_RESPONSE_LENGTH))}
export SKILL_SP_MAX_MODEL_LEN=${SKILL_SP_MAX_MODEL_LEN:-$((SKILL_SP_MAX_PROMPT_LENGTH + SKILL_SP_MAX_RESPONSE_LENGTH))}
export SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT=${SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT:-1}
export VLLM_DEEP_GEMM_WARMUP=${VLLM_DEEP_GEMM_WARMUP:-skip}
export LOGICAL_SKILL_SP_SOLVER_MAX_STEPS=${LOGICAL_SKILL_SP_SOLVER_MAX_STEPS:-20}
export LOGICAL_SKILL_SP_SOLVER_DATASET_SIZE=${LOGICAL_SKILL_SP_SOLVER_DATASET_SIZE:-3840}
export LOGICAL_SKILL_SP_GENERATE_SAMPLES_PER_SHARD=${LOGICAL_SKILL_SP_GENERATE_SAMPLES_PER_SHARD:-1000}
export LOGICAL_SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES=${LOGICAL_SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES:-16}

for value_name in \
  GRANITE41_3B_CONTEXT_LENGTH \
  SKILL_SP_MAX_NUM_BATCHED_TOKENS \
  SKILL_SP_MAX_MODEL_LEN \
  LOGICAL_SKILL_SP_SOLVER_MAX_STEPS \
  LOGICAL_SKILL_SP_SOLVER_DATASET_SIZE \
  LOGICAL_SKILL_SP_GENERATE_SAMPLES_PER_SHARD
do
  if ! [[ "${!value_name}" =~ ^[0-9]+$ ]]; then
    echo "$value_name must be a non-negative integer, got: ${!value_name}" >&2
    exit 1
  fi
done

if [[ "$SKILL_SP_MAX_MODEL_LEN" -gt "$GRANITE41_3B_CONTEXT_LENGTH" ]]; then
  echo "SKILL_SP_MAX_MODEL_LEN=$SKILL_SP_MAX_MODEL_LEN exceeds granite-4.1-3b context length $GRANITE41_3B_CONTEXT_LENGTH." >&2
  exit 1
fi
if [[ "$SKILL_SP_MAX_NUM_BATCHED_TOKENS" -gt "$GRANITE41_3B_CONTEXT_LENGTH" ]]; then
  echo "SKILL_SP_MAX_NUM_BATCHED_TOKENS=$SKILL_SP_MAX_NUM_BATCHED_TOKENS exceeds granite-4.1-3b context length $GRANITE41_3B_CONTEXT_LENGTH." >&2
  exit 1
fi

export SKILL_SP_TRAINER_EXTRA_ARGS=${SKILL_SP_TRAINER_EXTRA_ARGS:-"trainer.project_name=${SKILL_SP_TRAINER_PROJECT_NAME} worker.actor.model.freeze_vision_tower=true worker.actor.model.attn_implementation=flash_attention_2 worker.actor.padding_free=false worker.actor.ulysses_sequence_parallel_size=1 worker.actor.use_torch_compile=true worker.actor.fsdp.torch_dtype=bf16 worker.rollout.dtype=bf16 worker.rollout.tensor_parallel_size=${GRANITE41_3B_ROLLOUT_TENSOR_PARALLEL_SIZE:-2} worker.rollout.enforce_eager=false worker.rollout.enable_chunked_prefill=true worker.rollout.deep_gemm_warmup=skip worker.rollout.limit_images=0 worker.rollout.max_model_len=${SKILL_SP_MAX_MODEL_LEN}"}

exec "$REPO_ROOT/scripts/logical_main.sh" \
  "$GRANITE41_3B_MODEL_PATH" \
  granite-4.1-3b
