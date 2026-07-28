#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

export MINISTRAL3_14B_MODEL_PATH="${MINISTRAL3_14B_MODEL_PATH:-${SKILL_SP_MODEL_ROOT:?SKILL_SP_MODEL_ROOT must be set}/Ministral-3-14B-Instruct-2512-BF16}"
export MINISTRAL3_MODEL_PATH="$MINISTRAL3_14B_MODEL_PATH"
export WANDB_PROJECT="${WANDB_PROJECT:-Skill-SP-logical-ministral3-14b-bf16}"
export SKILL_SP_TRAINER_PROJECT_NAME="${SKILL_SP_TRAINER_PROJECT_NAME:-$WANDB_PROJECT}"

export SKILL_SP_MAX_PROMPT_LENGTH=${SKILL_SP_MAX_PROMPT_LENGTH:-8192}
export SKILL_SP_MAX_RESPONSE_LENGTH=${SKILL_SP_MAX_RESPONSE_LENGTH:-8192}
export SKILL_SP_MAX_NUM_BATCHED_TOKENS=${SKILL_SP_MAX_NUM_BATCHED_TOKENS:-$((SKILL_SP_MAX_PROMPT_LENGTH + SKILL_SP_MAX_RESPONSE_LENGTH))}
export SKILL_SP_MAX_MODEL_LEN=${SKILL_SP_MAX_MODEL_LEN:-$((SKILL_SP_MAX_PROMPT_LENGTH + SKILL_SP_MAX_RESPONSE_LENGTH))}
export SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT=${SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT:-1}
export LOGICAL_SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE=${LOGICAL_SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE:-${MINISTRAL3_14B_ACTOR_GLOBAL_BATCH_SIZE:-64}}
export LOGICAL_SKILL_SP_CURRICULUM_STAGE=${LOGICAL_SKILL_SP_CURRICULUM_STAGE:-easy}
export LOGICAL_SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES=${LOGICAL_SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES:-16}
export VLLM_DEEP_GEMM_WARMUP=${VLLM_DEEP_GEMM_WARMUP:-skip}
export SKILL_SP_VLLM_SERVICE_GPU_MEMORY_UTILIZATION=${SKILL_SP_VLLM_SERVICE_GPU_MEMORY_UTILIZATION:-0.72}

export SKILL_SP_TRAINER_EXTRA_ARGS=${SKILL_SP_TRAINER_EXTRA_ARGS:-"trainer.project_name=${SKILL_SP_TRAINER_PROJECT_NAME} worker.actor.model.freeze_vision_tower=true worker.actor.padding_free=false worker.actor.ulysses_sequence_parallel_size=1 worker.actor.use_torch_compile=false worker.actor.global_batch_size=${MINISTRAL3_14B_ACTOR_GLOBAL_BATCH_SIZE:-64} worker.actor.fsdp.torch_dtype=bf16 worker.actor.offload.offload_params=true worker.actor.offload.offload_optimizer=true worker.rollout.dtype=bf16 worker.rollout.tensor_parallel_size=${MINISTRAL3_14B_ROLLOUT_TENSOR_PARALLEL_SIZE:-2} worker.rollout.gpu_memory_utilization=${MINISTRAL3_14B_ROLLOUT_GPU_MEMORY_UTILIZATION:-0.60} worker.rollout.enforce_eager=true worker.rollout.enable_chunked_prefill=true worker.rollout.deep_gemm_warmup=skip worker.rollout.limit_images=0 worker.rollout.max_model_len=${SKILL_SP_MAX_MODEL_LEN}"}

exec "$REPO_ROOT/scripts/logical_main.sh" \
  "$MINISTRAL3_MODEL_PATH" \
  ministral3-14b-bf16
