#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
start_epoch=$(date +%s)
echo "REPRO_START_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "REPRO_GIT_COMMIT=$(git rev-parse HEAD)"
config_json=$(python3 - <<'PY'
import json

print(json.dumps(json.load(open("repro/config.json", encoding="utf-8")), sort_keys=True))
PY
)
echo "REPRO_CONFIG=$config_json"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader

python3 -m pip install --no-cache-dir --ignore-installed blinker==1.9.0
python3 -m pip install --no-cache-dir -r repro/requirements-runtime.txt
ln -sf "$(command -v python3)" /usr/local/bin/python

eval "$(
python3 - <<'PY'
import json
import shlex

c = json.load(open("repro/config.json", encoding="utf-8"))
keys = {
    "ARM": "arm",
    "MODE": "mode",
    "MODEL_ID": "model_id",
    "MODEL_REVISION": "model_revision",
    "SEED": "seed",
    "NUM_ITERATIONS": "num_iterations",
    "QUESTIONER_STEPS": "questioner_steps",
    "SOLVER_STEPS": "solver_steps",
    "QUESTIONER_ROLLOUT_BATCH_SIZE": "questioner_rollout_batch_size",
    "QUESTIONER_GLOBAL_BATCH_SIZE": "questioner_global_batch_size",
    "QUESTIONER_ROLLOUTS": "questioner_rollouts",
    "SOLVER_ROLLOUTS": "solver_rollouts",
    "SOLVER_PROBES": "solver_probes",
    "SOLVER_POOL_TARGET": "solver_pool_target",
    "DYNAMIC_TARGET_GROUPS": "dynamic_target_groups",
    "SOLVER_ACTOR_GLOBAL_BATCH_SIZE": "solver_actor_global_batch_size",
    "GENERATION_SAMPLES_PER_SHARD": "generation_samples_per_shard",
    "SKILL_RATIO": "skill_ratio",
    "EXPLORE_RATIO": "explore_ratio",
    "QUESTIONER_SKILL_PROMPT_RATIO": "questioner_skill_prompt_ratio",
    "MAX_PROMPT_TOKENS": "max_prompt_tokens",
    "MAX_RESPONSE_TOKENS": "max_response_tokens",
    "GENERATION_MAX_TOKENS": "generation_max_tokens",
    "PROBE_MAX_TOKENS": "probe_max_tokens",
    "BENCHMARK_MAX_TOKENS": "benchmark_max_tokens",
    "BENCHMARK_SAMPLES": "benchmark_samples",
    "BENCHMARK_DATASETS": "benchmark_datasets",
}
for shell_key, config_key in keys.items():
    print(f"{shell_key}={shlex.quote(str(c[config_key]))}")
print(f"RUN_INDUCTION={1 if c['run_induction'] else 0}")
print(f"VALIDATORS_ENABLED={1 if c['validators_enabled'] else 0}")
PY
)"

export HF_HOME=/work/hf
export HUGGINGFACE_HUB_CACHE=/work/hf/hub
export STORAGE_PATH=/work/output
export SKILL_SP_OUTPUT_DIR=/work/output-root
export SKILL_SP_MODEL_ROOT=/work/models
export WANDB_MODE=disabled
export WANDB_PROJECT=Skill-SP-2607-22529-reproduction
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
mkdir -p "$HF_HOME" "$STORAGE_PATH" "$SKILL_SP_MODEL_ROOT"

python3 - "$MODEL_ID" "$MODEL_REVISION" <<'PY'
import os
import sys
from huggingface_hub import snapshot_download

repo_id, revision = sys.argv[1:]
path = snapshot_download(
    repo_id=repo_id,
    revision=revision,
    local_dir="/work/models/Qwen3-4B-Instruct-2507",
    token=os.getenv("HF_TOKEN") or None,
)
print(f"REPRO_MODEL_SNAPSHOT={path}")
PY
export QWEN3_4B_MODEL_PATH=/work/models/Qwen3-4B-Instruct-2507

python3 -m tool_call.validate_api_bank --data_dir benchmarks/API-Bank

if [[ "$MODE" == "smoke" ]]; then
  python3 -m repro.smoke
else
  export SKILL_SP_NUM_ITERATIONS="$NUM_ITERATIONS"
  export SKILL_SP_QUESTIONER_MAX_STEPS="$QUESTIONER_STEPS"
  export SKILL_SP_SOLVER_MAX_STEPS="$SOLVER_STEPS"
  export SKILL_SP_QUESTIONER_ROLLOUT_BATCH_SIZE="$QUESTIONER_ROLLOUT_BATCH_SIZE"
  export SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE="$QUESTIONER_GLOBAL_BATCH_SIZE"
  export SKILL_SP_QUESTIONER_ROLLOUT_N="$QUESTIONER_ROLLOUTS"
  export SKILL_SP_SOLVER_ROLLOUT_N="$SOLVER_ROLLOUTS"
  export SKILL_SP_SOLVER_PROBE_SAMPLES="$SOLVER_PROBES"
  export SKILL_SP_SOLVER_DATASET_SIZE="$SOLVER_POOL_TARGET"
  export SKILL_SP_FIXED_SOLVER_DATASET_SIZE=1
  export SKILL_SP_ALLOW_INCOMPLETE_SOLVER_DATASET=1
  export SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS=1
  export SKILL_SP_DYNAMIC_TARGET_GROUPS="$DYNAMIC_TARGET_GROUPS"
  export SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE="$SOLVER_ACTOR_GLOBAL_BATCH_SIZE"
  export SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD="$GENERATION_SAMPLES_PER_SHARD"
  export SKILL_SP_EXPLORE_GENERATE_SAMPLES_PER_SHARD="$GENERATION_SAMPLES_PER_SHARD"
  export SKILL_SP_SOLVER_SKILL_DATA_RATIO="$SKILL_RATIO"
  export SKILL_SP_SOLVER_EXPLORE_DATA_RATIO="$EXPLORE_RATIO"
  export SKILL_SP_QUESTIONER_SKILL_PROMPT_RATIO="$QUESTIONER_SKILL_PROMPT_RATIO"
  export SKILL_SP_QUESTIONER_MIX_SEED="$SEED"
  export SKILL_SP_RUN_INDUCTION="$RUN_INDUCTION"
  export SKILL_SP_VALIDATORS_ENABLED="$VALIDATORS_ENABLED"
  export SKILL_SP_MAX_PROMPT_LENGTH="$MAX_PROMPT_TOKENS"
  export SKILL_SP_MAX_RESPONSE_LENGTH="$MAX_RESPONSE_TOKENS"
  export SKILL_SP_QUESTIONER_MAX_RESPONSE_LENGTH="$MAX_RESPONSE_TOKENS"
  export SKILL_SP_GENERATE_MAX_TOKENS="$GENERATION_MAX_TOKENS"
  export SKILL_SP_EVALUATE_MAX_TOKENS="$PROBE_MAX_TOKENS"
  export SKILL_SP_REWARD_MAX_TOKENS="$PROBE_MAX_TOKENS"
  export SKILL_SP_BENCHMARK_MAX_TOKENS="$BENCHMARK_MAX_TOKENS"
  export SKILL_SP_MAX_NUM_BATCHED_TOKENS="$((MAX_PROMPT_TOKENS + MAX_RESPONSE_TOKENS))"
  export SKILL_SP_BENCHMARK_NUM_SAMPLES="$BENCHMARK_SAMPLES"
  export SKILL_SP_BENCHMARK_DATASETS="$BENCHMARK_DATASETS"
  export SKILL_SP_QUESTIONER_VAL_BEFORE_TRAIN=false
  export SKILL_SP_QUESTIONER_VAL_FREQ=-1
  export SKILL_SP_SOLVER_VAL_BEFORE_TRAIN=false
  export SKILL_SP_SOLVER_VAL_FREQ=-1
  export SKILL_SP_VLLM_SHARD_MAX_ATTEMPTS=1
  export SKILL_SP_TRAINER_EXTRA_ARGS="data.seed=$SEED worker.actor.model.attn_implementation=sdpa worker.actor.padding_free=false"

  if [[ "$MODE" == "unguided" ]]; then
    export SKILL_SP_EXPLORE_QUESTIONER_MODEL_PATH="${STORAGE_PATH}/models/qwen3-4b-ins_questioner_v1/global_step_${QUESTIONER_STEPS}/actor/huggingface"
  fi

  bash train-tool-call-skill-qwen3-4b.sh
  python3 -m repro.summarize
fi

end_epoch=$(date +%s)
echo "REPRO_END_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "REPRO_WALL_SECONDS=$((end_epoch - start_epoch))"
