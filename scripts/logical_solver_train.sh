#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

solver_model_path=${1:?solver model path is required}
questioner_model_path=${2:?questioner model path is required}
experiment_name=${3:?experiment name is required}
max_prompt_length=${4:-${SKILL_SP_MAX_PROMPT_LENGTH:-8192}}
max_response_length=${5:-${SKILL_SP_MAX_RESPONSE_LENGTH:-8192}}
generate_max_tokens=${6:-${LOGICAL_SKILL_SP_GENERATE_MAX_TOKENS:-$max_response_length}}
evaluate_max_tokens=${7:-${LOGICAL_SKILL_SP_EVALUATE_MAX_TOKENS:-$max_response_length}}
max_num_batched_tokens=${8:-${SKILL_SP_MAX_NUM_BATCHED_TOKENS:-$((max_prompt_length + max_response_length))}}
dataset_target=${LOGICAL_SKILL_SP_SOLVER_DATASET_SIZE:-1920}
samples_per_shard=${LOGICAL_SKILL_SP_GENERATE_SAMPLES_PER_SHARD:-500}
max_attempts=${LOGICAL_SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS:-10}
rollout_batch_size=${LOGICAL_SKILL_SP_SOLVER_ROLLOUT_BATCH_SIZE:-128}
filtered_output="${STORAGE_PATH}/generated_question/${experiment_name}_filtered.json"
run_solver_prefilter=${LOGICAL_SKILL_SP_RUN_SOLVER_PREFILTER:-0}
dynamic_sampling=${LOGICAL_SKILL_SP_DYNAMIC_SAMPLING:-1}
dynamic_target_groups=${LOGICAL_SKILL_SP_DYNAMIC_TARGET_GROUPS:-$rollout_batch_size}
dynamic_max_refill_batches=${LOGICAL_SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES:-${SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES:-5}}
removed_problem_output=${LOGICAL_SKILL_SP_SOLVER_REMOVED_PATH:-${STORAGE_PATH}/generated_question/${experiment_name}_removed_problems.jsonl}
dynamic_stats_output=${LOGICAL_SKILL_SP_DYNAMIC_STATS_PATH:-${STORAGE_PATH}/generated_question/${experiment_name}_dynamic_skill_stats.jsonl}
solver_max_steps=${LOGICAL_SKILL_SP_SOLVER_MAX_STEPS:-5}
solver_rollout_n=${LOGICAL_SKILL_SP_SOLVER_ROLLOUT_N:-5}
solver_probe_samples=${LOGICAL_SKILL_SP_SOLVER_PROBE_SAMPLES:-10}
solver_actor_global_batch_size=${LOGICAL_SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE:-}
solver_val_before_train=${LOGICAL_SKILL_SP_SOLVER_VAL_BEFORE_TRAIN:-true}
solver_val_freq=${LOGICAL_SKILL_SP_SOLVER_VAL_FREQ:-5}

data_shuffle=true
if [[ "$dynamic_sampling" == "1" ]]; then
  data_shuffle=false
fi

if ! [[ "$solver_max_steps" =~ ^[1-9][0-9]*$ ]]; then
  echo "LOGICAL_SKILL_SP_SOLVER_MAX_STEPS must be a positive integer, got: $solver_max_steps" >&2
  exit 1
fi
for numeric_var in solver_rollout_n solver_probe_samples; do
  if ! [[ "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
    echo "$numeric_var must be a positive integer, got: ${!numeric_var}" >&2
    exit 1
  fi
done
if [[ -n "$solver_actor_global_batch_size" && ! "$solver_actor_global_batch_size" =~ ^[1-9][0-9]*$ ]]; then
  echo "LOGICAL_SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE must be a positive integer, got: $solver_actor_global_batch_size" >&2
  exit 1
fi
if ! [[ "$dynamic_max_refill_batches" =~ ^[0-9]+$ ]]; then
  echo "LOGICAL_SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES must be a non-negative integer, got: $dynamic_max_refill_batches" >&2
  exit 1
fi
: "${STORAGE_PATH:?STORAGE_PATH must be set}"

source scripts/trainer_extra_args.sh

export SKILL_SP_LOCAL_LOCK_DIR="${SKILL_SP_LOCAL_LOCK_DIR:-${TMPDIR:-/tmp}/skill-sp-skill-library-locks}"
export SKILL_SP_JSON_WRITE_MODE="${SKILL_SP_JSON_WRITE_MODE:-direct}"
export SKILL_SP_LIBRARY_READ_ATTEMPTS="${SKILL_SP_LIBRARY_READ_ATTEMPTS:-10}"
export SKILL_SP_PACKAGE_READ_ATTEMPTS="${SKILL_SP_PACKAGE_READ_ATTEMPTS:-10}"

export SKILL_SP_MAX_PROMPT_LENGTH="$max_prompt_length"
export SKILL_SP_MAX_RESPONSE_LENGTH="$max_response_length"
export SKILL_SP_MAX_NUM_BATCHED_TOKENS="$max_num_batched_tokens"
export SKILL_SP_DYNAMIC_SAMPLING="$dynamic_sampling"
export SKILL_SP_DYNAMIC_TARGET_GROUPS="$dynamic_target_groups"
export SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES="$dynamic_max_refill_batches"
export SKILL_SP_DYNAMIC_REMOVE_ALL_WRONG="${LOGICAL_SKILL_SP_DYNAMIC_REMOVE_ALL_WRONG:-0}"
export SKILL_SP_SOLVER_POOL_PATH="$filtered_output"
export SKILL_SP_SOLVER_REMOVED_PATH="$removed_problem_output"

echo "Logical solver prefilter eval: $run_solver_prefilter"
echo "Logical dynamic sampling: $dynamic_sampling target_groups=$dynamic_target_groups max_refill_batches=$SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES remove_all_wrong=$SKILL_SP_DYNAMIC_REMOVE_ALL_WRONG pool=$SKILL_SP_SOLVER_POOL_PATH removed=$SKILL_SP_SOLVER_REMOVED_PATH"
echo "Logical solver max steps: $solver_max_steps"
print_trainer_extra_args

generation_skill_args=()
upload_skill_args=()
if [[ "${LOGICAL_SKILL_SP_ENABLED:-0}" == "1" ]]; then
  export LOGICAL_SKILL_SP_CURRICULUM_STAGE="${LOGICAL_SKILL_SP_CURRICULUM_STAGE:-full-mix}"
  export LOGICAL_SKILL_SP_LIBRARY_PATH=$(
    python3 -c 'import sys; from logical_reasoning.skills import ensure_logical_skill_library; print(ensure_logical_skill_library(sys.argv[1] or None))' \
      "${LOGICAL_SKILL_SP_LIBRARY_PATH:-}"
  )
  export SKILL_SP_DYNAMIC_STATS_PATH="$dynamic_stats_output"
  generation_skill_args=(--skill_library_path "$LOGICAL_SKILL_SP_LIBRARY_PATH")
  upload_skill_args=(--skill_library_path "$LOGICAL_SKILL_SP_LIBRARY_PATH")
  if [[ "$run_solver_prefilter" == "1" ]]; then
    upload_skill_args=(--update_skill_stats "${upload_skill_args[@]}")
  fi
  rm -f "$dynamic_stats_output"
fi

count_records() {
  python3 - "$filtered_output" <<'PY'
import json
import os
import sys
path = sys.argv[1]
if not os.path.exists(path):
    print(0)
else:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(len(data) if isinstance(data, list) else 0)
PY
}

rm -f "$filtered_output"
attempt=1
while [[ "$attempt" -le "$max_attempts" ]]; do
  candidate_name="${experiment_name}_supplement_${attempt}"
  bash question_generate/logical_question_generate.bash \
    "$questioner_model_path" "$samples_per_shard" "$candidate_name" \
    --max_tokens "$generate_max_tokens" \
    "${generation_skill_args[@]}"
  upload_input_args=(--from_generated --disable_score_filter --score_key score)
  if [[ "$run_solver_prefilter" == "1" ]]; then
    bash question_evaluate/logical_evaluate.sh \
      "$solver_model_path" "$candidate_name" \
      --max_tokens "$evaluate_max_tokens" \
      --num_samples "$solver_probe_samples"
    upload_input_args=(--reject_all_full_pass --min_score 0.0 --max_score 0.999999)
  else
    echo "Skipping logical solver prefilter evaluation; uploading compiler-verified generated samples directly."
  fi
  shard_count=$(wc -w <<< "${LOGICAL_SKILL_SP_SHARD_GPUS:-0 1 2 3 4 5 6 7}")
  python3 question_evaluate/logical_upload.py \
    --dataset_name "$experiment_name" \
    --experiment_name "$candidate_name" \
    --num_shards "$shard_count" \
    --merge_filtered_output \
    --target_size "$dataset_target" \
    --filtered_output "$filtered_output" \
    --removed_problem_output "$removed_problem_output" \
    --allow_empty \
    "${upload_input_args[@]}" \
    "${upload_skill_args[@]}"
  current_count=$(count_records)
  echo "Filtered logical solver samples: $current_count/$dataset_target"
  if [[ "$current_count" -ge "$dataset_target" ]]; then
    break
  fi
  attempt=$((attempt + 1))
done

final_count=$(count_records)
if [[ "$dynamic_sampling" == "1" ]]; then
  if [[ "$final_count" -le 0 ]]; then
    echo "No logical samples were collected for dynamic solver training." >&2
    exit 1
  fi
elif [[ "$final_count" -lt "$rollout_batch_size" ]]; then
  echo "Only collected $final_count logical samples, fewer than rollout batch size $rollout_batch_size." >&2
  exit 1
fi

if [[ "${LOGICAL_SKILL_SP_ENABLED:-0}" == "1" && "${LOGICAL_SKILL_SP_RUN_INDUCTION:-0}" == "1" ]]; then
  python3 -m logical_reasoning.induce_skills \
    --model "${LOGICAL_SKILL_SP_INDUCTION_MODEL_PATH:-$questioner_model_path}" \
    --input "$filtered_output" \
    --skill_library_path "$LOGICAL_SKILL_SP_LIBRARY_PATH" \
    --iteration "${SKILL_SP_ITERATION:-0}" \
    --min_new_skills "${LOGICAL_SKILL_SP_MIN_NEW_SKILLS:-10}" \
    --max_tokens "${LOGICAL_SKILL_SP_INDUCTION_MAX_TOKENS:-8192}"
fi

if [[ "${LOGICAL_SKILL_SP_ENABLED:-0}" == "1" && "${LOGICAL_SKILL_SP_RUN_REFINEMENT:-0}" == "1" ]]; then
  evidence_path=${LOGICAL_SKILL_SP_REFINEMENT_EVIDENCE_OUTPUT:-}
  if [[ -z "$evidence_path" || ! -f "$evidence_path" ]]; then
    echo "LOGICAL_SKILL_SP_RUN_REFINEMENT=1 requires an existing LOGICAL_SKILL_SP_REFINEMENT_EVIDENCE_OUTPUT." >&2
    exit 1
  fi
  python3 -m logical_reasoning.refine_skills \
    --model "${LOGICAL_SKILL_SP_REFINEMENT_MODEL_PATH:-$questioner_model_path}" \
    --evidence "$evidence_path" \
    --skill_library_path "$LOGICAL_SKILL_SP_LIBRARY_PATH" \
    --max_tokens "${LOGICAL_SKILL_SP_REFINEMENT_MAX_TOKENS:-8192}"
fi
solver_actor_batch_arg=()
if [[ -n "$solver_actor_global_batch_size" ]]; then
  solver_actor_batch_arg=("worker.actor.global_batch_size=$solver_actor_global_batch_size")
fi
solver_train_dataset_path="${STORAGE_PATH}/datasets/${experiment_name}"
python3 -m verl.trainer.main \
  config=examples/config.yaml \
  data.train_files="${solver_train_dataset_path}@train" \
  data.val_files="${solver_train_dataset_path}@train" \
  data.max_prompt_length="$max_prompt_length" \
  data.max_response_length="$max_response_length" \
  data.rollout_batch_size="$rollout_batch_size" \
  data.shuffle="$data_shuffle" \
  data.format_prompt=./examples/format_prompt/logical_solver.jinja \
  worker.actor.model.model_path="$solver_model_path" \
  worker.reward.reward_function=./examples/reward_function/logical_reasoning.py:compute_score \
  worker.rollout.n="$solver_rollout_n" \
  worker.rollout.max_num_batched_tokens="$max_num_batched_tokens" \
  worker.actor.micro_batch_size_per_device_for_update=1 \
  worker.actor.micro_batch_size_per_device_for_experience=1 \
  trainer.experiment_name="$experiment_name" \
  trainer.save_checkpoint_path="${STORAGE_PATH}/models/${experiment_name}/" \
  trainer.total_epochs=100 \
  trainer.max_steps="$solver_max_steps" \
  trainer.val_freq="$solver_val_freq" \
  trainer.val_before_train="$solver_val_before_train" \
  trainer.save_freq="$solver_max_steps" \
  trainer.save_limit=1 \
  "${SKILL_SP_TRAINER_EXTRA_ARGS_ARRAY[@]}" \
  "${solver_actor_batch_arg[@]}" \
  trainer.val_generations_to_log=${WANDB_GENERATIONS_TO_LOG:-16}

if [[ "${LOGICAL_SKILL_SP_ENABLED:-0}" == "1" && "$dynamic_sampling" == "1" && -f "$dynamic_stats_output" ]]; then
  python3 -m logical_reasoning.curriculum \
    --dynamic_stats "$dynamic_stats_output" \
    --skill_library_path "$LOGICAL_SKILL_SP_LIBRARY_PATH" \
    --iteration "${SKILL_SP_ITERATION:-0}"
fi

python3 scripts/model_merger.py --local_dir "${STORAGE_PATH}/models/${experiment_name}/global_step_${solver_max_steps}/actor"
bash evaluation/zebra_evaluate.bash "${STORAGE_PATH}/models/${experiment_name}/global_step_${solver_max_steps}/actor/huggingface"
