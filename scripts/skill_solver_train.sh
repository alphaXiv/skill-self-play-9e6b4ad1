#!/bin/bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

solver_model_path=$1
questioner_model_path=$2
experiment_name=$3
current_iteration=${4:-0}
induction_model_path=${SKILL_SP_INDUCTION_MODEL_PATH:-${5:-$questioner_model_path}}
max_prompt_length=${6:-${SKILL_SP_MAX_PROMPT_LENGTH:-16384}}
max_response_length=${7:-${SKILL_SP_MAX_RESPONSE_LENGTH:-16384}}
generate_max_tokens=${8:-${SKILL_SP_GENERATE_MAX_TOKENS:-$max_response_length}}
evaluate_max_tokens=${9:-${SKILL_SP_EVALUATE_MAX_TOKENS:-$max_response_length}}
max_num_batched_tokens=${10:-${SKILL_SP_MAX_NUM_BATCHED_TOKENS:-$((max_prompt_length + max_response_length))}}
api_bank_data_dir="${API_BANK_DATA_DIR:-${REPO_ROOT}/benchmarks/API-Bank}"
next_iteration=$((current_iteration + 1))

source scripts/trainer_extra_args.sh

export SKILL_SP_LOCAL_LOCK_DIR="${SKILL_SP_LOCAL_LOCK_DIR:-${TMPDIR:-/tmp}/skill-sp-skill-library-locks}"
export SKILL_SP_JSON_WRITE_MODE="${SKILL_SP_JSON_WRITE_MODE:-direct}"
export SKILL_SP_LIBRARY_READ_ATTEMPTS="${SKILL_SP_LIBRARY_READ_ATTEMPTS:-10}"

python3 -m tool_call.validate_api_bank --data_dir "$api_bank_data_dir"

export SKILL_SP_MAX_PROMPT_LENGTH="$max_prompt_length"
export SKILL_SP_MAX_RESPONSE_LENGTH="$max_response_length"
export SKILL_SP_GENERATE_MAX_TOKENS="$generate_max_tokens"
export SKILL_SP_EVALUATE_MAX_TOKENS="$evaluate_max_tokens"
export SKILL_SP_BENCHMARK_MAX_TOKENS="${SKILL_SP_BENCHMARK_MAX_TOKENS:-$evaluate_max_tokens}"
export SKILL_SP_MAX_NUM_BATCHED_TOKENS="$max_num_batched_tokens"

skill_library_path=${SKILL_SP_LIBRARY_PATH:-${STORAGE_PATH}/skill_library/skills.json}
skill_library_path=$(python3 -c 'import sys; from skill_library.library import ensure_skill_library; print(ensure_skill_library(sys.argv[1]))' "$skill_library_path")
verified_path="${STORAGE_PATH}/generated_question/${experiment_name}_verified.json"
skill_verified_path="${STORAGE_PATH}/generated_question/${experiment_name}_skill_verified.json"
explore_verified_path="${STORAGE_PATH}/generated_question/${experiment_name}_explore_verified.json"
explore_induction_path="${STORAGE_PATH}/generated_question/${experiment_name}_explore_induction.json"
induction_report="${STORAGE_PATH}/generated_question/${experiment_name}_skill_induction.json"
refinement_evidence_output=${SKILL_SP_REFINEMENT_EVIDENCE_OUTPUT:-${STORAGE_PATH}/generated_question/${experiment_name}_skill_refinement_evidence.jsonl}
refinement_packets_output=${SKILL_SP_REFINEMENT_PACKETS_OUTPUT:-${STORAGE_PATH}/generated_question/${experiment_name}_skill_refinement_packets.json}
refinement_report=${SKILL_SP_REFINEMENT_REPORT:-${STORAGE_PATH}/generated_question/${experiment_name}_skill_refinement_report.json}
retired_skill_output="${STORAGE_PATH}/skill_library/retired_skills.jsonl"
solver_pool_path=${SKILL_SP_SOLVER_POOL_PATH:-${STORAGE_PATH}/generated_question/skill_solver_training_pool.json}
skill_solver_pool_path=${SKILL_SP_SKILL_SOLVER_POOL_PATH:-${STORAGE_PATH}/generated_question/skill_solver_skill_pool.json}
explore_solver_pool_path=${SKILL_SP_EXPLORE_SOLVER_POOL_PATH:-${STORAGE_PATH}/generated_question/skill_solver_explore_pool.json}
removed_problem_output=${SKILL_SP_SOLVER_REMOVED_PATH:-${STORAGE_PATH}/generated_question/skill_solver_removed_problems.jsonl}
dynamic_target_groups=${SKILL_SP_DYNAMIC_TARGET_GROUPS:-128}
dynamic_max_refill_batches=${SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES:-64}
solver_dataset_target=${SKILL_SP_SOLVER_DATASET_SIZE:-8000}
solver_generate_samples_per_shard=${SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD:-4000}
explore_generate_samples_per_shard=${SKILL_SP_EXPLORE_GENERATE_SAMPLES_PER_SHARD:-$solver_generate_samples_per_shard}
solver_dataset_max_attempts=${SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS:-10}
question_generate_temperature=${SKILL_SP_GENERATE_TEMPERATURE:-1.0}
question_generate_top_p=${SKILL_SP_GENERATE_TOP_P:-0.95}
solver_skill_data_ratio=${SKILL_SP_SOLVER_SKILL_DATA_RATIO:-0.5}
solver_explore_data_ratio=${SKILL_SP_SOLVER_EXPLORE_DATA_RATIO:-0.5}
solver_max_steps=${SKILL_SP_SOLVER_MAX_STEPS:-15}
solver_rollout_n=${SKILL_SP_SOLVER_ROLLOUT_N:-5}
solver_probe_samples=${SKILL_SP_SOLVER_PROBE_SAMPLES:-10}
solver_actor_global_batch_size=${SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE:-}
run_induction=${SKILL_SP_RUN_INDUCTION:-1}
solver_val_before_train=${SKILL_SP_SOLVER_VAL_BEFORE_TRAIN:-true}
solver_val_freq=${SKILL_SP_SOLVER_VAL_FREQ:-5}
explore_questioner_model_path=${SKILL_SP_EXPLORE_QUESTIONER_MODEL_PATH:-${11:-}}
require_fixed_solver_dataset=0
refinement_enabled=${SKILL_SP_REFINEMENT_ENABLED:-0}
refinement_apply=${SKILL_SP_REFINEMENT_APPLY:-1}
dynamic_sampling=1

if [[ -z "$explore_questioner_model_path" ]]; then
    echo "Explore/no-skill questioner model is required. Set SKILL_SP_EXPLORE_QUESTIONER_MODEL_PATH or pass it as the 11th argument." >&2
    exit 1
fi

for numeric_var in dynamic_target_groups dynamic_max_refill_batches solver_dataset_target solver_generate_samples_per_shard explore_generate_samples_per_shard solver_dataset_max_attempts; do
    if ! [[ "${!numeric_var}" =~ ^[0-9]+$ ]]; then
        echo "$numeric_var must be a non-negative integer, got: ${!numeric_var}" >&2
        exit 1
    fi
done
for numeric_var in solver_max_steps solver_rollout_n solver_probe_samples; do
    if ! [[ "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
        echo "$numeric_var must be a positive integer, got: ${!numeric_var}" >&2
        exit 1
    fi
done
if [[ -n "$solver_actor_global_batch_size" && ! "$solver_actor_global_batch_size" =~ ^[1-9][0-9]*$ ]]; then
    echo "SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE must be a positive integer, got: $solver_actor_global_batch_size" >&2
    exit 1
fi
if [[ "$dynamic_target_groups" -le 0 || "$solver_generate_samples_per_shard" -le 0 || "$explore_generate_samples_per_shard" -le 0 || "$solver_dataset_max_attempts" -le 0 ]]; then
    echo "SKILL_SP_DYNAMIC_TARGET_GROUPS, SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD, SKILL_SP_EXPLORE_GENERATE_SAMPLES_PER_SHARD, and SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS must be positive." >&2
    exit 1
fi

ratio_info=$(python3 - "$solver_dataset_target" "$solver_skill_data_ratio" "$solver_explore_data_ratio" <<'PY'
import sys

target = int(sys.argv[1])
skill_ratio = float(sys.argv[2])
explore_ratio = float(sys.argv[3])
if skill_ratio < 0 or explore_ratio < 0 or skill_ratio + explore_ratio <= 0:
    raise SystemExit("SKILL_SP_SOLVER_SKILL_DATA_RATIO and SKILL_SP_SOLVER_EXPLORE_DATA_RATIO must be non-negative and sum to a positive value.")

ratio_sum = skill_ratio + explore_ratio
if target > 0:
    skill_target = int(round(target * skill_ratio / ratio_sum))
    skill_target = max(0, min(target, skill_target))
    explore_target = target - skill_target
else:
    skill_target = 0
    explore_target = 0

print(skill_target, explore_target, skill_ratio / ratio_sum, explore_ratio / ratio_sum)
PY
)
read -r skill_dataset_target explore_dataset_target normalized_skill_data_ratio normalized_explore_data_ratio <<< "$ratio_info"

if [[ "${SKILL_SP_FIXED_SOLVER_DATASET_SIZE:-0}" != "0" || "$solver_dataset_target" -gt 0 ]]; then
    require_fixed_solver_dataset=1
fi

if [[ "$require_fixed_solver_dataset" -eq 1 && "$solver_dataset_target" -le 0 ]]; then
    echo "SKILL_SP_SOLVER_DATASET_SIZE must be set to a positive integer when fixed solver dataset size is enabled." >&2
    exit 1
fi

export SKILL_SP_ENABLED=1
export SKILL_SP_LIBRARY_PATH="$skill_library_path"
export SKILL_SP_ITERATION="$current_iteration"
export SKILL_SP_USE_QUALITY=${SKILL_SP_USE_QUALITY:-1}
export SKILL_SP_MATERIALIZE_PACKAGES=${SKILL_SP_MATERIALIZE_PACKAGES:-1}
export SKILL_SP_RETIRED_SKILL_PATH="$retired_skill_output"
export SKILL_SP_DYNAMIC_SAMPLING="$dynamic_sampling"
export SKILL_SP_DYNAMIC_TARGET_GROUPS="$dynamic_target_groups"
export SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES="$dynamic_max_refill_batches"
export SKILL_SP_SOLVER_POOL_PATH="$solver_pool_path"
export SKILL_SP_SOLVER_REMOVED_PATH="$removed_problem_output"
export VLLM_DISABLE_COMPILE_CACHE=1
refinement_extra_args=()
if [[ "$refinement_enabled" == "1" ]]; then
    export SKILL_SP_REFINEMENT_EVIDENCE_OUTPUT="$refinement_evidence_output"
    refinement_extra_args=(--refinement_evidence_output "$refinement_evidence_output")
else
    unset SKILL_SP_REFINEMENT_EVIDENCE_OUTPUT
fi

python3 -m skill_library.library --path "$SKILL_SP_LIBRARY_PATH"

echo "Start skill-guided solver iteration $current_iteration -> $next_iteration"
echo "Questioner: $questioner_model_path"
echo "Solver: $solver_model_path"
echo "Skill induction model: $induction_model_path"
echo "Skill library: $SKILL_SP_LIBRARY_PATH"
echo "Skill disclosure level: ${SKILL_SP_SKILL_DISCLOSURE_LEVEL:-full}"
echo "Skill package materialization: ${SKILL_SP_MATERIALIZE_PACKAGES:-0} validators=${SKILL_SP_VALIDATORS_ENABLED:-0}"
echo "Solver training pool: $SKILL_SP_SOLVER_POOL_PATH"
echo "Skill solver sub-pool: $skill_solver_pool_path"
echo "Explore solver sub-pool: $explore_solver_pool_path"
echo "Removed solver problems: $SKILL_SP_SOLVER_REMOVED_PATH"
echo "Dynamic solver target groups: $SKILL_SP_DYNAMIC_TARGET_GROUPS"
echo "Dynamic solver sampling: $SKILL_SP_DYNAMIC_SAMPLING"
echo "Dynamic solver max refill batches: $SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES"
echo "Solver dataset target: $solver_dataset_target"
echo "Solver mix target: skill=$skill_dataset_target explore=$explore_dataset_target ratio=${normalized_skill_data_ratio}/${normalized_explore_data_ratio}"
echo "Solver generate samples per shard: $solver_generate_samples_per_shard"
echo "Explore generate samples per shard: $explore_generate_samples_per_shard"
echo "Solver data max attempts: $solver_dataset_max_attempts"
echo "Question generation sampling: temperature=$question_generate_temperature top_p=$question_generate_top_p"
echo "Explore questioner: $explore_questioner_model_path"
echo "Skill refinement: enabled=$refinement_enabled apply=$refinement_apply evidence=$refinement_evidence_output"
echo "Solver workload: rollout_n=$solver_rollout_n probe_samples=$solver_probe_samples max_steps=$solver_max_steps induction=$run_induction"
echo "Lengths: prompt=$max_prompt_length response=$max_response_length generate=$generate_max_tokens evaluate=$evaluate_max_tokens max_num_batched_tokens=$max_num_batched_tokens"

local_removed_problem_path=""
removed_problem_sync_enabled=0

prepare_local_removed_problem_log() {
    local local_removed_dir
    local_removed_dir=${SKILL_SP_LOCAL_REMOVED_DIR:-${TMPDIR:-/tmp}/skill-sp-removed-${experiment_name}-$$}
    mkdir -p "$local_removed_dir"
    local_removed_problem_path="${local_removed_dir}/$(basename "$removed_problem_output")"

    if [[ -f "$removed_problem_output" ]]; then
        cp "$removed_problem_output" "$local_removed_problem_path"
    else
        : > "$local_removed_problem_path"
    fi

    removed_problem_sync_enabled=1
    export SKILL_SP_SOLVER_REMOVED_PATH="$local_removed_problem_path"
    echo "Trainer removed solver problems local copy: $SKILL_SP_SOLVER_REMOVED_PATH"
    echo "Trainer removed solver problems sync target: $removed_problem_output"
}

sync_local_removed_problem_log() {
    if [[ "$removed_problem_sync_enabled" -ne 1 || -z "$local_removed_problem_path" || ! -f "$local_removed_problem_path" ]]; then
        return
    fi

    python3 - "$removed_problem_output" "$local_removed_problem_path" <<'PY'
import json
import os
import sys

output_path, local_path = sys.argv[1], sys.argv[2]


def record_key(line):
    line = line.strip()
    if not line:
        return None
    try:
        item = json.loads(line)
    except json.JSONDecodeError:
        return ("raw", line)
    problem_key = str(item.get("problem_key") or "").strip()
    if problem_key:
        return ("problem", problem_key)
    system = str(item.get("system") or "").strip()
    user = str(item.get("user") or item.get("problem") or item.get("question") or "").strip()
    key = f"{system}\n\n{user}".strip()
    if key:
        return ("problem", key)
    return ("raw", line)


merged = []
seen = set()
for path in (output_path, local_path):
    if not path or not os.path.exists(path):
        continue
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            key = record_key(line)
            if key is None or key in seen:
                continue
            seen.add(key)
            merged.append(line.rstrip("\n"))

os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
tmp_path = f"{output_path}.tmp"
with open(tmp_path, "w", encoding="utf-8") as f:
    for line in merged:
        f.write(line)
        f.write("\n")
os.replace(tmp_path, output_path)
print(f"Synced {len(merged)} removed solver problems to {output_path}")
PY
}

trap sync_local_removed_problem_log EXIT

count_json_samples() {
    python3 - "$1" <<'PY'
import json
import os
import sys

path = sys.argv[1]
if not os.path.exists(path):
    print(0)
    raise SystemExit

with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)
print(len(data) if isinstance(data, list) else 0)
PY
}

count_solver_pool_samples() {
    count_json_samples "$solver_pool_path"
}

if [[ "$require_fixed_solver_dataset" -eq 1 ]]; then
    echo "Fixed solver dataset size enabled: target=$solver_dataset_target, max_attempts=$solver_dataset_max_attempts"
    rm -f "$verified_path"
    rm -f "$skill_verified_path"
    rm -f "$explore_verified_path"
    rm -f "$explore_induction_path"
fi
if [[ "$refinement_enabled" == "1" ]]; then
    rm -f "$refinement_evidence_output"
fi

if [[ "$require_fixed_solver_dataset" -eq 1 && "$skill_dataset_target" -le 0 ]]; then
    echo "Skipping skill-guided solver data collection because skill target is $skill_dataset_target."
else
    attempt=1
    while true; do
        if [[ "$require_fixed_solver_dataset" -eq 1 ]]; then
            candidate_name="${experiment_name}_skill_supplement_${attempt}"
            upload_extra_args=(--merge_filtered_output --target_size "$skill_dataset_target" --preserve_over_target)
            echo "Generating skill-guided questions (attempt $attempt/$solver_dataset_max_attempts)"
        else
            candidate_name="${experiment_name}_skill"
            upload_extra_args=()
            echo "Generating skill-guided questions"
        fi

        bash question_generate/question_generate.bash \
            "$questioner_model_path" \
            "$solver_generate_samples_per_shard" \
            "$candidate_name" \
            --max_tokens "$generate_max_tokens" \
            --temperature "$question_generate_temperature" \
            --top_p "$question_generate_top_p" \
            --skill_library_path "$SKILL_SP_LIBRARY_PATH" \
            --iteration "$current_iteration" \
            "${refinement_extra_args[@]}"

        echo "Evaluating skill-guided generated questions with skill-guided frozen solver"
        bash question_evaluate/evaluate.sh \
            "$solver_model_path" \
            "$candidate_name" \
            --max_tokens "$evaluate_max_tokens" \
            --skill_mode \
            --skill_library_path "$SKILL_SP_LIBRARY_PATH" \
            --num_samples "$solver_probe_samples"

        echo "Preparing skill-guided consistency-verified local dataset"
        python3 question_evaluate/upload.py \
            --dataset_name "${experiment_name}_skill_stage" \
            --max_score 0.75 \
            --min_score 0.25 \
            --experiment_name "$candidate_name" \
            --score_key p_hat \
            --answer_source majority \
            --require_consistency \
            --require_unique_majority \
            --reject_perfect_majority \
            --disable_score_filter \
            --filtered_output "$skill_verified_path" \
            --update_skill_stats \
            --skill_library_path "$SKILL_SP_LIBRARY_PATH" \
            --iteration "$current_iteration" \
            --prune_easy_skills \
            --easy_skill_min_attempts "${SKILL_SP_EASY_SKILL_MIN_ATTEMPTS:-8}" \
            --easy_skill_avg_p_hat_threshold "${SKILL_SP_EASY_SKILL_AVG_PHAT_THRESHOLD:-0.75}" \
            --easy_skill_too_easy_rate_threshold "${SKILL_SP_EASY_SKILL_TOO_EASY_RATE_THRESHOLD:-0.6}" \
            --retired_skill_output "$retired_skill_output" \
            --cumulative_output "$skill_solver_pool_path" \
            --removed_problem_output "$removed_problem_output" \
            --data_source skill \
            --keep_result_files \
            --log_wandb \
            "${refinement_extra_args[@]}" \
            "${upload_extra_args[@]}"

        if [[ "$require_fixed_solver_dataset" -ne 1 ]]; then
            break
        fi

        current_count=$(count_json_samples "$skill_verified_path")
        echo "Verified skill-guided solver training samples: $current_count/$skill_dataset_target"
        if [[ "$current_count" -ge "$skill_dataset_target" ]]; then
            break
        fi

        if [[ "$attempt" -ge "$solver_dataset_max_attempts" ]]; then
            echo "Warning: only collected $current_count/$skill_dataset_target skill-guided solver training samples after $attempt attempts; continuing with current dataset." >&2
            break
        fi

        attempt=$((attempt + 1))
    done
fi

if [[ "$require_fixed_solver_dataset" -eq 1 && "$explore_dataset_target" -le 0 ]]; then
    echo "Skipping explore solver data collection because explore target is $explore_dataset_target."
else
    attempt=1
    while true; do
        if [[ "$require_fixed_solver_dataset" -eq 1 ]]; then
            candidate_name="${experiment_name}_explore_supplement_${attempt}"
            upload_extra_args=(--merge_filtered_output --target_size "$explore_dataset_target" --preserve_over_target)
            echo "Generating explore questions without skill (attempt $attempt/$solver_dataset_max_attempts)"
        else
            candidate_name="${experiment_name}_explore"
            upload_extra_args=()
            echo "Generating explore questions without skill"
        fi

        SKILL_SP_ENABLED=0 bash question_generate/question_generate.bash \
            "$explore_questioner_model_path" \
            "$explore_generate_samples_per_shard" \
            "$candidate_name" \
            --max_tokens "$generate_max_tokens" \
            --temperature "$question_generate_temperature" \
            --top_p "$question_generate_top_p"

        echo "Evaluating explore generated questions with no-skill frozen solver"
        bash question_evaluate/evaluate.sh \
            "$solver_model_path" \
            "$candidate_name" \
            --max_tokens "$evaluate_max_tokens" \
            --num_samples "$solver_probe_samples"

        echo "Preparing explore consistency-verified local dataset"
        python3 question_evaluate/upload.py \
            --dataset_name "${experiment_name}_explore_stage" \
            --max_score 0.75 \
            --min_score 0.25 \
            --experiment_name "$candidate_name" \
            --score_key p_hat \
            --answer_source reference \
            --require_consistency \
            --require_unique_majority \
            --filtered_output "$explore_verified_path" \
            --cumulative_output "$explore_solver_pool_path" \
            --removed_problem_output "$removed_problem_output" \
            --data_source explore \
            --keep_result_files \
            --log_wandb \
            "${upload_extra_args[@]}"

        if [[ "$require_fixed_solver_dataset" -ne 1 ]]; then
            break
        fi

        current_count=$(count_json_samples "$explore_verified_path")
        echo "Verified explore solver training samples: $current_count/$explore_dataset_target"
        if [[ "$current_count" -ge "$explore_dataset_target" ]]; then
            break
        fi

        if [[ "$attempt" -ge "$solver_dataset_max_attempts" ]]; then
            echo "Warning: only collected $current_count/$explore_dataset_target explore solver training samples after $attempt attempts; continuing with current dataset." >&2
            break
        fi

        attempt=$((attempt + 1))
    done
fi

echo "Building mixed solver pool"
python3 question_evaluate/mix_solver_pools.py \
    --dataset_name "$experiment_name" \
    --skill_pool "$skill_verified_path" \
    --explore_pool "$explore_verified_path" \
    --output_pool "$solver_pool_path" \
    --filtered_output "$verified_path" \
    --removed_problem_output "$removed_problem_output" \
    --target_size "$solver_dataset_target" \
    --skill_ratio "$solver_skill_data_ratio" \
    --explore_ratio "$solver_explore_data_ratio"

if [[ "$require_fixed_solver_dataset" -eq 1 && "${SKILL_SP_ALLOW_INCOMPLETE_SOLVER_DATASET:-0}" == "0" ]]; then
    skill_final_count=$(count_json_samples "$skill_verified_path")
    explore_final_count=$(count_json_samples "$explore_verified_path")

    if [[ "$skill_dataset_target" -gt 0 && "$skill_final_count" -lt "$skill_dataset_target" ]]; then
        echo "Only collected $skill_final_count/$skill_dataset_target skill-guided solver training samples; aborting before trainer startup." >&2
        echo "Inspect questioner contract metrics and generated samples, or set SKILL_SP_ALLOW_INCOMPLETE_SOLVER_DATASET=1 for an explicit debugging run." >&2
        exit 1
    fi
    if [[ "$explore_dataset_target" -gt 0 && "$explore_final_count" -lt "$explore_dataset_target" ]]; then
        echo "Only collected $explore_final_count/$explore_dataset_target explore solver training samples; aborting before trainer startup." >&2
        echo "Inspect questioner contract metrics and generated samples, or set SKILL_SP_ALLOW_INCOMPLETE_SOLVER_DATASET=1 for an explicit debugging run." >&2
        exit 1
    fi
fi

solver_pool_count=$(count_solver_pool_samples)
if [[ "$solver_pool_count" -le 0 ]]; then
    echo "No solver training samples are available in $solver_pool_path; aborting before trainer startup." >&2
    exit 1
fi
if [[ "$solver_pool_count" -lt "$SKILL_SP_DYNAMIC_TARGET_GROUPS" ]]; then
    echo "Only $solver_pool_count solver training samples are available in $solver_pool_path, fewer than dynamic target groups $SKILL_SP_DYNAMIC_TARGET_GROUPS; aborting before trainer startup." >&2
    exit 1
fi
echo "Solver training pool samples available: $solver_pool_count"

echo "Training solver"
print_trainer_extra_args
prepare_local_removed_problem_log
solver_actor_batch_arg=()
if [[ -n "$solver_actor_global_batch_size" ]]; then
    solver_actor_batch_arg=("worker.actor.global_batch_size=$solver_actor_global_batch_size")
fi
solver_train_dataset_path="${STORAGE_PATH}/datasets/${experiment_name}"
solver_val_dataset_path="$api_bank_data_dir"
python3 -m verl.trainer.main \
    config=examples/config.yaml \
    data.max_prompt_length="$max_prompt_length" \
    data.max_response_length="$max_response_length" \
    worker.actor.model.model_path="$solver_model_path" \
    trainer.experiment_name="$experiment_name" \
    trainer.save_checkpoint_path="${STORAGE_PATH}/models/${experiment_name}/" \
    data.train_files="${solver_train_dataset_path}@train" \
    data.val_files="${solver_val_dataset_path}@train" \
    data.rollout_batch_size="$SKILL_SP_DYNAMIC_TARGET_GROUPS" \
    data.shuffle=false \
    trainer.total_epochs=100 \
    trainer.max_steps="$solver_max_steps" \
    data.format_prompt=./examples/format_prompt/tool_call_solver.jinja \
    worker.reward.reward_function=./examples/reward_function/tool_call.py:compute_score \
    worker.rollout.n="$solver_rollout_n" \
    trainer.val_freq="$solver_val_freq" \
    trainer.val_before_train="$solver_val_before_train" \
    trainer.save_freq="$solver_max_steps" \
    trainer.save_limit=1 \
    worker.actor.micro_batch_size_per_device_for_update=1 \
    worker.actor.micro_batch_size_per_device_for_experience=1 \
    worker.rollout.max_num_batched_tokens="$max_num_batched_tokens" \
    trainer.val_generations_to_log=${WANDB_GENERATIONS_TO_LOG:-16} \
    "${SKILL_SP_TRAINER_EXTRA_ARGS_ARRAY[@]}" \
    "${solver_actor_batch_arg[@]}"
sync_local_removed_problem_log
export SKILL_SP_SOLVER_REMOVED_PATH="$removed_problem_output"

echo "Merging solver model"
python3 scripts/model_merger.py --local_dir "${STORAGE_PATH}/models/${experiment_name}/global_step_${solver_max_steps}/actor"

echo "Running solver evaluation"
bash evaluation/evaluate.bash "${STORAGE_PATH}/models/${experiment_name}/global_step_${solver_max_steps}/actor/huggingface" "$SKILL_SP_BENCHMARK_MAX_TOKENS"

explore_induction_count=$(count_json_samples "$explore_verified_path")
if [[ "$run_induction" != "1" ]]; then
    echo "Skipping skill induction."
elif [[ "$explore_induction_count" -le 0 ]]; then
    echo "No newly accepted explore samples for skill induction; skill library unchanged."
else
    python3 - "$explore_verified_path" "$explore_induction_path" "$removed_problem_output" <<'PY'
import json
import os
import sys

input_path, output_path, removed_path = sys.argv[1], sys.argv[2], sys.argv[3]


def record_key(record):
    system = str(record.get("system") or "").strip()
    user = str(record.get("user") or record.get("question") or record.get("problem") or "").strip()
    return f"{system}\n\n{user}".strip()


removed = set()
if removed_path and os.path.exists(removed_path):
    with open(removed_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = str(item.get("problem_key") or "").strip() or record_key(item)
            if key:
                removed.add(key)
            raw_user = str(item.get("user") or item.get("problem") or item.get("question") or "").strip()
            if raw_user:
                removed.add(raw_user)

with open(input_path, "r", encoding="utf-8") as f:
    records = json.load(f)
if not isinstance(records, list):
    records = []

filtered = [record for record in records if record_key(record) not in removed]
os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(filtered, f, indent=2, ensure_ascii=False)
    f.write("\n")

print(f"Filtered explore induction samples: {len(filtered)}/{len(records)} kept after removing {len(removed)} removed problem keys.")
PY
    explore_induction_count=$(count_json_samples "$explore_induction_path")
fi

if [[ "$run_induction" != "1" ]]; then
    echo "Skill induction is disabled for this arm; leaving the skill library unchanged."
elif [[ "$explore_induction_count" -le 0 ]]; then
    echo "No explore samples remain for skill induction after removed-problem filtering; skill library unchanged."
else
    echo "Inducing new skills from $explore_induction_count newly accepted explore samples"
    CUDA_VISIBLE_DEVICES=${SKILL_SP_INDUCTION_GPU:-0} python3 -m tool_call.induce_skills \
        --model "$induction_model_path" \
        --input "$explore_induction_path" \
        --skill_library_path "$SKILL_SP_LIBRARY_PATH" \
        --iteration "$next_iteration" \
        --min_new_skills "${SKILL_SP_MIN_NEW_SKILLS:-20}" \
        --candidate_batch_size "${SKILL_SP_INDUCTION_BATCH_SIZE:-50}" \
        --max_samples "${SKILL_SP_INDUCTION_MAX_SAMPLES:-0}" \
        --output_report "$induction_report"
fi

if [[ "$refinement_enabled" == "1" ]]; then
    if [[ ! -s "$refinement_evidence_output" ]]; then
        echo "No per-sample refinement evidence found; running package-only refinement review."
    fi
    refinement_model_path=${SKILL_SP_REFINEMENT_MODEL_PATH:-$induction_model_path}
    refinement_run_args=()
    if [[ "$refinement_apply" == "1" ]]; then
        refinement_run_args=(--apply)
    fi
    echo "Refining active skill packages with evidence path: $refinement_evidence_output"
    CUDA_VISIBLE_DEVICES=${SKILL_SP_REFINEMENT_GPU:-${SKILL_SP_INDUCTION_GPU:-0}} python3 -m tool_call.refine_skills \
        --model "$refinement_model_path" \
        --evidence "$refinement_evidence_output" \
        --skill_library_path "$SKILL_SP_LIBRARY_PATH" \
        --output_packets "$refinement_packets_output" \
        --output_report "$refinement_report" \
        "${refinement_run_args[@]}"
fi

echo "Skill-guided solver training finished"
