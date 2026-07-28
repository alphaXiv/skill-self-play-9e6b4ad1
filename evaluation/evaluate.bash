#!/bin/bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

export VLLM_DISABLE_COMPILE_CACHE=1
model_name=$1
benchmark_max_tokens=${2:-${SKILL_SP_BENCHMARK_MAX_TOKENS:-${SKILL_SP_EVALUATE_MAX_TOKENS:-16384}}}
benchmark_num_samples=${SKILL_SP_BENCHMARK_NUM_SAMPLES:-8}
benchmark_datasets=${SKILL_SP_BENCHMARK_DATASETS:-api_bank,bfcl_simple_python,bfcl_simple_java,bfcl_simple_javascript,bfcl_multiple,bfcl_live_simple,bfcl_live_multiple}
api_bank_data_dir="${API_BANK_DATA_DIR:-${REPO_ROOT}/benchmarks/API-Bank}"

python -m tool_call.validate_api_bank --data_dir "$api_bank_data_dir"

CUDA_VISIBLE_DEVICES="${SKILL_SP_EVAL_GPU:-0}" \
python -m evaluation.generate --model "$model_name" --dataset "$benchmark_datasets" --max_tokens "$benchmark_max_tokens" --num_samples "$benchmark_num_samples"

python -m evaluation.accuracy_table --model_name "$model_name"
python -m evaluation.accuracy_table --all_models
python -m evaluation.accuracy_table --model_name "$model_name" --raw
python -m evaluation.accuracy_table --all_models --raw

echo "==> All tasks have finished!"
