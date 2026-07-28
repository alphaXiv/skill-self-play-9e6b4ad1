#!/usr/bin/env python
import argparse
import json
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import vllm
from transformers import AutoTokenizer

from utils.vllm_utils import llm_context_kwargs, trust_remote_code_enabled
from safe_json import write_json
from tool_call.grading import summarize_tool_call_predictions
from tool_call.prompts import build_skill_guided_solver_system, default_solver_system_prompt


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate generated tool-call samples using vLLM.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Base", help="Path to the model in Hugging Face format.")
    parser.add_argument("--num_samples", type=int, default=9, help="Number of candidate tool calls to generate per sample.")
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=int(os.getenv("SKILL_SP_EVALUATE_MAX_TOKENS", "4096")),
        help="Maximum generated tokens per solver sample.",
    )
    parser.add_argument("--suffix", type=str, default="0", help="A unique suffix for file naming, often the GPU index.")
    parser.add_argument("--save_name", type=str, required=True, help="A base name for input and output files.")
    parser.add_argument("--skill_mode", action="store_true", help="Append oracle solver-skill guidance to the solver system prompt.")
    parser.add_argument(
        "--skill_library_path",
        type=str,
        default=os.getenv("SKILL_SP_LIBRARY_PATH"),
        help="Skill JSON library path used to locate the sibling package root for oracle solver skills.",
    )
    parser.add_argument("--package_library_path", type=str, default=None, help="Optional Agent-Skill-style package root.")
    return parser.parse_args()


def _chat_from_item(
    item,
    skill_mode: bool,
    *,
    skill_library_path: str | None = None,
    package_library_path: str | None = None,
):
    system = str(item.get("system") or default_solver_system_prompt())
    if skill_mode:
        system = build_skill_guided_solver_system(
            system,
            item,
            package_root=package_library_path,
            library_path=skill_library_path,
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": str(item.get("user") or "")}]


def main(args):
    storage_path = os.getenv("STORAGE_PATH", "/tmp")
    input_file = f"{storage_path}/generated_question/{args.save_name}_{args.suffix}.json"
    output_file = f"{storage_path}/generated_question/{args.save_name}_{args.suffix}_results.json"

    print(f"[{args.suffix}] Loading data from: {input_file}")
    try:
        with open(input_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"[{args.suffix}] ERROR: Input file not found: {input_file}", file=sys.stderr)
        raise SystemExit(1)

    candidates = [item for item in data if item.get("score") == 0 and item.get("system") and item.get("user") and item.get("answer")]
    if not candidates:
        print(f"[{args.suffix}] No valid generated samples to evaluate. Exiting.")
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        write_json(output_file, [])
        return

    print(f"[{args.suffix}] Found {len(candidates)} generated tool-call samples.")
    trust_remote_code = trust_remote_code_enabled()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trust_remote_code)
    model = vllm.LLM(
        model=args.model,
        tokenizer=args.model,
        gpu_memory_utilization=0.85,
        seed=int(args.suffix) if str(args.suffix).isdigit() else 0,
        trust_remote_code=trust_remote_code,
        **llm_context_kwargs(require_enable_env=True),
    )
    sample_params = vllm.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=1.0,
        top_p=1.0,
        top_k=40,
        stop_token_ids=[tokenizer.eos_token_id],
        n=args.num_samples,
    )

    chats = [
        _chat_from_item(
            item,
            args.skill_mode,
            skill_library_path=args.skill_library_path,
            package_library_path=args.package_library_path,
        )
        for item in candidates
    ]
    if tokenizer.chat_template:
        prompts = [
            tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, add_special_tokens=True)
            for chat in chats
        ]
    else:
        prompts = ["\n".join(f"{message['role']}: {message['content']}" for message in chat) for chat in chats]

    responses = model.generate(prompts, sampling_params=sample_params, use_tqdm=True)
    results_all = []
    for response, source_item in zip(responses, candidates):
        raw_outputs = [output.text for output in response.outputs]
        stats = summarize_tool_call_predictions(raw_outputs, source_item["answer"])
        metadata = {
            key: value
            for key, value in source_item.items()
            if key.startswith("skill_") or key.startswith("source_skill_")
        }
        results_all.append(
            {
                "system": source_item["system"],
                "user": source_item["user"],
                "answer": stats.majority_answer,
                "score": stats.p_hat,
                "reference_answer": source_item["answer"],
                "majority_answer": stats.majority_answer,
                "majority_count": stats.majority_count,
                "majority_score": stats.majority_score,
                "unique_majority": int(stats.unique_majority),
                "p_hat": stats.p_hat,
                "consistency": int(stats.consistency),
                "valid_answer_count": stats.valid_answer_count,
                "total_samples": stats.total_samples,
                "answer_counts": stats.answer_counts,
                "results": raw_outputs,
                "parsed_predictions": stats.parsed_predictions,
                **metadata,
            }
        )

    print(f"[{args.suffix}] Processed {len(results_all)} samples. Saving results to: {output_file}")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    write_json(output_file, results_all, indent=2, ensure_ascii=False)
    os.remove(input_file)


if __name__ == "__main__":
    main(parse_args())
