import argparse
import os
import random
import sys
from collections import Counter
from typing import Dict, List, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
import vllm
from transformers import AutoTokenizer
from vllm.outputs import RequestOutput

from utils.vllm_utils import llm_context_kwargs, trust_remote_code_enabled
from skill_library.library import (
    default_skill_library_path,
    ensure_skill_library,
    sample_skill,
    skill_metadata,
)
from skill_library.disclosure import resolve_skill_disclosure_level, skill_disclosure_metadata
from skill_library.package_library import expand_skill_for_disclosure, load_generation_skill_library
from safe_json import write_json
from tool_call.contracts import check_task_sample_contract
from tool_call.parsing import parse_task_sample
from tool_call.prompts import build_questioner_messages
from tool_call.refinement_evidence import append_refinement_evidence, build_refinement_evidence_record


STORAGE_PATH = os.getenv("STORAGE_PATH")


def get_response_mask(response_ids, eos_token_id, dtype):
    batch_size, seq_len = response_ids.shape
    mask = torch.ones((batch_size, seq_len), dtype=dtype)
    for i in range(batch_size):
        for j in range(seq_len):
            if response_ids[i][j] == eos_token_id:
                mask[i][j:] = 0
                break
    return mask


def _skill_mode_enabled(args) -> bool:
    return bool(args.skill_library_path) or os.getenv("SKILL_SP_ENABLED", "0") == "1"


def _sanitize_generated_text(text: str) -> str:
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def _build_prompts(tokenizer, args) -> Tuple[List[str], List[Dict[str, object]]]:
    rng = random.Random(int(args.suffix) if str(args.suffix).isdigit() else args.seed)
    skill_mode = _skill_mode_enabled(args)
    skills = None
    library_path = args.skill_library_path or default_skill_library_path()
    if skill_mode:
        ensure_skill_library(library_path)
        skills = load_generation_skill_library(
            library_path,
            package_root=args.package_library_path or None,
        )

    prompts = []
    metadata = []
    for _ in range(args.num_samples):
        if skill_mode:
            skill = sample_skill(
                skills,
                current_iteration=args.iteration,
                tau=args.skill_tau,
                rng=rng,
                use_quality=not args.disable_skill_quality_sampling,
                use_exploration=not args.disable_skill_exploration_sampling,
                use_decay=args.use_decay_sampling,
            )
            disclosure_level = resolve_skill_disclosure_level(skill, requested_level=args.skill_disclosure_level)
            expanded_skill = expand_skill_for_disclosure(
                skill,
                disclosure_level,
                package_root=args.package_library_path or None,
                library_path=library_path,
            )
            chat = build_questioner_messages(expanded_skill, disclosure_level=disclosure_level)
            metadata.append({**skill_metadata(expanded_skill), **skill_disclosure_metadata(expanded_skill, args.skill_disclosure_level)})
        else:
            chat = build_questioner_messages()
            metadata.append({})

        if tokenizer.chat_template:
            prompt = tokenizer.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True,
                add_special_tokens=True,
            )
        else:
            prompt = "\n".join(f"{message['role']}: {message['content']}" for message in chat)
        prompts.append(prompt)

    return prompts, metadata


def main(args):
    if STORAGE_PATH is None:
        raise RuntimeError("STORAGE_PATH must be set before running question generation.")

    model_seed = int(args.suffix) if str(args.suffix).isdigit() else args.seed
    trust_remote_code = trust_remote_code_enabled()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = vllm.LLM(
        model=args.model,
        tokenizer=args.model,
        seed=model_seed,
        trust_remote_code=trust_remote_code,
        **llm_context_kwargs(require_enable_env=True),
    )

    prompts, prompt_metadata = _build_prompts(tokenizer, args)
    print(
        "Question generation sampling: "
        f"temperature={args.temperature}, top_p={args.top_p}, max_tokens={args.max_tokens}"
    )
    sample_params = vllm.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        n=1,
        stop_token_ids=[tokenizer.eos_token_id],
    )

    completions: List[RequestOutput] = model.generate(prompts, sampling_params=sample_params)
    results = []
    refinement_evidence = []
    parsed_count = 0
    parse_failed_count = 0
    parse_exception_count = 0
    contract_valid_count = 0
    contract_error_counts = Counter()
    for completion, metadata in zip(completions, prompt_metadata):
        response = _sanitize_generated_text(completion.outputs[0].text)
        try:
            sample = parse_task_sample(response)
            if sample is None:
                parse_failed_count += 1
                failed = {"system": "", "user": response, "answer": "", "score": -1, **metadata}
                results.append(failed)
                refinement_evidence.append(
                    build_refinement_evidence_record(
                        failed,
                        stage="question_generate",
                        evidence_type="raw_negative",
                        filter_reason="questioner_parse_failed",
                        iteration=args.iteration,
                        extra_sample_fields={"raw_questioner_output": response},
                    )
                )
            else:
                parsed_count += 1
                contract = check_task_sample_contract(sample)
                if float(contract.get("contract_valid", 0.0)) >= 1.0:
                    contract_valid_count += 1
                else:
                    contract_error_counts.update(contract.get("contract_errors", []))
                results.append({"score": 0, **sample, **metadata})
        except Exception as exc:
            parse_exception_count += 1
            failed = {"system": "", "user": response, "answer": "", "score": -1, **metadata}
            results.append(failed)
            refinement_evidence.append(
                build_refinement_evidence_record(
                    failed,
                    stage="question_generate",
                    evidence_type="raw_negative",
                    filter_reason="questioner_parse_exception",
                    iteration=args.iteration,
                    extra_sample_fields={"raw_questioner_output": response},
                    extra_signals={"parse_exception": str(exc)},
                )
            )

    print(
        "Question generation parse summary: "
        f"parsed={parsed_count}, parse_failed={parse_failed_count}, "
        f"parse_exceptions={parse_exception_count}, contract_valid={contract_valid_count}, "
        f"total={len(results)}"
    )
    if contract_error_counts:
        print(f"Question generation contract errors: {contract_error_counts.most_common(10)}")
    output_path = f"{STORAGE_PATH}/generated_question/{args.save_name}_{args.suffix}.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    write_json(output_path, results, indent=2, ensure_ascii=False)
    if args.refinement_evidence_output:
        written = append_refinement_evidence(args.refinement_evidence_output, refinement_evidence)
        if written:
            print(f"Wrote {written} questioner refinement evidence records to {args.refinement_evidence_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--num_samples", type=int, default=1250, help="Number of samples to generate")
    parser.add_argument("--suffix", type=str, default="", help="Suffix to add to the output file")
    parser.add_argument("--save_name", type=str, default="", help="")
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=int(os.getenv("SKILL_SP_GENERATE_MAX_TOKENS", "4096")),
        help="Maximum generated tokens per questioner sample.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=float(os.getenv("SKILL_SP_GENERATE_TEMPERATURE", "1.0")),
        help="Sampling temperature for question generation.",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=float(os.getenv("SKILL_SP_GENERATE_TOP_P", "0.95")),
        help="Nucleus sampling probability for question generation.",
    )
    parser.add_argument("--skill_library_path", type=str, default=None, help="Enable skill-guided generation with this library.")
    parser.add_argument("--package_library_path", type=str, default=None, help="Optional Agent-Skill-style package root.")
    parser.add_argument("--iteration", type=int, default=int(os.getenv("SKILL_SP_ITERATION", "0")))
    parser.add_argument("--skill_tau", type=float, default=1.0)
    parser.add_argument(
        "--skill_disclosure_level",
        type=str,
        default=None,
        choices=["name", "summary", "rules", "full", "progressive"],
        help="Override SKILL_SP_SKILL_DISCLOSURE_LEVEL for generated skill prompts.",
    )
    parser.add_argument("--disable_skill_quality_sampling", action="store_true")
    parser.add_argument("--disable_skill_exploration_sampling", action="store_true")
    parser.add_argument("--use_decay_sampling", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--refinement_evidence_output",
        type=str,
        default=os.getenv("SKILL_SP_REFINEMENT_EVIDENCE_OUTPUT", ""),
        help="Optional JSONL path for per-skill refinement evidence.",
    )
    args = parser.parse_args()

    main(args)
