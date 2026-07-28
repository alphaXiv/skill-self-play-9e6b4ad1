import argparse
import hashlib
import json
import os
import random
import sys
from typing import Dict, List, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.vllm_utils import llm_context_kwargs, trust_remote_code_enabled
from logical_reasoning.compiler import compile_questioner_output
from logical_reasoning.contracts import check_questioner_sample_contract
from logical_reasoning.curriculum import sample_logical_skill
from logical_reasoning.parsing import parse_zebra_sample
from logical_reasoning.prompts import build_questioner_messages
from logical_reasoning.skills import load_logical_skill_library
from skill_library.disclosure import resolve_skill_disclosure_level, skill_disclosure_metadata
from skill_library.library import skill_metadata
from skill_library.package_library import expand_skill_for_disclosure


STORAGE_PATH = os.getenv("STORAGE_PATH")


def _stable_seed(args, namespace: str) -> int:
    payload = f"{args.seed}|{args.save_name}|{args.suffix}|{namespace}"
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8], 16)


def _skill_mode_enabled(args) -> bool:
    return bool(args.skill_library_path) or os.getenv("LOGICAL_SKILL_SP_ENABLED", "0") == "1"


def compile_generated_completion(
    raw: str,
    *,
    skill_mode: bool,
    library_path: str = "",
    package_root: str = "",
    seed: int | None = None,
):
    if skill_mode:
        return compile_questioner_output(
            raw,
            library_path=library_path or None,
            package_root=package_root or None,
            seed=seed,
        )
    sample = parse_zebra_sample(raw)
    contract = check_questioner_sample_contract(sample)
    valid = sample is not None and float(contract.get("contract_valid", 0.0) or 0.0) >= 1.0
    return (sample if valid else None), {
        "logical_generation_mode": "explore_sample" if sample is not None else "invalid",
        "logical_generation_reason": "" if valid else ",".join(contract.get("contract_errors", [])),
        "logical_blueprint_signature": "",
        "logical_repair_applied": False,
        "logical_repair_reason": "",
    }


def _build_prompts(tokenizer, args) -> Tuple[List[str], List[Dict[str, object]]]:
    rng = random.Random(_stable_seed(args, "prompt"))
    skill_mode = _skill_mode_enabled(args)
    skills = (
        load_logical_skill_library(
            args.skill_library_path,
            package_root=args.package_library_path,
        )
        if skill_mode
        else []
    )
    prompts = []
    metadata = []
    for _ in range(args.num_samples):
        if skill_mode:
            skill = sample_logical_skill(
                skills,
                current_iteration=args.iteration,
                tau=args.skill_tau,
                rng=rng,
                use_quality=not args.disable_skill_quality_sampling,
                use_exploration=not args.disable_skill_exploration_sampling,
                use_decay=args.use_decay_sampling,
            )
            disclosure_level = resolve_skill_disclosure_level(
                skill,
                requested_level=args.skill_disclosure_level,
                env_name="LOGICAL_SKILL_SP_SKILL_DISCLOSURE_LEVEL",
            )
            expanded = expand_skill_for_disclosure(
                skill,
                disclosure_level,
                package_root=args.package_library_path,
                library_path=args.skill_library_path,
                package_root_env="LOGICAL_SKILL_SP_PACKAGE_LIBRARY_PATH",
            )
            if "curriculum_profile" in skill and "curriculum_profile" not in expanded:
                expanded["curriculum_profile"] = skill["curriculum_profile"]
            chat = build_questioner_messages(expanded, disclosure_level=disclosure_level)
            metadata.append(
                {
                    **skill_metadata(expanded),
                    **skill_disclosure_metadata(
                        expanded,
                        args.skill_disclosure_level,
                        env_name="LOGICAL_SKILL_SP_SKILL_DISCLOSURE_LEVEL",
                    ),
                }
            )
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
    import vllm
    from transformers import AutoTokenizer

    if not STORAGE_PATH:
        raise RuntimeError("STORAGE_PATH must be set before running logical question generation.")

    trust_remote_code = trust_remote_code_enabled()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = vllm.LLM(
        model=args.model,
        tokenizer=args.model,
        seed=_stable_seed(args, "model"),
        trust_remote_code=trust_remote_code,
        **llm_context_kwargs(require_enable_env=True),
    )
    prompts, metadata = _build_prompts(tokenizer, args)
    skill_mode = _skill_mode_enabled(args)
    sampling_params = vllm.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=1.0,
        top_p=0.95,
        n=1,
        stop_token_ids=[tokenizer.eos_token_id],
    )
    completions = model.generate(prompts, sampling_params=sampling_params)
    results = []
    for index, (completion, prompt_metadata) in enumerate(zip(completions, metadata)):
        raw = completion.outputs[0].text
        sample, generation_metadata = compile_generated_completion(
            raw,
            skill_mode=skill_mode,
            library_path=args.skill_library_path or os.getenv("LOGICAL_SKILL_SP_LIBRARY_PATH", ""),
            package_root=args.package_library_path or "",
            seed=_stable_seed(args, f"compile:{index}"),
        )
        if sample is None:
            results.append(
                {
                    "task_family": "zebra_grid",
                    "prompt": raw,
                    "solution": {},
                    "size": "",
                    "score": -1,
                    **prompt_metadata,
                    **generation_metadata,
                }
            )
        else:
            results.append({"score": 0, **sample, **prompt_metadata, **generation_metadata})

    output_path = f"{STORAGE_PATH}/generated_question/{args.save_name}_{args.suffix}.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=1250)
    parser.add_argument("--suffix", type=str, default="")
    parser.add_argument("--save_name", type=str, required=True)
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=int(os.getenv("LOGICAL_SKILL_SP_GENERATE_MAX_TOKENS", os.getenv("SKILL_SP_GENERATE_MAX_TOKENS", "8192"))),
    )
    parser.add_argument("--skill_library_path", type=str, default=None)
    parser.add_argument("--package_library_path", type=str, default=None)
    parser.add_argument("--iteration", type=int, default=int(os.getenv("SKILL_SP_ITERATION", "0")))
    parser.add_argument("--skill_tau", type=float, default=1.0)
    parser.add_argument(
        "--skill_disclosure_level",
        choices=["name", "summary", "rules", "full", "progressive"],
        default=None,
    )
    parser.add_argument("--disable_skill_quality_sampling", action="store_true")
    parser.add_argument("--disable_skill_exploration_sampling", action="store_true")
    parser.add_argument("--use_decay_sampling", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    main(parser.parse_args())
