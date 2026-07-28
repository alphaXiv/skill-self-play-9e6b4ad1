import argparse
import copy
import json
import os
from collections import defaultdict
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from utils.vllm_utils import trust_remote_code_enabled
from .compiler_resources import (
    MAX_DERIVED_COMPILER_PATCH_FIELDS,
    compiler_patch_fields,
    normalize_compiler_spec,
    validate_compiler_spec,
)
from .refinement_prompts import build_refinement_messages
from .refinement_evidence import load_refinement_evidence
from .skills import (
    ensure_logical_skill_library,
    load_logical_skill_records,
    save_logical_skill_library,
)

DEFAULT_CONTEXT_WINDOW_TOKENS = 262144
DEFAULT_MAX_PROMPT_TOKENS = 65536
DEFAULT_MAX_OUTPUT_TOKENS = 8192


def _extract_json(text: str):
    stripped = str(text or "").strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            stripped = "\n".join(lines[1:-1]).strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def apply_refinement_proposal(
    skill: Dict[str, object],
    proposal: object,
    *,
    allow_compiler_update: bool = True,
) -> Tuple[str, Optional[Dict[str, object]], List[str]]:
    if not isinstance(proposal, dict):
        return "parse_failed", None, []
    action = str(proposal.get("action") or "").strip().lower()
    if action == "keep":
        return "kept", dict(skill), []
    if action != "update":
        return "rejected_action", None, ["invalid_refinement_action"]

    required = ("description", "reference", "generator_hints", "solver_rules")
    missing = [key for key in required if not str(proposal.get(key) or "").strip()]
    if missing:
        return "rejected_incomplete", None, [f"missing_fields:{missing}"]

    current_compiler = skill.get("compiler_spec")
    if not isinstance(current_compiler, dict):
        return "rejected_compiler", None, ["missing_existing_compiler_spec"]
    compiler_action = str(proposal.get("compiler_action") or "keep").strip().lower()
    if compiler_action == "keep":
        candidate_compiler, compiler_errors = validate_compiler_spec(current_compiler)
    elif compiler_action == "update":
        if not allow_compiler_update:
            return "rejected_compiler", None, ["insufficient_repeated_negative_evidence"]
        raw_compiler = proposal.get("compiler_spec")
        if not isinstance(raw_compiler, dict):
            return "rejected_compiler", None, ["missing_compiler_spec"]
        if "derived_from" in raw_compiler:
            return "rejected_compiler", None, ["derived_from_is_runtime_owned"]
        try:
            candidate_compiler = normalize_compiler_spec(
                raw_compiler,
                base_spec=current_compiler,
            )
            changed_fields = compiler_patch_fields(current_compiler, candidate_compiler)
        except (TypeError, ValueError) as exc:
            return "rejected_compiler", None, [str(exc)]
        if not changed_fields:
            return "rejected_compiler", None, ["compiler_update_without_changes"]
        if len(changed_fields) > MAX_DERIVED_COMPILER_PATCH_FIELDS:
            return "rejected_compiler", None, [
                "compiler_patch_too_broad:"
                f"{changed_fields}:max={MAX_DERIVED_COMPILER_PATCH_FIELDS}"
            ]
        candidate_compiler, compiler_errors = validate_compiler_spec(candidate_compiler)
    else:
        return "rejected_compiler", None, ["invalid_compiler_action"]
    if candidate_compiler is None or compiler_errors:
        return "rejected_compiler", None, compiler_errors

    updated = dict(skill)
    for key in required:
        updated[key] = str(proposal[key]).strip()
    updated["compiler_spec"] = candidate_compiler
    return "updated", updated, []


def _apply_chat_template(tokenizer, messages: Sequence[Mapping[str, str]]) -> str:
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            add_special_tokens=True,
        )
    return "\n".join(f"{message['role']}: {message['content']}" for message in messages)


def _prompt_token_count(tokenizer, prompt: str) -> int:
    encoded = tokenizer(prompt, add_special_tokens=False)
    input_ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
    return len(input_ids)


def _fit_refinement_evidence(
    skill: Mapping[str, object],
    evidence: Sequence[Mapping[str, object]],
    tokenizer,
    max_prompt_tokens: int,
) -> Tuple[List[Mapping[str, object]], List[Dict[str, str]], Dict[str, object]]:
    fitted = [copy.deepcopy(record) for record in evidence]
    original_count = len(fitted)
    prompt_tokens = 0
    messages: List[Dict[str, str]] = []
    while True:
        messages = build_refinement_messages(dict(skill), list(fitted))
        prompt = _apply_chat_template(tokenizer, messages)
        prompt_tokens = _prompt_token_count(tokenizer, prompt)
        if max_prompt_tokens <= 0 or prompt_tokens <= max_prompt_tokens:
            break
        if fitted:
            fitted.pop(0)
            continue
        break
    report = {
        "prompt_tokens": prompt_tokens,
        "records_kept": len(fitted),
        "records_dropped": original_count - len(fitted),
        "fits_prompt_limit": max_prompt_tokens <= 0 or prompt_tokens <= max_prompt_tokens,
        "max_prompt_tokens": max_prompt_tokens,
    }
    return fitted, messages, report


def _generate_refinement_outputs(
    chats: Sequence[Sequence[Mapping[str, str]]],
    *,
    tokenizer,
    model,
    sampling_params,
    max_prompt_tokens: int,
) -> List[Dict[str, object]]:
    prompts = [_apply_chat_template(tokenizer, chat) for chat in chats]
    token_counts = [_prompt_token_count(tokenizer, prompt) for prompt in prompts]
    outputs: List[Dict[str, object]] = [
        {
            "parsed": None,
            "raw": "",
            "error": f"prompt_too_long:{count}>{max_prompt_tokens}",
            "prompt_tokens": count,
        }
        if max_prompt_tokens > 0 and count > max_prompt_tokens
        else {"parsed": None, "raw": "", "error": "", "prompt_tokens": count}
        for count in token_counts
    ]
    valid_indices = [index for index, output in enumerate(outputs) if not output["error"]]
    if not valid_indices:
        return outputs

    responses = model.generate(
        [prompts[index] for index in valid_indices],
        sampling_params=sampling_params,
        use_tqdm=True,
    )
    for index, response in zip(valid_indices, responses):
        raw = response.outputs[0].text if response.outputs else ""
        parsed = _extract_json(raw)
        outputs[index].update(
            {
                "parsed": parsed,
                "raw": raw,
                "error": "" if parsed else "json_parse_failed",
            }
        )
    return outputs


def main():
    parser = argparse.ArgumentParser(description="Refine ZebraLogic skill packages from accumulated evidence.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--skill_library_path", default=None)
    parser.add_argument("--max_records_per_skill", type=int, default=24)
    parser.add_argument(
        "--max_prompt_tokens",
        type=int,
        default=int(os.getenv("LOGICAL_SKILL_SP_REFINEMENT_MAX_PROMPT_TOKENS", str(DEFAULT_MAX_PROMPT_TOKENS))),
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=int(os.getenv("LOGICAL_SKILL_SP_REFINEMENT_MAX_TOKENS", str(DEFAULT_MAX_OUTPUT_TOKENS))),
    )
    parser.add_argument(
        "--context_window_tokens",
        type=int,
        default=int(os.getenv("LOGICAL_SKILL_SP_REFINEMENT_CONTEXT_WINDOW_TOKENS", str(DEFAULT_CONTEXT_WINDOW_TOKENS))),
    )
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=int(os.getenv("LOGICAL_SKILL_SP_REFINEMENT_MAX_MODEL_LEN", "0")),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=float(os.getenv("LOGICAL_SKILL_SP_REFINEMENT_TEMPERATURE", "0.2")),
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=float(os.getenv("LOGICAL_SKILL_SP_REFINEMENT_TOP_P", "0.95")),
    )
    parser.add_argument("--output_report", default="")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    library_path = ensure_logical_skill_library(args.skill_library_path)
    skills = load_logical_skill_records(library_path, create=False)
    evidence_payload = load_refinement_evidence(args.evidence)
    by_skill = defaultdict(list)
    for record in evidence_payload:
        if isinstance(record, dict) and record.get("skill_id"):
            by_skill[str(record["skill_id"])].append(record)

    target_skills = [skill for skill in skills if by_skill.get(str(skill.get("id")))]
    if not target_skills:
        print("No ZebraLogic skill-linked refinement evidence found; library unchanged.")
        return

    import vllm
    from transformers import AutoTokenizer

    effective_max_model_len = args.max_model_len
    if effective_max_model_len <= 0 and args.max_prompt_tokens > 0:
        effective_max_model_len = args.max_prompt_tokens + max(0, args.max_tokens)
    if effective_max_model_len > 0 and effective_max_model_len <= max(0, args.max_tokens):
        parser.error("--max_model_len must be greater than --max_tokens.")
    if args.context_window_tokens > 0 and effective_max_model_len > args.context_window_tokens:
        parser.error("--max_model_len exceeds --context_window_tokens.")
    runtime_prompt_limit = args.max_prompt_tokens
    if effective_max_model_len > 0:
        model_prompt_limit = max(0, effective_max_model_len - max(0, args.max_tokens))
        runtime_prompt_limit = (
            min(runtime_prompt_limit, model_prompt_limit)
            if runtime_prompt_limit > 0
            else model_prompt_limit
        )

    trust_remote_code = trust_remote_code_enabled()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trust_remote_code)
    fitted_evidence_by_skill: Dict[str, List[Mapping[str, object]]] = {}
    prompt_fit_by_skill: Dict[str, Dict[str, object]] = {}
    chats = []
    for skill in target_skills:
        skill_id = str(skill["id"])
        fitted_evidence, messages, fit_report = _fit_refinement_evidence(
            skill,
            by_skill[skill_id][-max(1, args.max_records_per_skill) :],
            tokenizer,
            runtime_prompt_limit,
        )
        fitted_evidence_by_skill[skill_id] = fitted_evidence
        prompt_fit_by_skill[skill_id] = fit_report
        chats.append(messages)

    llm_kwargs = {
        "model": args.model,
        "tokenizer": args.model,
        "gpu_memory_utilization": 0.85,
        "seed": args.seed,
        "trust_remote_code": trust_remote_code,
    }
    if effective_max_model_len > 0:
        llm_kwargs["max_model_len"] = effective_max_model_len
    model = vllm.LLM(**llm_kwargs)
    sampling_kwargs = {
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "n": 1,
    }
    if tokenizer.eos_token_id is not None:
        sampling_kwargs["stop_token_ids"] = [tokenizer.eos_token_id]
    sampling_params = vllm.SamplingParams(**sampling_kwargs)
    outputs = _generate_refinement_outputs(
        chats,
        tokenizer=tokenizer,
        model=model,
        sampling_params=sampling_params,
        max_prompt_tokens=runtime_prompt_limit,
    )
    report = []
    changed = False
    by_id = {str(skill["id"]): skill for skill in skills}
    for skill, output in zip(target_skills, outputs):
        raw = str(output.get("raw") or "")
        proposal = output.get("parsed")
        target = by_id[str(skill["id"])]
        skill_evidence = fitted_evidence_by_skill[str(skill["id"])]
        negative_count = sum(
            str(record.get("evidence_type") or "") == "negative_case"
            for record in skill_evidence
        )
        status, updated, proposal_errors = apply_refinement_proposal(
            target,
            proposal,
            allow_compiler_update=len(skill_evidence) >= 3 and negative_count >= 2,
        )
        if status == "updated" and updated is not None:
            target.clear()
            target.update(updated)
            changed = True
        report_item = {
            "skill_id": skill["id"],
            "status": status,
            "raw": raw,
            "prompt_tokens": output.get("prompt_tokens", 0),
            "prompt_fit": prompt_fit_by_skill.get(str(skill["id"]), {}),
        }
        if output.get("error"):
            report_item["generation_error"] = output["error"]
        if proposal_errors:
            report_item["errors"] = proposal_errors
        report.append(report_item)

    if changed:
        save_logical_skill_library(skills, library_path)
    if args.output_report:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_report)), exist_ok=True)
        with open(args.output_report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"ZebraLogic skill refinement complete: updated {sum(item['status'] == 'updated' for item in report)} skills.")


if __name__ == "__main__":
    main()
