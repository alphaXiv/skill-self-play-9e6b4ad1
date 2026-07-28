import argparse
import json
import os
import random
from typing import Dict, List, Optional, Tuple

from utils.vllm_utils import llm_context_kwargs, trust_remote_code_enabled
from skill_library.library import is_granular_skill, parse_induced_skill_payload

from .compiler_resources import (
    MAX_DERIVED_COMPILER_PATCH_FIELDS,
    REQUIRED_STANDALONE_SPEC_FIELDS,
    compiler_patch_fields,
    compiler_sample_alignment_errors,
    load_compiler_spec,
    normalize_compiler_spec,
    validate_compiler_spec,
)
from .curriculum import inherited_curriculum_profile_for_new_skill, skill_curriculum_summary
from .prompts import build_skill_induction_messages
from .skills import append_logical_skill_if_new, ensure_logical_skill_library, load_logical_skill_records


REQUIRED_REFERENCE_SECTIONS = (
    "Generation trigger:",
    "Construction rule:",
    "Solver procedure:",
    "Difficulty controls:",
    "Validation:",
)


def _load_samples(path: str) -> List[Dict[str, object]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list at {path}")
    samples = []
    for item in data:
        if not isinstance(item, dict) or not item.get("prompt") or not item.get("solution"):
            continue
        sample = dict(item)
        score = float(sample.get("score_mean", sample.get("score", 0.0)) or 0.0)
        sample["induction_signal_score"] = max(0.0, 1.0 - 2.0 * abs(score - 0.5))
        samples.append(sample)
    return samples


def _source_skill(
    record: Dict[str, object],
    *,
    library_path: str,
    skills_by_id: Optional[Dict[str, Dict[str, object]]] = None,
) -> Dict[str, object]:
    mapping = {
        "id": record.get("skill_id"),
        "name": record.get("skill_name"),
        "description": record.get("skill_description"),
        "reference": record.get("skill_reference"),
    }
    source = {key: value for key, value in mapping.items() if value not in (None, "")}
    stored = (skills_by_id or {}).get(str(source.get("id") or ""))
    if stored:
        for key in (
            "name",
            "description",
            "reference",
            "stats",
            "curriculum_profile",
            "added_iteration",
        ):
            if stored.get(key) not in (None, ""):
                source[key] = stored[key]
        source["curriculum"] = skill_curriculum_summary(stored)
    if source.get("id"):
        try:
            source["compiler_spec"] = load_compiler_spec(
                source["id"],
                library_path=library_path,
            )
        except (FileNotFoundError, TypeError, ValueError):
            pass
    return source


def _raw_payload(text: str) -> Dict[str, object]:
    stripped = str(text or "").strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            stripped = "\n".join(lines[1:-1]).strip()
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _proposal_compiler_spec(
    payload: Dict[str, object],
    source_skill: Dict[str, object],
    *,
    sample: Optional[Dict[str, object]] = None,
) -> Tuple[Optional[Dict[str, object]], List[str]]:
    action = str(payload.get("compiler_action") or "").strip().lower()
    source_spec = source_skill.get("compiler_spec")
    if action == "inherit":
        if not isinstance(source_spec, dict):
            return None, ["compiler_inherit_without_source"]
        candidate = dict(source_spec)
        candidate["derived_from"] = str(source_skill.get("id") or "")
    elif action == "update":
        proposal = payload.get("compiler_spec")
        if not isinstance(proposal, dict):
            return None, ["missing_compiler_spec"]
        if "derived_from" in proposal:
            return None, ["derived_from_is_runtime_owned"]
        if not isinstance(source_spec, dict):
            missing = sorted(REQUIRED_STANDALONE_SPEC_FIELDS - set(proposal))
            if missing:
                return None, [f"incomplete_standalone_compiler_spec:{missing}"]
        try:
            candidate = normalize_compiler_spec(
                proposal,
                base_spec=source_spec if isinstance(source_spec, dict) else None,
            )
        except (TypeError, ValueError) as exc:
            return None, [str(exc)]
        if isinstance(source_spec, dict):
            changed_fields = compiler_patch_fields(source_spec, candidate)
            if not changed_fields:
                return None, ["compiler_update_without_changes"]
            if len(changed_fields) > MAX_DERIVED_COMPILER_PATCH_FIELDS:
                return None, [
                    "compiler_patch_too_broad:"
                    f"{changed_fields}:max={MAX_DERIVED_COMPILER_PATCH_FIELDS}"
                ]
        if source_skill.get("id"):
            candidate["derived_from"] = str(source_skill["id"])
    else:
        return None, ["invalid_compiler_action"]
    normalized, errors = validate_compiler_spec(candidate)
    if normalized is None or errors:
        return normalized, errors
    if not isinstance(source_spec, dict) and not normalized["validation"]["required_types"]:
        return None, ["standalone_compiler_requires_structural_assertions"]
    if sample is not None:
        alignment_errors = compiler_sample_alignment_errors(normalized, sample)
        if alignment_errors:
            return None, alignment_errors
    return normalized, []


def main():
    parser = argparse.ArgumentParser(description="Induce reusable ZebraLogic skills from verified samples.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--skill_library_path", default=None)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--min_new_skills", type=int, default=10)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--candidate_batch_size", type=int, default=32)
    parser.add_argument("--max_tokens", type=int, default=int(os.getenv("LOGICAL_SKILL_SP_INDUCTION_MAX_TOKENS", "8192")))
    parser.add_argument("--duplicate_threshold", type=float, default=0.33)
    parser.add_argument("--output_report", default="")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    library_path = ensure_logical_skill_library(args.skill_library_path)
    skills_by_id = {
        str(skill.get("id") or ""): skill
        for skill in load_logical_skill_records(library_path, create=False)
    }
    samples = _load_samples(args.input)
    random.Random(args.seed).shuffle(samples)
    samples.sort(key=lambda item: float(item["induction_signal_score"]), reverse=True)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    if not samples:
        print(f"No verified ZebraLogic samples found in {args.input}; skill library unchanged.")
        return

    import vllm
    from transformers import AutoTokenizer

    trust_remote_code = trust_remote_code_enabled()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trust_remote_code)
    model = vllm.LLM(
        model=args.model,
        tokenizer=args.model,
        gpu_memory_utilization=0.85,
        seed=args.seed,
        trust_remote_code=trust_remote_code,
        **llm_context_kwargs(require_enable_env=True),
    )
    sampling_params = vllm.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=0.4,
        top_p=0.95,
        n=1,
        stop_token_ids=[tokenizer.eos_token_id],
    )
    report = []
    added_count = 0
    attempted = 0
    for start in range(0, len(samples), max(1, args.candidate_batch_size)):
        batch = samples[start : start + max(1, args.candidate_batch_size)]
        source_skills = [
            _source_skill(sample, library_path=library_path, skills_by_id=skills_by_id)
            for sample in batch
        ]
        chats = [
            build_skill_induction_messages(sample, source_skill=source_skill)
            for sample, source_skill in zip(batch, source_skills)
        ]
        prompts = [
            tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, add_special_tokens=True)
            if tokenizer.chat_template
            else "\n".join(f"{message['role']}: {message['content']}" for message in chat)
            for chat in chats
        ]
        responses = model.generate(prompts, sampling_params=sampling_params, use_tqdm=True)
        for sample, source_skill, response in zip(batch, source_skills, responses):
            attempted += 1
            raw = response.outputs[0].text if response.outputs else ""
            parsed = parse_induced_skill_payload(raw)
            raw_payload = _raw_payload(raw)
            record = {"raw": raw, "source_prompt": sample.get("prompt", "")}
            if not parsed or parsed.get("action") == "skip":
                record["status"] = "skip" if parsed else "parse_failed"
                report.append(record)
                continue
            reference = str(parsed.get("reference") or "")
            missing = [section for section in REQUIRED_REFERENCE_SECTIONS if section.casefold() not in reference.casefold()]
            if missing or not is_granular_skill(str(parsed["name"]), str(parsed["description"])):
                record.update({"status": "rejected", "missing_sections": missing})
                report.append(record)
                continue
            compiler_spec, compiler_errors = _proposal_compiler_spec(
                raw_payload,
                source_skill,
                sample=sample,
            )
            if compiler_spec is None:
                record.update({"status": "rejected_compiler", "compiler_errors": compiler_errors})
                report.append(record)
                continue
            added, skill, duplicate_score = append_logical_skill_if_new(
                name=str(parsed["name"]),
                description=str(parsed["description"]),
                reference=reference,
                example=str(parsed.get("example") or sample.get("prompt") or ""),
                added_iteration=args.iteration,
                path=library_path,
                threshold=args.duplicate_threshold,
                compiler_spec=compiler_spec,
                extra_fields={
                    "source": "logical_skill_induction",
                    "induction_reason": parsed.get("reason"),
                    "induction_novelty": parsed.get("novelty"),
                    "example_notes": parsed.get("example_notes"),
                    "generator_hints": parsed.get("generator_hints"),
                    "solver_rules": parsed.get("solver_rules"),
                    "curriculum_profile": inherited_curriculum_profile_for_new_skill(source_skill),
                },
            )
            record.update(
                {
                    "status": "added" if added else "duplicate",
                    "skill_id": skill.get("id"),
                    "duplicate_score": duplicate_score,
                }
            )
            report.append(record)
            added_count += int(added)
            if added_count >= max(0, args.min_new_skills):
                break
        if added_count >= max(0, args.min_new_skills):
            break

    if args.output_report:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_report)), exist_ok=True)
        with open(args.output_report, "w", encoding="utf-8") as f:
            json.dump(
                {"added": added_count, "attempted": attempted, "records": report},
                f,
                indent=2,
                ensure_ascii=False,
            )
    print(f"ZebraLogic skill induction complete: added {added_count}, attempted {attempted}.")


if __name__ == "__main__":
    main()
