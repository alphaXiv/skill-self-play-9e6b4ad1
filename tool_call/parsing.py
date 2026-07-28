import ast
import json
import re
from typing import Any, Dict, Optional

from .grading import normalize_tool_call


SAMPLE_RE = re.compile(r"<sample>(.*?)</sample>", re.DOTALL)
TAGGED_FIELD_RES = {
    field: re.compile(rf"<{field}>\s*(.*?)\s*</{field}>", re.DOTALL)
    for field in ("system", "user", "answer")
}


def _strip_code_fence(text: str) -> str:
    stripped = str(text or "").strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _loads_object(text: str) -> Any:
    payload = _strip_code_fence(text)
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return ast.literal_eval(payload)


def _extract_json_payload(text: str) -> str:
    matches = SAMPLE_RE.findall(text or "")
    if matches:
        return matches[-1].strip()

    stripped = _strip_code_fence(text)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def _extract_tagged_sample(text: str) -> Optional[Dict[str, object]]:
    matches = list(SAMPLE_RE.finditer(text or ""))
    if not matches:
        return None

    payload = matches[-1].group(1)
    fields = {}
    field_matches = {}
    for field, pattern in TAGGED_FIELD_RES.items():
        matches = list(pattern.finditer(payload))
        if len(matches) != 1 or not matches[0].group(1).strip():
            return None
        field_matches[field] = matches[0]
        fields[field] = matches[0].group(1).strip()

    system_match = field_matches["system"]
    user_match = field_matches["user"]
    answer_match = field_matches["answer"]
    if not (system_match.end() <= user_match.start() and user_match.end() <= answer_match.start()):
        return None
    outside_fields = "".join(
        (
            payload[: system_match.start()],
            payload[system_match.end() : user_match.start()],
            payload[user_match.end() : answer_match.start()],
            payload[answer_match.end() :],
        )
    )
    if outside_fields.strip():
        return None

    try:
        answer = json.loads(str(fields["answer"]))
    except json.JSONDecodeError:
        return None
    answer = normalize_tool_call(answer)
    if answer is None:
        return None

    return {
        "system": str(fields["system"]),
        "user": str(fields["user"]),
        "answer": answer,
    }


def parse_task_sample(text: str) -> Optional[Dict[str, object]]:
    tagged = _extract_tagged_sample(text)
    if tagged is not None:
        return tagged

    try:
        data = _loads_object(_extract_json_payload(text))
    except Exception:
        return None

    if not isinstance(data, dict):
        return None

    system = str(data.get("system") or "").strip()
    user = str(data.get("user") or "").strip()
    answer = normalize_tool_call(data.get("answer"))
    if not system or not user or answer is None:
        return None

    return {"system": system, "user": user, "answer": answer}


def inspect_task_sample_format(text: str) -> Dict[str, float]:
    raw = str(text or "")
    stripped = raw.strip()
    sample_matches = list(SAMPLE_RE.finditer(raw))
    sample_open_count = raw.count("<sample>")
    sample_close_count = raw.count("</sample>")
    envelope = float(
        len(sample_matches) == 1
        and sample_open_count == 1
        and sample_close_count == 1
    )

    if sample_matches:
        match = sample_matches[-1]
        payload = match.group(1)
        clean_output = float(not raw[: match.start()].strip() and not raw[match.end() :].strip())
    else:
        payload = stripped
        clean_output = 0.0

    tagged_values: Dict[str, str] = {}
    for field, pattern in TAGGED_FIELD_RES.items():
        matches = list(pattern.finditer(payload))
        tagged_values[field] = matches[0].group(1).strip() if len(matches) == 1 else ""

    system_section = float(bool(tagged_values["system"]))
    user_section = float(bool(tagged_values["user"]))
    answer_section = float(bool(tagged_values["answer"]))
    answer_json = 0.0
    if tagged_values["answer"]:
        try:
            parsed_answer = json.loads(tagged_values["answer"])
        except json.JSONDecodeError:
            parsed_answer = None
        answer_json = float(normalize_tool_call(parsed_answer) is not None)

    parsed_sample = parse_task_sample(raw)
    if parsed_sample is not None and not all(tagged_values.values()):
        system_section = 1.0
        user_section = 1.0
        answer_section = 1.0
        answer_json = 1.0

    format_progress = min(
        1.0,
        0.15 * envelope
        + 0.20 * system_section
        + 0.20 * user_section
        + 0.15 * answer_section
        + 0.20 * answer_json
        + 0.10 * clean_output,
    )
    return {
        "sample_envelope": envelope,
        "system_section": system_section,
        "user_section": user_section,
        "answer_section": answer_section,
        "answer_json": answer_json,
        "clean_output": clean_output,
        "format_progress": format_progress,
    }


def task_sample_is_valid(text: str) -> bool:
    return parse_task_sample(text) is not None
