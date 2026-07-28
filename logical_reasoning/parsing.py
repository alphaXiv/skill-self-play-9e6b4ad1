import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple


SAMPLE_RE = re.compile(r"<sample>(.*?)</sample>", re.DOTALL)
BLUEPRINT_RE = re.compile(r"<blueprint>(.*?)</blueprint>", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
HOUSE_RE = re.compile(r"^\s*house\s+(\d+)\s*$", re.IGNORECASE)
TASK_FAMILY = "zebra_grid"
BLUEPRINT_DIFFICULTIES = {"easy", "medium", "hard"}
BLUEPRINT_LABEL_FORBIDDEN = set(",:=<>{}[]")
BLUEPRINT_ALLOWED_FIELDS = {
    "task_family",
    "house_count",
    "theme",
    "attributes",
    "difficulty",
    "skill_id",
}
DEFAULT_MIN_BLUEPRINT_SIZE = 2
DEFAULT_MAX_BLUEPRINT_SIZE = 6


def _strip_code_fence(text: str) -> str:
    stripped = str(text or "").strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) >= 3 and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return stripped


def has_only_thinking_content(text: str) -> bool:
    return not THINK_RE.sub("", str(text or "")).strip()


def _normalize_blueprint_label(value: object, *, max_length: int) -> Optional[str]:
    normalized = " ".join(str(value or "").split())
    if (
        not normalized
        or len(normalized) > max_length
        or any(character in BLUEPRINT_LABEL_FORBIDDEN for character in normalized)
    ):
        return None
    return normalized


def _blueprint_size_bound(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(2, min(8, value))


def _complete_json_objects(text: str) -> List[Dict[str, object]]:
    objects: List[Dict[str, object]] = []
    start = None
    depth = 0
    in_string = False
    escaped = False

    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    value = json.loads(text[start : index + 1])
                except json.JSONDecodeError:
                    start = None
                    continue
                if isinstance(value, dict):
                    objects.append(value)
                start = None
    return objects


def extract_last_json_object(text: str) -> Optional[Dict[str, object]]:
    stripped = _strip_code_fence(text)
    try:
        value = json.loads(stripped)
    except (json.JSONDecodeError, TypeError):
        value = None
    if isinstance(value, dict):
        return value

    objects = _complete_json_objects(stripped)
    return objects[-1] if objects else None


def _canonical_house_key(value: object) -> Optional[Tuple[int, str]]:
    match = HOUSE_RE.match(str(value or ""))
    if not match:
        return None
    index = int(match.group(1))
    if index < 1:
        return None
    return index, f"House {index}"


def _normalize_cell(value: object) -> Optional[str]:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def _normalize_grid(value: object) -> Optional[Dict[str, Dict[str, str]]]:
    if not isinstance(value, dict) or not value:
        return None

    houses: List[Tuple[int, str, Dict[str, str]]] = []
    for raw_house, raw_cells in value.items():
        house = _canonical_house_key(raw_house)
        if house is None or not isinstance(raw_cells, dict) or not raw_cells:
            return None
        cells: Dict[str, str] = {}
        for raw_column, raw_value in raw_cells.items():
            column = str(raw_column or "").strip()
            cell = _normalize_cell(raw_value)
            if not column or column.casefold() == "house" or cell is None:
                return None
            if column in cells:
                return None
            cells[column] = cell
        houses.append((house[0], house[1], cells))

    houses.sort(key=lambda item: item[0])
    if [item[0] for item in houses] != list(range(1, len(houses) + 1)):
        return None
    return {house_key: cells for _, house_key, cells in houses}


def _normalize_table(value: object) -> Optional[Dict[str, Dict[str, str]]]:
    if not isinstance(value, dict):
        return None
    header = value.get("header")
    rows = value.get("rows")
    if not isinstance(header, list) or not isinstance(rows, list) or len(header) < 2 or not rows:
        return None
    columns = [str(column or "").strip() for column in header]
    if columns[0].casefold() != "house" or any(not column for column in columns):
        return None

    grid: Dict[str, Dict[str, str]] = {}
    for row_index, row in enumerate(rows, start=1):
        if not isinstance(row, list) or len(row) != len(columns):
            return None
        cells: Dict[str, str] = {}
        for column, raw_value in zip(columns[1:], row[1:]):
            cell = _normalize_cell(raw_value)
            if cell is None:
                return None
            cells[column] = cell
        grid[f"House {row_index}"] = cells
    return grid


def normalize_solution(value: object) -> Optional[Dict[str, Dict[str, str]]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, dict):
        return None
    if "solution" in value:
        value = value.get("solution")
    return _normalize_table(value) or _normalize_grid(value)


def solution_size(solution: Dict[str, Dict[str, str]]) -> str:
    first_house = next(iter(solution.values()), {})
    return f"{len(solution)}*{len(first_house)}"


def normalize_zebra_sample(value: object) -> Optional[Dict[str, object]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, dict):
        return None

    prompt = str(value.get("prompt") or value.get("user") or value.get("puzzle") or "").strip()
    solution = normalize_solution(value.get("solution") or value.get("answer"))
    if not prompt or solution is None:
        return None

    normalized = dict(value)
    normalized["task_family"] = TASK_FAMILY
    normalized["prompt"] = prompt
    normalized["solution"] = solution
    normalized["size"] = solution_size(solution)
    if "constraints" in value:
        from .csp import normalize_constraints

        constraints = normalize_constraints(value.get("constraints"), solution)
        if constraints is None:
            return None
        normalized["constraints"] = constraints
    if value.get("id") is not None:
        normalized["puzzle_id"] = str(value.get("puzzle_id") or value.get("id"))
    elif value.get("puzzle_id") is not None:
        normalized["puzzle_id"] = str(value.get("puzzle_id"))
    return normalized


def canonical_sample(sample: object) -> Optional[Dict[str, object]]:
    normalized = normalize_zebra_sample(sample)
    if normalized is None:
        return None
    canonical: Dict[str, object] = {
        "task_family": TASK_FAMILY,
        "prompt": normalized["prompt"],
        "solution": normalized["solution"],
        "size": normalized["size"],
    }
    if "constraints" in normalized:
        canonical["constraints"] = normalized["constraints"]
    for key in (
        "puzzle_id",
        "skill_id",
        "skill_name",
        "skill_description",
        "skill_disclosure_level",
    ):
        if normalized.get(key) not in (None, ""):
            canonical[key] = normalized[key]
    return canonical


def serialize_sample(sample: object) -> str:
    canonical = canonical_sample(sample)
    if canonical is None:
        return ""
    return json.dumps(canonical, ensure_ascii=False, sort_keys=True)


def sample_to_record(sample: object) -> Dict[str, object]:
    canonical = canonical_sample(sample)
    if canonical is None:
        raise ValueError(f"Invalid ZebraLogic sample: {sample!r}")
    record = {
        "system": "",
        "user": canonical["prompt"],
        "prompt": canonical["prompt"],
        "answer": serialize_sample(canonical),
        "task_family": TASK_FAMILY,
        "solution": canonical["solution"],
        "size": canonical["size"],
    }
    if "constraints" in canonical:
        record["constraints"] = canonical["constraints"]
    for key in (
        "puzzle_id",
        "skill_id",
        "skill_name",
        "skill_description",
        "skill_disclosure_level",
    ):
        if key in canonical:
            record[key] = canonical[key]
    return record


def parse_zebra_response(text: str) -> Optional[Dict[str, object]]:
    payload = extract_last_json_object(text)
    if payload is None:
        return None
    solution = normalize_solution(payload)
    if solution is None:
        return None
    return {
        "reasoning": str(payload.get("reasoning") or "").strip(),
        "solution": solution,
    }


def parse_zebra_sample(text: str) -> Optional[Dict[str, object]]:
    matches = list(SAMPLE_RE.finditer(text or ""))
    if len(matches) != 1:
        return None
    match = matches[0]
    outside = f"{text[:match.start()]}{text[match.end():]}".strip()
    if not has_only_thinking_content(outside):
        return None
    payload = extract_last_json_object(match.group(1))
    if not isinstance(payload, dict):
        return None
    solution = normalize_solution(payload.get("solution"))
    if solution is None:
        return None
    from .csp import normalize_constraints, render_puzzle_prompt

    constraints = normalize_constraints(payload.get("constraints"), solution)
    if constraints is None:
        return None
    generated = dict(payload)
    generated["prompt"] = render_puzzle_prompt(solution, constraints)
    generated["solution"] = solution
    generated["constraints"] = constraints
    return normalize_zebra_sample(generated)


def normalize_zebra_blueprint(value: object) -> Optional[Dict[str, object]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, dict):
        return None

    task_family = str(value.get("task_family") or TASK_FAMILY).strip()
    if task_family != TASK_FAMILY:
        return None
    try:
        house_count = int(value.get("house_count"))
    except (TypeError, ValueError):
        return None
    min_houses = _blueprint_size_bound("LOGICAL_SKILL_SP_MIN_HOUSES", DEFAULT_MIN_BLUEPRINT_SIZE)
    max_houses = max(min_houses, _blueprint_size_bound("LOGICAL_SKILL_SP_MAX_HOUSES", DEFAULT_MAX_BLUEPRINT_SIZE))
    if not min_houses <= house_count <= max_houses:
        return None

    raw_attributes = value.get("attributes")
    min_attrs = _blueprint_size_bound("LOGICAL_SKILL_SP_MIN_ATTRIBUTES", DEFAULT_MIN_BLUEPRINT_SIZE)
    max_attrs = max(min_attrs, _blueprint_size_bound("LOGICAL_SKILL_SP_MAX_ATTRIBUTES", DEFAULT_MAX_BLUEPRINT_SIZE))
    if not isinstance(raw_attributes, list) or not min_attrs <= len(raw_attributes) <= max_attrs:
        return None
    attributes: List[Dict[str, object]] = []
    seen_names = set()
    for raw_attribute in raw_attributes:
        if not isinstance(raw_attribute, dict) or set(raw_attribute) != {"name", "values"}:
            return None
        name = _normalize_blueprint_label(raw_attribute.get("name"), max_length=32)
        raw_values = raw_attribute.get("values")
        if (
            not name
            or name.casefold() == "house"
            or name.casefold() in seen_names
            or not isinstance(raw_values, list)
            or len(raw_values) != house_count
        ):
            return None
        values = [_normalize_blueprint_label(item, max_length=48) for item in raw_values]
        if any(item is None for item in values) or len({item.casefold() for item in values}) != house_count:
            return None
        seen_names.add(name.casefold())
        attributes.append({"name": name, "values": values})

    difficulty = str(value.get("difficulty") or "medium").strip().casefold()
    if difficulty not in BLUEPRINT_DIFFICULTIES:
        difficulty = "medium"
    theme = " ".join(str(value.get("theme") or "").split())
    if len(theme) > 120:
        return None
    normalized: Dict[str, object] = {
        "task_family": TASK_FAMILY,
        "house_count": house_count,
        "theme": theme,
        "attributes": attributes,
        "difficulty": difficulty,
    }
    if value.get("skill_id") not in (None, ""):
        normalized["skill_id"] = str(value.get("skill_id"))
    return normalized


def parse_zebra_blueprint(text: str) -> Optional[Dict[str, object]]:
    matches = list(BLUEPRINT_RE.finditer(text or ""))
    if len(matches) != 1:
        return None
    match = matches[0]
    outside = f"{text[:match.start()]}{text[match.end():]}".strip()
    if not has_only_thinking_content(outside):
        return None
    payload = extract_last_json_object(match.group(1))
    if (
        not isinstance(payload, dict)
        or set(payload) - BLUEPRINT_ALLOWED_FIELDS
        or payload.get("task_family") != TASK_FAMILY
        or not str(payload.get("skill_id") or "").strip()
        or str(payload.get("difficulty") or "").strip().casefold() not in BLUEPRINT_DIFFICULTIES
    ):
        return None
    normalized = normalize_zebra_blueprint(payload)
    if (
        normalized is None
        or int(normalized["house_count"]) < _blueprint_size_bound("LOGICAL_SKILL_SP_MIN_HOUSES", DEFAULT_MIN_BLUEPRINT_SIZE)
        or len(normalized["attributes"]) < _blueprint_size_bound("LOGICAL_SKILL_SP_MIN_ATTRIBUTES", DEFAULT_MIN_BLUEPRINT_SIZE)
    ):
        return None
    return normalized
