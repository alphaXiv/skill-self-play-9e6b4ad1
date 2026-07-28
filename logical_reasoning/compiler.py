import hashlib
import json
import random
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from .compiler_resources import load_compiler_spec, normalize_compiler_spec
from .contracts import check_zebra_sample_contract, validate_solution_contract
from .csp import count_solutions, render_puzzle_prompt
from .curriculum import apply_compiler_curriculum
from .parsing import (
    SAMPLE_RE,
    TASK_FAMILY,
    extract_last_json_object,
    has_only_thinking_content,
    normalize_solution,
    normalize_zebra_blueprint,
    normalize_zebra_sample,
    parse_zebra_blueprint,
)


Constraint = Dict[str, object]
Solution = Dict[str, Dict[str, str]]


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def blueprint_signature(blueprint: Dict[str, object]) -> str:
    return hashlib.sha256(_canonical_json(blueprint).encode("utf-8")).hexdigest()


def _default_seed(blueprint: Dict[str, object]) -> int:
    return int(blueprint_signature(blueprint)[:16], 16)


def _binary(kind: str, left: Tuple[str, str], right: Tuple[str, str]) -> Constraint:
    return {
        "type": kind,
        "left_attribute": left[0],
        "left_value": left[1],
        "right_attribute": right[0],
        "right_value": right[1],
    }


def _unary(kind: str, entity: Tuple[str, str], house: int) -> Constraint:
    return {
        "type": kind,
        "attribute": entity[0],
        "value": entity[1],
        "house": house,
    }


def _constraint_key(constraint: Constraint) -> str:
    return _canonical_json(constraint)


def _build_solution(blueprint: Dict[str, object], rng: random.Random) -> Solution:
    house_count = int(blueprint["house_count"])
    columns: List[Tuple[str, List[str]]] = []
    for attribute in blueprint["attributes"]:
        values = list(attribute["values"])
        rng.shuffle(values)
        columns.append((str(attribute["name"]), values))
    return {
        f"House {house_index + 1}": {
            column: values[house_index]
            for column, values in columns
        }
        for house_index in range(house_count)
    }


def _entity_positions(solution: Solution) -> Tuple[List[Tuple[str, str]], Dict[Tuple[str, str], int]]:
    entities = []
    positions = {}
    for house_index, cells in enumerate(solution.values(), start=1):
        for attribute, value in cells.items():
            entity = (attribute, value)
            entities.append(entity)
            positions[entity] = house_index
    return entities, positions


def _candidate_pool(solution: Solution) -> Dict[str, List[Constraint]]:
    entities, positions = _entity_positions(solution)
    pool: Dict[str, List[Constraint]] = {
        "fixed": [],
        "not_house": [],
        "same_house": [],
        "not_same_house": [],
        "left_of": [],
        "directly_left_of": [],
        "next_to": [],
    }
    house_count = len(solution)
    for entity in entities:
        position = positions[entity]
        pool["fixed"].append(_unary("fixed", entity, position))
        for house in range(1, house_count + 1):
            if house != position:
                pool["not_house"].append(_unary("not_house", entity, house))

    for left_index, left in enumerate(entities):
        for right in entities[left_index + 1 :]:
            lhs = positions[left]
            rhs = positions[right]
            if left[0] != right[0]:
                if lhs == rhs:
                    pool["same_house"].append(_binary("same_house", left, right))
                else:
                    pool["not_same_house"].append(_binary("not_same_house", left, right))
            if lhs < rhs:
                pool["left_of"].append(_binary("left_of", left, right))
                if lhs + 1 == rhs:
                    pool["directly_left_of"].append(_binary("directly_left_of", left, right))
                    pool["next_to"].append(_binary("next_to", left, right))
            elif rhs < lhs:
                pool["left_of"].append(_binary("left_of", right, left))
                if rhs + 1 == lhs:
                    pool["directly_left_of"].append(_binary("directly_left_of", right, left))
                    pool["next_to"].append(_binary("next_to", right, left))
    return pool


def _preferred_types(
    blueprint: Dict[str, object],
    compiler_spec: Dict[str, object],
) -> List[str]:
    preferred = list(compiler_spec["preferred_types"])
    difficulty = str(blueprint["difficulty"])
    if difficulty == "easy":
        fallback = ["same_house", "directly_left_of", "not_house", "fixed"]
    elif difficulty == "hard":
        fallback = ["left_of", "next_to", "not_same_house", "same_house", "not_house"]
    else:
        fallback = ["same_house", "left_of", "next_to", "not_house", "directly_left_of"]
    for kind in fallback:
        if kind not in preferred:
            preferred.append(kind)
    if "fixed" not in preferred:
        preferred.append("fixed")
    return preferred


def _fixed_constraint_limit(
    compiler_spec: Dict[str, object],
    constraints: Sequence[Constraint],
) -> int:
    configured_limit = int(compiler_spec["fixed_limit"])
    seeded_count = sum(item["type"] == "fixed" for item in constraints)
    return max(seeded_count, configured_limit)


def _ordered_candidates(
    pool: Dict[str, List[Constraint]],
    preferred_types: Sequence[str],
    rng: random.Random,
) -> List[Constraint]:
    shuffled = {}
    for kind in preferred_types:
        candidates = list(pool.get(kind, []))
        rng.shuffle(candidates)
        shuffled[kind] = candidates

    ordered = []
    seen = set()
    max_length = max((len(items) for items in shuffled.values()), default=0)
    for offset in range(max_length):
        for kind in preferred_types:
            candidates = shuffled[kind]
            if offset >= len(candidates):
                continue
            candidate = candidates[offset]
            key = _constraint_key(candidate)
            if key not in seen:
                seen.add(key)
                ordered.append(candidate)
    return ordered


def _pattern_seed_constraints(
    compiler_spec: Dict[str, object],
    solution: Solution,
    rng: random.Random,
) -> List[Constraint]:
    constraints = []
    seen = set()
    houses = list(solution)
    columns = list(next(iter(solution.values())).keys())
    fixed_budget = int(compiler_spec["fixed_limit"])

    def entity(house_index: int, column_index: int) -> Tuple[str, str]:
        column = columns[column_index % len(columns)]
        return column, solution[houses[house_index]][column]

    def add(items: Sequence[Constraint]) -> None:
        for item in items:
            fixed_count = sum(existing["type"] == "fixed" for existing in constraints)
            if item["type"] == "fixed" and fixed_count >= fixed_budget:
                continue
            key = _constraint_key(item)
            if key not in seen:
                seen.add(key)
                constraints.append(item)

    for step in compiler_spec["seed_steps"]:
        operation = str(step["op"])
        params = dict(step["params"])
        if operation == "anchored_component":
            anchor_house = rng.randrange(len(houses))
            other_house = (anchor_house + max(1, len(houses) // 2)) % len(houses)
            width = min(int(params["component_width"]), len(columns))
            items = [
                _binary(
                    "same_house",
                    entity(anchor_house, column_index),
                    entity(anchor_house, column_index + 1),
                )
                for column_index in range(width - 1)
            ]
            items.insert(0, _unary("fixed", entity(anchor_house, 0), anchor_house + 1))
            if int(params["anchors"]) >= 2:
                items.append(_unary("fixed", entity(other_house, width), other_house + 1))
            add(items)
        elif operation == "directed_chain":
            length = min(int(params["length"]), len(houses))
            start = rng.randrange(max(1, len(houses) - length + 1))
            chain = [entity(start + offset, 0) for offset in range(length)]
            items = [
                _binary("directly_left_of", chain[index], chain[index + 1])
                for index in range(len(chain) - 1)
            ]
            if bool(params["anchor_end"]):
                items.append(_unary("fixed", chain[-1], start + length))
            add(items)
        elif operation == "same_house_chain":
            house_index = rng.randrange(len(houses))
            width = min(int(params["width"]), len(columns))
            add(
                [
                    _binary(
                        "same_house",
                        entity(house_index, column_index),
                        entity(house_index, column_index + 1),
                    )
                    for column_index in range(width - 1)
                ]
            )
        elif operation == "order_sandwich":
            chain_length = min(int(params["chain_length"]), len(houses))
            chain_houses = [round(index * (len(houses) - 1) / (chain_length - 1)) for index in range(chain_length)]
            chain = [entity(house_index, 0) for house_index in chain_houses]
            items = [
                _binary("left_of", chain[index], chain[index + 1])
                for index in range(len(chain) - 1)
            ]
            middle_house = chain_houses[len(chain_houses) // 2]
            target = entity(middle_house, 0)
            false_houses = [house for house in range(1, len(houses) + 1) if house != middle_house + 1]
            rng.shuffle(false_houses)
            items.extend(
                _unary("not_house", target, house)
                for house in false_houses[: int(params["exclusions"])]
            )
            add(items)
        elif operation == "adjacency_chain":
            length = min(int(params["length"]), len(houses))
            start = rng.randrange(max(1, len(houses) - length + 1))
            chain = [entity(start + offset, 0) for offset in range(length)]
            items = [
                _binary("next_to", chain[index], chain[index + 1])
                for index in range(len(chain) - 1)
            ]
            asymmetry = str(params["asymmetry"])
            if asymmetry == "left_of":
                items.append(_binary("left_of", chain[0], chain[1]))
            elif asymmetry == "not_house":
                forbidden_house = len(houses) if start != len(houses) - 1 else 1
                items.append(_unary("not_house", chain[0], forbidden_house))
            else:
                items.append(_unary("fixed", chain[0], start + 1))
            add(items)
        elif operation == "negative_domain":
            house_index = rng.randrange(len(houses))
            target = entity(house_index, 0)
            exclusions = [
                _unary("not_house", target, candidate_house)
                for candidate_house in range(1, len(houses) + 1)
                if candidate_house != house_index + 1
            ]
            rng.shuffle(exclusions)
            other_house = (house_index + 1) % len(houses)
            items = exclusions[: min(int(params["exclusions"]), len(exclusions))]
            if bool(params["add_not_same"]):
                items.append(_binary("not_same_house", target, entity(other_house, 1)))
            add(items)
        elif operation == "component_bridge":
            left_house = rng.randrange(len(houses) - 1)
            right_house = left_house + 1
            width = min(int(params["component_width"]), len(columns) - 1)
            left_component = [
                _binary("same_house", entity(left_house, index), entity(left_house, index + 1))
                for index in range(width - 1)
            ]
            right_component = [
                _binary("same_house", entity(right_house, index), entity(right_house, index + 1))
                for index in range(1, width)
            ]
            add(
                left_component
                + right_component
                + [
                    _binary(
                        str(params["relation"]),
                        entity(left_house, width - 1),
                        entity(right_house, width),
                    )
                ]
            )
    return constraints


def _fallback_constraints(solution: Solution) -> List[Constraint]:
    houses = list(solution)
    columns = list(next(iter(solution.values())).keys())
    pivot = columns[0]
    constraints = []
    for left_house, right_house in zip(houses, houses[1:]):
        constraints.append(
            _binary(
                "directly_left_of",
                (pivot, solution[left_house][pivot]),
                (pivot, solution[right_house][pivot]),
            )
        )
    for house in houses:
        for column in columns[1:]:
            constraints.append(
                _binary(
                    "same_house",
                    (pivot, solution[house][pivot]),
                    (column, solution[house][column]),
                )
            )
    return constraints


def _is_unique(solution: Solution, constraints: List[Constraint]) -> bool:
    count, exhausted = count_solutions(solution, constraints)
    return count == 1 and not exhausted


def _prune_constraints(
    solution: Solution,
    constraints: List[Constraint],
    rng: random.Random,
    protected_keys: Optional[set] = None,
) -> List[Constraint]:
    pruned = list(constraints)
    protected_keys = protected_keys or set()
    changed = True
    while changed:
        changed = False
        indices = list(range(len(pruned)))
        rng.shuffle(indices)
        for index in indices:
            if _constraint_key(pruned[index]) in protected_keys:
                continue
            candidate = pruned[:index] + pruned[index + 1 :]
            if candidate and _is_unique(solution, candidate):
                pruned = candidate
                changed = True
                break
    return pruned


def _ensure_relation_diversity(
    solution: Solution,
    constraints: List[Constraint],
    pool: Dict[str, List[Constraint]],
    preferred_types: Sequence[str],
    rng: random.Random,
) -> List[Constraint]:
    present = Counter(str(item["type"]) for item in constraints)
    if len(present) >= 2:
        return constraints
    for kind in preferred_types:
        if kind in present:
            continue
        candidates = list(pool.get(kind, []))
        rng.shuffle(candidates)
        if candidates:
            return constraints + [candidates[0]]
    return constraints


def compile_zebra_blueprint(
    blueprint: object,
    *,
    compiler_spec: object,
    seed: Optional[int] = None,
) -> Optional[Dict[str, object]]:
    normalized = normalize_zebra_blueprint(blueprint)
    if normalized is None:
        return None
    try:
        normalized_spec = normalize_compiler_spec(compiler_spec)
    except (TypeError, ValueError):
        return None
    normalized_spec = apply_compiler_curriculum(normalized_spec, normalized)
    rng = random.Random(_default_seed(normalized) if seed is None else seed)
    solution = _build_solution(normalized, rng)
    if float(validate_solution_contract(solution).get("contract_valid", 0.0) or 0.0) < 1.0:
        return None

    pool = _candidate_pool(solution)
    preferred_types = _preferred_types(normalized, normalized_spec)
    constraints = _pattern_seed_constraints(normalized_spec, solution, rng)
    protected_keys = {_constraint_key(item) for item in constraints}
    seen = set(protected_keys)
    fixed_limit = _fixed_constraint_limit(normalized_spec, constraints)
    for candidate in _ordered_candidates(pool, preferred_types, rng):
        if _constraint_key(candidate) in seen:
            continue
        fixed_count = sum(item["type"] == "fixed" for item in constraints)
        if candidate["type"] == "fixed" and fixed_count >= fixed_limit:
            continue
        constraints.append(candidate)
        seen.add(_constraint_key(candidate))
        if _is_unique(solution, constraints):
            break
    if not _is_unique(solution, constraints):
        for candidate in _fallback_constraints(solution):
            if _constraint_key(candidate) not in seen:
                constraints.append(candidate)
                seen.add(_constraint_key(candidate))
            if _is_unique(solution, constraints):
                break
    if not _is_unique(solution, constraints):
        return None

    if bool(normalized_spec["prune"]):
        constraints = _prune_constraints(solution, constraints, rng, protected_keys)
    if bool(normalized_spec["ensure_relation_diversity"]):
        constraints = _ensure_relation_diversity(solution, constraints, pool, preferred_types, rng)
    sample: Dict[str, object] = {
        "task_family": TASK_FAMILY,
        "prompt": render_puzzle_prompt(solution, constraints),
        "solution": solution,
        "constraints": constraints,
        "blueprint": normalized,
        "compiler_spec_version": normalized_spec["version"],
    }
    if normalized.get("skill_id"):
        sample["skill_id"] = normalized["skill_id"]
    sample = normalize_zebra_sample(sample)
    if sample is None:
        return None
    contract = check_zebra_sample_contract(sample)
    if float(contract.get("contract_valid", 0.0) or 0.0) < 1.0:
        return None
    return sample


def _legacy_blueprint(text: str) -> Optional[Dict[str, object]]:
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
    solution = normalize_solution(payload.get("solution") or payload.get("answer"))
    if solution is None:
        return None
    columns = list(next(iter(solution.values())).keys())
    blueprint = {
        "task_family": TASK_FAMILY,
        "house_count": len(solution),
        "theme": "legacy questioner output",
        "attributes": [
            {
                "name": column,
                "values": [cells[column] for cells in solution.values()],
            }
            for column in columns
        ],
        "difficulty": "medium",
    }
    if payload.get("skill_id") not in (None, ""):
        blueprint["skill_id"] = str(payload.get("skill_id"))
    return normalize_zebra_blueprint(blueprint)


def compile_questioner_output(
    text: str,
    *,
    library_path: Optional[str] = None,
    package_root: Optional[str] = None,
    seed: Optional[int] = None,
) -> Tuple[Optional[Dict[str, object]], Dict[str, object]]:
    blueprint = parse_zebra_blueprint(text)
    mode = "blueprint"
    if blueprint is None:
        blueprint = _legacy_blueprint(text)
        mode = "legacy_sample" if blueprint is not None else "invalid"
    if blueprint is None:
        return None, {
            "logical_generation_mode": mode,
            "logical_generation_reason": "invalid_blueprint",
            "logical_blueprint_signature": "",
            "logical_repair_applied": False,
            "logical_repair_reason": "",
        }

    skill_id = str(blueprint.get("skill_id") or "").strip()
    try:
        compiler_spec = load_compiler_spec(
            skill_id,
            library_path=library_path,
            package_root=package_root,
        )
    except (FileNotFoundError, TypeError, ValueError) as exc:
        return None, {
            "logical_generation_mode": mode,
            "logical_generation_reason": f"invalid_skill_compiler:{exc}",
            "logical_blueprint_signature": blueprint_signature(blueprint),
            "logical_repair_applied": False,
            "logical_repair_reason": "",
        }
    sample = compile_zebra_blueprint(blueprint, compiler_spec=compiler_spec, seed=seed)
    return sample, {
        "logical_generation_mode": mode,
        "logical_generation_reason": "" if sample is not None else "blueprint_compile_failed",
        "logical_blueprint_signature": blueprint_signature(blueprint),
        "logical_repair_applied": False,
        "logical_repair_reason": "",
    }
