from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple


Entity = Tuple[str, str]
SUPPORTED_CONSTRAINT_TYPES = {
    "fixed",
    "not_house",
    "same_house",
    "not_same_house",
    "left_of",
    "directly_left_of",
    "next_to",
}


def _text(value: object) -> str:
    return " ".join(str(value or "").split()).casefold()


def _schema_maps(solution: Dict[str, Dict[str, str]]):
    columns: Dict[str, str] = {}
    values: Dict[str, Dict[str, str]] = {}
    for cells in solution.values():
        for column, value in cells.items():
            columns.setdefault(_text(column), column)
            values.setdefault(_text(column), {})[_text(value)] = value
    return columns, values


def _normalize_entity(
    constraint: Dict[str, object],
    prefix: str,
    columns: Dict[str, str],
    values: Dict[str, Dict[str, str]],
) -> Optional[Tuple[str, str]]:
    column_key = _text(constraint.get(f"{prefix}attribute"))
    value_key = _text(constraint.get(f"{prefix}value"))
    column = columns.get(column_key)
    value = values.get(column_key, {}).get(value_key)
    if column is None or value is None:
        return None
    return column, value


def normalize_constraints(
    value: object,
    solution: Dict[str, Dict[str, str]],
) -> Optional[List[Dict[str, object]]]:
    if not isinstance(value, list) or not value:
        return None
    columns, values = _schema_maps(solution)
    house_count = len(solution)
    normalized = []
    for raw in value:
        if not isinstance(raw, dict):
            return None
        constraint_type = _text(raw.get("type")).replace(" ", "_")
        item: Dict[str, object] = {"type": constraint_type}
        if constraint_type in {"fixed", "not_house"}:
            entity = _normalize_entity(raw, "", columns, values)
            try:
                house = int(raw.get("house"))
            except (TypeError, ValueError):
                return None
            if entity is None or not 1 <= house <= house_count:
                return None
            item.update({"attribute": entity[0], "value": entity[1], "house": house})
        elif constraint_type in SUPPORTED_CONSTRAINT_TYPES:
            left = _normalize_entity(raw, "left_", columns, values)
            right = _normalize_entity(raw, "right_", columns, values)
            if left is None or right is None or left == right:
                return None
            item.update(
                {
                    "left_attribute": left[0],
                    "left_value": left[1],
                    "right_attribute": right[0],
                    "right_value": right[1],
                }
            )
        else:
            return None
        normalized.append(item)
    return normalized


def _entity_position(solution: Dict[str, Dict[str, str]]) -> Dict[Entity, int]:
    positions = {}
    for house_index, cells in enumerate(solution.values(), start=1):
        for column, value in cells.items():
            positions[(column, value)] = house_index
    return positions


def constraint_satisfied(constraint: Dict[str, object], positions: Dict[Entity, int]) -> bool:
    kind = str(constraint["type"])
    if kind in {"fixed", "not_house"}:
        entity = (str(constraint["attribute"]), str(constraint["value"]))
        position = positions[entity]
        expected = int(constraint["house"])
        return position == expected if kind == "fixed" else position != expected

    left = (str(constraint["left_attribute"]), str(constraint["left_value"]))
    right = (str(constraint["right_attribute"]), str(constraint["right_value"]))
    lhs = positions[left]
    rhs = positions[right]
    if kind == "same_house":
        return lhs == rhs
    if kind == "not_same_house":
        return lhs != rhs
    if kind == "left_of":
        return lhs < rhs
    if kind == "directly_left_of":
        return lhs + 1 == rhs
    if kind == "next_to":
        return abs(lhs - rhs) == 1
    return False


def validate_reference_constraints(
    solution: Dict[str, Dict[str, str]],
    constraints: List[Dict[str, object]],
) -> List[str]:
    positions = _entity_position(solution)
    return [
        f"reference_violates_constraint:{index}"
        for index, constraint in enumerate(constraints)
        if not constraint_satisfied(constraint, positions)
    ]


def _binary_relation(kind: str, lhs: int, rhs: int) -> bool:
    if kind == "same_house":
        return lhs == rhs
    if kind == "not_same_house":
        return lhs != rhs
    if kind == "left_of":
        return lhs < rhs
    if kind == "directly_left_of":
        return lhs + 1 == rhs
    if kind == "next_to":
        return abs(lhs - rhs) == 1
    return False


def count_solutions(
    solution: Dict[str, Dict[str, str]],
    constraints: List[Dict[str, object]],
    *,
    limit: int = 2,
    node_limit: int = 200_000,
) -> Tuple[int, bool]:
    houses = list(range(1, len(solution) + 1))
    entities: List[Entity] = []
    attribute_entities: Dict[str, List[Entity]] = defaultdict(list)
    for cells in solution.values():
        for attribute, value in cells.items():
            entity = (attribute, value)
            if entity not in attribute_entities[attribute]:
                entities.append(entity)
                attribute_entities[attribute].append(entity)

    domains: Dict[Entity, Set[int]] = {entity: set(houses) for entity in entities}
    relations: Dict[Entity, List[Tuple[str, Entity, bool]]] = defaultdict(list)
    for constraint in constraints:
        kind = str(constraint["type"])
        if kind in {"fixed", "not_house"}:
            entity = (str(constraint["attribute"]), str(constraint["value"]))
            house = int(constraint["house"])
            if kind == "fixed":
                domains[entity] = {house}
            else:
                domains[entity].discard(house)
            continue
        left = (str(constraint["left_attribute"]), str(constraint["left_value"]))
        right = (str(constraint["right_attribute"]), str(constraint["right_value"]))
        relations[left].append((kind, right, False))
        relations[right].append((kind, left, True))

    if any(not domain for domain in domains.values()):
        return 0, False

    assigned: Dict[Entity, int] = {}
    used_by_attribute: Dict[str, Set[int]] = defaultdict(set)
    solution_count = 0
    nodes = 0
    exhausted = False

    def relation_ok(kind: str, value: int, other_value: int, reverse: bool) -> bool:
        return _binary_relation(kind, other_value, value) if reverse else _binary_relation(kind, value, other_value)

    def viable_values(entity: Entity) -> List[int]:
        values = []
        for value in sorted(domains[entity] - used_by_attribute[entity[0]]):
            valid = True
            for kind, other, reverse in relations.get(entity, []):
                if other in assigned:
                    if not relation_ok(kind, value, assigned[other], reverse):
                        valid = False
                        break
                else:
                    other_values = domains[other] - used_by_attribute[other[0]]
                    if other[0] == entity[0]:
                        other_values = other_values - {value}
                    if not any(relation_ok(kind, value, candidate, reverse) for candidate in other_values):
                        valid = False
                        break
            if valid:
                values.append(value)
        return values

    def search() -> None:
        nonlocal solution_count, nodes, exhausted
        if solution_count >= limit or exhausted:
            return
        nodes += 1
        if nodes > node_limit:
            exhausted = True
            return
        if len(assigned) == len(entities):
            solution_count += 1
            return

        candidates = []
        for entity in entities:
            if entity in assigned:
                continue
            values = viable_values(entity)
            if not values:
                return
            candidates.append((len(values), -len(relations.get(entity, [])), entity, values))
        _, _, entity, values = min(candidates, key=lambda item: (item[0], item[1], item[2]))
        for value in values:
            assigned[entity] = value
            used_by_attribute[entity[0]].add(value)
            search()
            used_by_attribute[entity[0]].remove(value)
            del assigned[entity]
            if solution_count >= limit or exhausted:
                return

    search()
    return solution_count, exhausted


def render_puzzle_prompt(
    solution: Dict[str, Dict[str, str]],
    constraints: List[Dict[str, object]],
) -> str:
    house_count = len(solution)
    columns = list(next(iter(solution.values())).keys())
    lines = [
        f"There are {house_count} houses, numbered 1 to {house_count} from left to right.",
        "Each house uses exactly one value from every attribute, and every listed value is used exactly once.",
        "",
        "Attributes:",
    ]
    for column in columns:
        values = sorted((cells[column] for cells in solution.values()), key=str.casefold)
        lines.append(f"- {column}: " + ", ".join(values))
    lines.extend(["", "Clues:"])
    for index, constraint in enumerate(constraints, start=1):
        kind = str(constraint["type"])
        if kind in {"fixed", "not_house"}:
            entity = f"{constraint['attribute']}={constraint['value']}"
            clue = (
                f"{entity} is in House {constraint['house']}."
                if kind == "fixed"
                else f"{entity} is not in House {constraint['house']}."
            )
        else:
            left = f"{constraint['left_attribute']}={constraint['left_value']}"
            right = f"{constraint['right_attribute']}={constraint['right_value']}"
            relation = {
                "same_house": "is in the same house as",
                "not_same_house": "is not in the same house as",
                "left_of": "is somewhere to the left of",
                "directly_left_of": "is directly to the left of",
                "next_to": "is next to",
            }[kind]
            clue = f"{left} {relation} {right}."
        lines.append(f"{index}. {clue}")
    return "\n".join(lines)
