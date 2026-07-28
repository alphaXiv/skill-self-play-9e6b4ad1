import os
from typing import Dict, List

from .parsing import normalize_solution, normalize_zebra_sample


def _invalid_contract(error: str) -> Dict[str, object]:
    return {
        "format_valid": 0.0,
        "schema_valid": 0.0,
        "uniqueness_valid": 0.0,
        "constraints_valid": 0.0,
        "puzzle_unique": 0.0,
        "contract_valid": 0.0,
        "contract_errors": [error],
    }


def validate_solution_contract(value: object) -> Dict[str, object]:
    solution = normalize_solution(value)
    if solution is None:
        return _invalid_contract("invalid_solution_format")

    errors: List[str] = []
    houses = list(solution)
    expected_houses = [f"House {index}" for index in range(1, len(houses) + 1)]
    if houses != expected_houses:
        errors.append("non_contiguous_house_keys")

    first_columns = list(next(iter(solution.values())).keys())
    if len({column.casefold() for column in first_columns}) != len(first_columns):
        errors.append("duplicate_column_names")
    for house, cells in solution.items():
        if list(cells.keys()) != first_columns:
            errors.append(f"column_mismatch:{house}")

    schema_valid = not errors
    uniqueness_errors = []
    if schema_valid:
        for column in first_columns:
            values = [solution[house][column].casefold() for house in houses]
            if len(set(values)) != len(values):
                uniqueness_errors.append(f"duplicate_values:{column}")

    errors.extend(uniqueness_errors)
    uniqueness_valid = not uniqueness_errors
    return {
        "format_valid": 1.0,
        "schema_valid": 1.0 if schema_valid else 0.0,
        "uniqueness_valid": 1.0 if uniqueness_valid else 0.0,
        "contract_valid": 1.0 if not errors else 0.0,
        "contract_errors": errors,
    }


def check_zebra_sample_contract(sample: object) -> Dict[str, object]:
    normalized = normalize_zebra_sample(sample)
    if normalized is None:
        return _invalid_contract("invalid_sample_format")
    result = validate_solution_contract(normalized["solution"])
    result["prompt_valid"] = 1.0
    result["task_family_valid"] = 1.0
    constraints = normalized.get("constraints")
    if constraints is None:
        result["constraints_valid"] = 0.0
        result["puzzle_unique"] = 0.0
        return result

    from .csp import count_solutions, validate_reference_constraints

    constraint_errors = validate_reference_constraints(normalized["solution"], constraints)
    solution_count = 0
    exhausted = False
    if not constraint_errors and float(result.get("contract_valid", 0.0) or 0.0) >= 1.0:
        solution_count, exhausted = count_solutions(
            normalized["solution"],
            constraints,
            node_limit=max(1, int(os.getenv("LOGICAL_SKILL_SP_CSP_NODE_LIMIT", "200000"))),
        )
        if exhausted:
            constraint_errors.append("uniqueness_check_node_limit")
        elif solution_count == 0:
            constraint_errors.append("constraints_unsatisfiable")
        elif solution_count > 1:
            constraint_errors.append("puzzle_not_unique")
    result["constraints_valid"] = 1.0 if not constraint_errors else 0.0
    result["puzzle_unique"] = 1.0 if solution_count == 1 and not exhausted else 0.0
    result["solution_count_capped"] = solution_count
    result["contract_errors"] = list(result.get("contract_errors", [])) + constraint_errors
    result["contract_valid"] = (
        1.0
        if float(result.get("contract_valid", 0.0) or 0.0) >= 1.0 and not constraint_errors
        else 0.0
    )
    return result


def check_questioner_sample_contract(sample: object) -> Dict[str, object]:
    result = check_zebra_sample_contract(sample)
    normalized = normalize_zebra_sample(sample)
    errors = list(result.get("contract_errors", []))
    if normalized is not None:
        solution = normalized["solution"]
        attribute_count = len(next(iter(solution.values()), {}))
        if len(solution) < 2:
            errors.append("questioner_requires_at_least_two_houses")
        if attribute_count < 2:
            errors.append("questioner_requires_at_least_two_attributes")
    result["contract_errors"] = errors
    result["contract_valid"] = (
        1.0
        if float(result.get("contract_valid", 0.0) or 0.0) >= 1.0 and not errors
        else 0.0
    )
    return result
