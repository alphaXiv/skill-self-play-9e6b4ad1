import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from skill_library.package_library import package_dir_for_skill_id, package_root_for_library

from .csp import SUPPORTED_CONSTRAINT_TYPES


COMPILER_JSON = "compiler.json"
COMPILER_SPEC_VERSION = 1
ALLOWED_SPEC_FIELDS = {
    "version",
    "fixed_limit",
    "preferred_types",
    "seed_steps",
    "prune",
    "ensure_relation_diversity",
    "validation",
    "derived_from",
}
ALLOWED_STEP_FIELDS = {"op", "params"}
ALLOWED_VALIDATION_FIELDS = {"required_types", "minimum_type_counts"}
REQUIRED_STANDALONE_SPEC_FIELDS = {
    "version",
    "fixed_limit",
    "preferred_types",
    "seed_steps",
    "prune",
    "ensure_relation_diversity",
    "validation",
}
COMPILER_PATCH_FIELDS = {
    "fixed_limit",
    "preferred_types",
    "seed_steps",
    "prune",
    "ensure_relation_diversity",
    "validation",
}
MAX_DERIVED_COMPILER_PATCH_FIELDS = 3
ALLOWED_OPERATIONS = {
    "anchored_component",
    "directed_chain",
    "same_house_chain",
    "order_sandwich",
    "adjacency_chain",
    "negative_domain",
    "component_bridge",
}
ALLOWED_BRIDGE_RELATIONS = {"left_of", "directly_left_of", "next_to"}
ALLOWED_ADJACENCY_ASYMMETRIES = {"left_of", "not_house", "fixed"}
_VALID_COMPILER_CACHE: Dict[str, None] = {}
_VALID_COMPILER_CACHE_LIMIT = 256


def compiler_authoring_guide() -> str:
    return (
        "Allowed preferred/required constraint types: fixed, not_house, same_house, "
        "not_same_house, left_of, directly_left_of, next_to.\n"
        "Allowed seed operations and params:\n"
        "- anchored_component: anchors=1..2, component_width=2..4\n"
        "- directed_chain: length=2..4, anchor_end=true|false\n"
        "- same_house_chain: width=2..4\n"
        "- order_sandwich: chain_length=3..4, exclusions=0..2\n"
        "- adjacency_chain: length=2..4, asymmetry=left_of|not_house|fixed\n"
        "- negative_domain: exclusions=1..3, add_not_same=true|false\n"
        "- component_bridge: component_width=2..3, relation=left_of|directly_left_of|next_to\n"
        "validation.required_types must cover the structural relations guaranteed by every seed operation; "
        "minimum_type_counts gives positive integer lower bounds checked on every generated validation puzzle."
    )


def _validation_sizes() -> List[Tuple[int, int]]:
    raw = os.getenv("LOGICAL_SKILL_SP_COMPILER_VALIDATION_SIZES", "3x3,4x4,5x5,6x6")
    sizes: List[Tuple[int, int]] = []
    for item in raw.split(","):
        normalized = item.strip().lower().replace("*", "x")
        if not normalized:
            continue
        try:
            left, right = normalized.split("x", 1)
            house_count = int(left)
            attribute_count = int(right)
        except (TypeError, ValueError):
            continue
        if 2 <= house_count <= 8 and 2 <= attribute_count <= 8 and (house_count, attribute_count) not in sizes:
            sizes.append((house_count, attribute_count))
    return sizes or [(3, 3), (4, 4), (5, 5), (6, 6)]


def logical_package_root(
    library_path: Optional[str] = None,
    package_root: Optional[str] = None,
) -> str:
    if package_root:
        return package_root
    return package_root_for_library(
        library_path,
        env_name="LOGICAL_SKILL_SP_PACKAGE_LIBRARY_PATH",
    )


def compiler_path_for_skill(
    skill_id: object,
    *,
    library_path: Optional[str] = None,
    package_root: Optional[str] = None,
) -> Path:
    root = logical_package_root(library_path, package_root)
    return package_dir_for_skill_id(skill_id, root) / COMPILER_JSON


def _int_param(
    params: Dict[str, object],
    name: str,
    *,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    try:
        value = int(params.get(name, default))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def _bool_param(params: Dict[str, object], name: str, *, default: bool) -> bool:
    value = params.get(name, default)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be boolean")
    return value


def _normalize_step(value: object) -> Dict[str, object]:
    if not isinstance(value, dict) or set(value) - ALLOWED_STEP_FIELDS:
        raise ValueError("Each compiler seed step must contain only op and params")
    operation = str(value.get("op") or "").strip()
    if operation not in ALLOWED_OPERATIONS:
        raise ValueError(f"Unsupported compiler operation: {operation}")
    raw_params = value.get("params", {})
    if not isinstance(raw_params, dict):
        raise ValueError("Compiler operation params must be an object")
    params: Dict[str, object]
    if operation == "anchored_component":
        allowed = {"anchors", "component_width"}
        if set(raw_params) - allowed:
            raise ValueError(f"Unsupported anchored_component params: {sorted(set(raw_params) - allowed)}")
        params = {
            "anchors": _int_param(raw_params, "anchors", default=2, minimum=1, maximum=2),
            "component_width": _int_param(raw_params, "component_width", default=2, minimum=2, maximum=4),
        }
    elif operation == "directed_chain":
        allowed = {"length", "anchor_end"}
        if set(raw_params) - allowed:
            raise ValueError(f"Unsupported directed_chain params: {sorted(set(raw_params) - allowed)}")
        params = {
            "length": _int_param(raw_params, "length", default=3, minimum=2, maximum=4),
            "anchor_end": _bool_param(raw_params, "anchor_end", default=True),
        }
    elif operation == "same_house_chain":
        allowed = {"width"}
        if set(raw_params) - allowed:
            raise ValueError(f"Unsupported same_house_chain params: {sorted(set(raw_params) - allowed)}")
        params = {"width": _int_param(raw_params, "width", default=3, minimum=2, maximum=4)}
    elif operation == "order_sandwich":
        allowed = {"chain_length", "exclusions"}
        if set(raw_params) - allowed:
            raise ValueError(f"Unsupported order_sandwich params: {sorted(set(raw_params) - allowed)}")
        params = {
            "chain_length": _int_param(raw_params, "chain_length", default=3, minimum=3, maximum=4),
            "exclusions": _int_param(raw_params, "exclusions", default=1, minimum=0, maximum=2),
        }
    elif operation == "adjacency_chain":
        allowed = {"length", "asymmetry"}
        if set(raw_params) - allowed:
            raise ValueError(f"Unsupported adjacency_chain params: {sorted(set(raw_params) - allowed)}")
        asymmetry = str(raw_params.get("asymmetry") or "left_of").strip()
        if asymmetry not in ALLOWED_ADJACENCY_ASYMMETRIES:
            raise ValueError(f"Unsupported adjacency asymmetry: {asymmetry}")
        params = {
            "length": _int_param(raw_params, "length", default=3, minimum=2, maximum=4),
            "asymmetry": asymmetry,
        }
    elif operation == "negative_domain":
        allowed = {"exclusions", "add_not_same"}
        if set(raw_params) - allowed:
            raise ValueError(f"Unsupported negative_domain params: {sorted(set(raw_params) - allowed)}")
        params = {
            "exclusions": _int_param(raw_params, "exclusions", default=2, minimum=1, maximum=3),
            "add_not_same": _bool_param(raw_params, "add_not_same", default=True),
        }
    else:
        allowed = {"component_width", "relation"}
        if set(raw_params) - allowed:
            raise ValueError(f"Unsupported component_bridge params: {sorted(set(raw_params) - allowed)}")
        relation = str(raw_params.get("relation") or "directly_left_of").strip()
        if relation not in ALLOWED_BRIDGE_RELATIONS:
            raise ValueError(f"Unsupported component bridge relation: {relation}")
        params = {
            "component_width": _int_param(raw_params, "component_width", default=2, minimum=2, maximum=3),
            "relation": relation,
        }
    return {"op": operation, "params": params}


def _operation_required_types(
    step: Dict[str, object],
    *,
    fixed_limit: int,
) -> List[str]:
    operation = str(step["op"])
    params = dict(step["params"])
    if operation == "anchored_component":
        required = ["same_house"]
        if fixed_limit > 0:
            required.append("fixed")
        return required
    if operation == "directed_chain":
        return ["directly_left_of"]
    if operation == "same_house_chain":
        return ["same_house"]
    if operation == "order_sandwich":
        required = ["left_of"]
        if int(params["exclusions"]) > 0:
            required.append("not_house")
        return required
    if operation == "adjacency_chain":
        asymmetry = str(params["asymmetry"])
        return ["next_to", asymmetry]
    if operation == "negative_domain":
        required = ["not_house"]
        if bool(params["add_not_same"]):
            required.append("not_same_house")
        return required
    return ["same_house", str(params["relation"])]


def _normalize_validation(
    value: object,
    *,
    preferred_types: List[str],
    seed_steps: List[Dict[str, object]],
    fixed_limit: int,
) -> Dict[str, object]:
    if not isinstance(value, dict) or set(value) - ALLOWED_VALIDATION_FIELDS:
        raise ValueError("validation must contain only required_types and minimum_type_counts")
    raw_required = value.get("required_types", [])
    if not isinstance(raw_required, list):
        raise ValueError("validation.required_types must be a list")
    required_types: List[str] = []
    for raw_type in raw_required:
        constraint_type = str(raw_type or "").strip()
        if constraint_type not in SUPPORTED_CONSTRAINT_TYPES:
            raise ValueError(f"Unsupported required constraint type: {constraint_type}")
        if constraint_type not in preferred_types:
            raise ValueError(f"Required constraint type must also be preferred: {constraint_type}")
        if constraint_type not in required_types:
            required_types.append(constraint_type)

    raw_counts = value.get("minimum_type_counts", {})
    if not isinstance(raw_counts, dict):
        raise ValueError("validation.minimum_type_counts must be an object")
    minimum_type_counts: Dict[str, int] = {}
    for raw_type, raw_count in raw_counts.items():
        constraint_type = str(raw_type or "").strip()
        if constraint_type not in SUPPORTED_CONSTRAINT_TYPES:
            raise ValueError(f"Unsupported minimum-count constraint type: {constraint_type}")
        if constraint_type not in required_types:
            raise ValueError(f"minimum_type_counts key must be listed in required_types: {constraint_type}")
        try:
            count = int(raw_count)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Minimum count for {constraint_type} must be an integer") from exc
        if not 1 <= count <= 8:
            raise ValueError(f"Minimum count for {constraint_type} must be between 1 and 8")
        minimum_type_counts[constraint_type] = count

    operation_types = []
    for step in seed_steps:
        for constraint_type in _operation_required_types(step, fixed_limit=fixed_limit):
            if constraint_type not in operation_types:
                operation_types.append(constraint_type)
    missing = [constraint_type for constraint_type in operation_types if constraint_type not in required_types]
    if missing:
        raise ValueError(f"validation.required_types must cover compiler operations: {missing}")
    return {
        "required_types": required_types,
        "minimum_type_counts": minimum_type_counts,
    }


def normalize_compiler_spec(
    value: object,
    *,
    base_spec: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("Compiler spec must be an object")
    if set(value) - ALLOWED_SPEC_FIELDS:
        raise ValueError(f"Unsupported compiler spec fields: {sorted(set(value) - ALLOWED_SPEC_FIELDS)}")
    merged = dict(base_spec or {})
    merged.update(value)
    version = int(merged.get("version", COMPILER_SPEC_VERSION))
    if version != COMPILER_SPEC_VERSION:
        raise ValueError(f"Unsupported compiler spec version: {version}")
    try:
        fixed_limit = int(merged.get("fixed_limit", 2))
    except (TypeError, ValueError) as exc:
        raise ValueError("fixed_limit must be an integer") from exc
    if not 0 <= fixed_limit <= 2:
        raise ValueError("fixed_limit must be between 0 and 2")

    raw_types = merged.get("preferred_types", [])
    if not isinstance(raw_types, list) or not raw_types:
        raise ValueError("preferred_types must be a non-empty list")
    preferred_types: List[str] = []
    for raw_type in raw_types:
        constraint_type = str(raw_type or "").strip()
        if constraint_type not in SUPPORTED_CONSTRAINT_TYPES:
            raise ValueError(f"Unsupported preferred constraint type: {constraint_type}")
        if constraint_type not in preferred_types:
            preferred_types.append(constraint_type)

    raw_steps = merged.get("seed_steps", [])
    if not isinstance(raw_steps, list) or len(raw_steps) > 4:
        raise ValueError("seed_steps must be a list with at most four operations")
    seed_steps = [_normalize_step(step) for step in raw_steps]
    prune = merged.get("prune", True)
    ensure_diversity = merged.get("ensure_relation_diversity", True)
    if not isinstance(prune, bool) or not isinstance(ensure_diversity, bool):
        raise ValueError("prune and ensure_relation_diversity must be boolean")
    validation = _normalize_validation(
        merged.get("validation"),
        preferred_types=preferred_types,
        seed_steps=seed_steps,
        fixed_limit=fixed_limit,
    )

    normalized: Dict[str, object] = {
        "version": COMPILER_SPEC_VERSION,
        "fixed_limit": fixed_limit,
        "preferred_types": preferred_types,
        "seed_steps": seed_steps,
        "prune": prune,
        "ensure_relation_diversity": ensure_diversity,
        "validation": validation,
    }
    if merged.get("derived_from") not in (None, ""):
        normalized["derived_from"] = str(merged["derived_from"])
    return normalized


def compiler_patch_fields(
    base_spec: Dict[str, object],
    candidate_spec: Dict[str, object],
) -> List[str]:
    normalized_base = normalize_compiler_spec(base_spec)
    normalized_candidate = normalize_compiler_spec(candidate_spec)
    return [
        field
        for field in sorted(COMPILER_PATCH_FIELDS)
        if normalized_base.get(field) != normalized_candidate.get(field)
    ]


def compiler_sample_alignment_errors(
    spec: Dict[str, object],
    sample: Dict[str, object],
) -> List[str]:
    normalized = normalize_compiler_spec(spec)
    constraints = sample.get("constraints")
    if not isinstance(constraints, list):
        return ["source_sample_missing_constraints"]
    counts = Counter(
        str(item.get("type") or "")
        for item in constraints
        if isinstance(item, dict)
    )
    validation = dict(normalized["validation"])
    errors = []
    for constraint_type in validation["required_types"]:
        if counts[constraint_type] < 1:
            errors.append(f"source_sample_missing_required_type:{constraint_type}")
    for constraint_type, minimum_count in validation["minimum_type_counts"].items():
        if counts[constraint_type] < int(minimum_count):
            errors.append(
                f"source_sample_minimum_type_count_failed:"
                f"{constraint_type}:{counts[constraint_type]}<{minimum_count}"
            )
    return errors


def load_compiler_spec(
    skill_id: object,
    *,
    library_path: Optional[str] = None,
    package_root: Optional[str] = None,
) -> Dict[str, object]:
    path = compiler_path_for_skill(
        skill_id,
        library_path=library_path,
        package_root=package_root,
    )
    try:
        attempts = max(1, int(os.getenv("SKILL_SP_PACKAGE_READ_ATTEMPTS", "5")))
    except ValueError:
        attempts = 5
    try:
        delay_seconds = max(0.0, float(os.getenv("SKILL_SP_PACKAGE_READ_RETRY_DELAY_SECONDS", "0.1")))
    except ValueError:
        delay_seconds = 0.1

    last_error: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            if not path.is_file():
                raise FileNotFoundError(f"Logical skill compiler resource not found: {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            return normalize_compiler_spec(payload)
        except (OSError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < attempts and delay_seconds > 0:
                time.sleep(delay_seconds * attempt)
    if isinstance(last_error, json.JSONDecodeError):
        raise ValueError(f"Invalid compiler resource JSON: {path}") from last_error
    assert last_error is not None
    raise last_error


def write_compiler_spec(
    skill_id: object,
    spec: Dict[str, object],
    *,
    library_path: Optional[str] = None,
    package_root: Optional[str] = None,
) -> str:
    normalized = normalize_compiler_spec(spec)
    path = compiler_path_for_skill(
        skill_id,
        library_path=library_path,
        package_root=package_root,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(normalized, indent=2, ensure_ascii=False) + "\n"
    if os.getenv("SKILL_SP_JSON_WRITE_MODE", "atomic").strip().lower() == "direct":
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        load_compiler_spec(skill_id, library_path=library_path, package_root=package_root)
        return str(path)

    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
    return str(path)


def document_compiler_resource(
    skill_id: object,
    *,
    library_path: Optional[str] = None,
    package_root: Optional[str] = None,
) -> None:
    compiler_path = compiler_path_for_skill(
        skill_id,
        library_path=library_path,
        package_root=package_root,
    )
    skill_md = compiler_path.parent / "SKILL.md"
    if not skill_md.is_file():
        raise FileNotFoundError(f"Logical skill package metadata not found: {skill_md}")
    text = skill_md.read_text(encoding="utf-8")
    if "`compiler.json`" in text:
        return
    marker = "- `rules.md`:"
    index = text.find(marker)
    if index < 0:
        raise ValueError(f"Logical skill package has no Package Files section: {skill_md}")
    line = "- `compiler.json`: declarative compiler resource interpreted by the fixed logical runtime.\n"
    updated = f"{text[:index]}{line}{text[index:]}"
    tmp_path = skill_md.with_name(f".{skill_md.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(updated, encoding="utf-8")
        os.replace(tmp_path, skill_md)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def validate_compiler_spec(
    value: object,
    *,
    seeds: int = 4,
) -> Tuple[Optional[Dict[str, object]], List[str]]:
    try:
        normalized = normalize_compiler_spec(value)
    except (TypeError, ValueError) as exc:
        return None, [str(exc)]
    validation_payload = dict(normalized)
    validation_payload.pop("derived_from", None)
    cache_key = json.dumps(
        {
            "spec": validation_payload,
            "seeds": max(1, seeds),
            "node_limit": os.getenv("LOGICAL_SKILL_SP_CSP_NODE_LIMIT", ""),
            "sizes": _validation_sizes(),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    if cache_key in _VALID_COMPILER_CACHE:
        return normalized, []

    from .compiler import compile_zebra_blueprint
    from .contracts import check_zebra_sample_contract

    errors = []
    value_sets = {
        "Name": ["Ada", "Ben", "Cora", "Dion", "Eli", "Faye"],
        "Drink": ["Tea", "Coffee", "Juice", "Water", "Milk", "Cocoa"],
        "Project": ["Robot", "Garden", "Mural", "Archive", "Theater", "Orchard"],
        "Day": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"],
        "Color": ["Red", "Blue", "Green", "Yellow", "White", "Purple"],
        "Pet": ["Cat", "Dog", "Bird", "Fish", "Horse", "Rabbit"],
    }
    for house_count, attribute_count in _validation_sizes():
        attributes = [
            {"name": name, "values": values[:house_count]}
            for name, values in list(value_sets.items())[:attribute_count]
        ]
        for seed in range(max(1, seeds)):
            blueprint = {
                "task_family": "zebra_grid",
                "house_count": house_count,
                "theme": "compiler validation",
                "attributes": attributes,
                "difficulty": "medium" if house_count * attribute_count <= 20 else "hard",
            }
            try:
                sample = compile_zebra_blueprint(blueprint, compiler_spec=normalized, seed=seed)
            except Exception as exc:
                errors.append(
                    f"compile_exception:{house_count}x{attribute_count}:seed={seed}:"
                    f"{type(exc).__name__}:{exc}"
                )
                if len(errors) >= 4:
                    return None, errors
                continue
            contract = check_zebra_sample_contract(sample) if sample else {"contract_valid": 0.0}
            if float(contract.get("contract_valid", 0.0) or 0.0) < 1.0:
                errors.append(
                    f"compile_failed:{house_count}x{attribute_count}:seed={seed}:"
                    + ",".join(str(item) for item in contract.get("contract_errors", []))
                )
                if len(errors) >= 4:
                    return None, errors
                continue
            counts = Counter(str(item.get("type") or "") for item in sample["constraints"])
            validation = dict(normalized["validation"])
            for constraint_type in validation["required_types"]:
                if counts[constraint_type] < 1:
                    errors.append(
                        f"missing_required_type:{house_count}x{attribute_count}:"
                        f"seed={seed}:{constraint_type}"
                    )
            for constraint_type, minimum_count in validation["minimum_type_counts"].items():
                if counts[constraint_type] < int(minimum_count):
                    errors.append(
                        f"minimum_type_count_failed:{house_count}x{attribute_count}:"
                        f"seed={seed}:{constraint_type}:{counts[constraint_type]}<{minimum_count}"
                    )
            if len(errors) >= 4:
                return None, errors
    if len(_VALID_COMPILER_CACHE) >= _VALID_COMPILER_CACHE_LIMIT:
        _VALID_COMPILER_CACHE.pop(next(iter(_VALID_COMPILER_CACHE)))
    _VALID_COMPILER_CACHE[cache_key] = None
    return normalized, errors
