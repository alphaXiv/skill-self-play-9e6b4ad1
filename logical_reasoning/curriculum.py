import argparse
import json
import math
import os
import random
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from skill_library.library import normalize_skill_stats, sampling_weights


CURRICULUM_LEVELS = ("easy", "medium", "hard")
CURRICULUM_STAGES = ("easy", "mixed", "benchmark", "full-mix", "full")
CURRICULUM_STAGE_ALIASES = {
    "broad": "full-mix",
    "fullmix": "full-mix",
}
EASY_INITIAL_SKILLS = {"skill_001", "skill_002", "skill_003"}
MEDIUM_INITIAL_SKILLS = {
    "skill_004",
    "skill_005",
    "skill_006",
    "skill_007",
}
HARD_INITIAL_SKILLS = {"skill_008"}
DEFAULT_MIN_GRID_SIZE = 2
DEFAULT_MAX_GRID_SIZE = 6
FULL_MIX_PROFILE_SIZES = tuple(
    (house_count, attribute_count)
    for house_count in range(DEFAULT_MIN_GRID_SIZE, DEFAULT_MAX_GRID_SIZE + 1)
    for attribute_count in range(DEFAULT_MIN_GRID_SIZE, DEFAULT_MAX_GRID_SIZE + 1)
)
FULL_MIX_INITIAL_PROFILE_SIZES = {
    "skill_001": (3, 6),
    "skill_002": (4, 4),
    "skill_003": (4, 5),
    "skill_004": (6, 3),
    "skill_005": (5, 5),
    "skill_006": (5, 6),
    "skill_007": (6, 5),
    "skill_008": (6, 6),
}


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _normalize_curriculum_stage(stage: Optional[str], default: str = "benchmark") -> str:
    stage = str(stage or default).strip().lower().replace("_", "-")
    stage = CURRICULUM_STAGE_ALIASES.get(stage, stage)
    return stage if stage in CURRICULUM_STAGES else default


def logical_curriculum_stage(default: str = "benchmark") -> str:
    return _normalize_curriculum_stage(os.getenv("LOGICAL_SKILL_SP_CURRICULUM_STAGE", default), default)


def curriculum_bounds() -> Dict[str, float]:
    lower = _env_float("LOGICAL_SKILL_SP_CURRICULUM_LOWER_PASS_RATE", 0.25)
    upper = _env_float("LOGICAL_SKILL_SP_CURRICULUM_UPPER_PASS_RATE", 0.75)
    ideal_lower = _env_float("LOGICAL_SKILL_SP_CURRICULUM_IDEAL_LOWER_PASS_RATE", 0.35)
    ideal_upper = _env_float("LOGICAL_SKILL_SP_CURRICULUM_IDEAL_UPPER_PASS_RATE", 0.65)
    if lower < 0.0 or lower > 1.0:
        lower = 0.25
    if upper < 0.0 or upper > 1.0 or upper <= lower:
        upper = 0.75
    if ideal_lower < lower or ideal_lower > upper:
        ideal_lower = 0.35
    if ideal_upper < lower or ideal_upper > upper or ideal_upper <= ideal_lower:
        ideal_upper = 0.65
    return {
        "target": 0.5,
        "lower": lower,
        "upper": upper,
        "ideal_lower": ideal_lower,
        "ideal_upper": ideal_upper,
    }


def _grid_bound(name: str, default: int) -> int:
    return max(2, min(8, _env_int(name, default)))


def grid_profile_sizes() -> List[Tuple[int, int]]:
    min_houses = _grid_bound("LOGICAL_SKILL_SP_MIN_HOUSES", DEFAULT_MIN_GRID_SIZE)
    max_houses = max(min_houses, _grid_bound("LOGICAL_SKILL_SP_MAX_HOUSES", DEFAULT_MAX_GRID_SIZE))
    min_attrs = _grid_bound("LOGICAL_SKILL_SP_MIN_ATTRIBUTES", DEFAULT_MIN_GRID_SIZE)
    max_attrs = max(min_attrs, _grid_bound("LOGICAL_SKILL_SP_MAX_ATTRIBUTES", DEFAULT_MAX_GRID_SIZE))
    sizes = [
        (house_count, attribute_count)
        for house_count in range(min_houses, max_houses + 1)
        for attribute_count in range(min_attrs, max_attrs + 1)
    ]
    sizes.sort(key=lambda item: (item[0] * item[1], max(item), item[0] + item[1], item[0], item[1]))
    return sizes


def _difficulty_for_size(house_count: int, attribute_count: int) -> str:
    area = house_count * attribute_count
    if area <= 9:
        return "easy"
    if area <= 20:
        return "medium"
    return "hard"


def _profile_index_for_size(house_count: int, attribute_count: int) -> int:
    sizes = grid_profile_sizes()
    try:
        return sizes.index((house_count, attribute_count))
    except ValueError:
        return min(
            range(len(sizes)),
            key=lambda index: (
                abs(sizes[index][0] * sizes[index][1] - house_count * attribute_count),
                abs(sizes[index][0] - house_count) + abs(sizes[index][1] - attribute_count),
            ),
        )


def _clamp_profile_index(index: int) -> int:
    sizes = grid_profile_sizes()
    return max(0, min(int(index), len(sizes) - 1))


def _stage_base_profile_index(stage: str) -> int:
    stage = _normalize_curriculum_stage(stage)
    if stage == "easy":
        return _profile_index_for_size(3, 3)
    if stage == "mixed":
        return _profile_index_for_size(4, 3)
    if stage == "full":
        sizes = grid_profile_sizes()
        return len(sizes) - 1
    return _profile_index_for_size(4, 4)


def _profile_record(index: int) -> Dict[str, object]:
    sizes = grid_profile_sizes()
    index = _clamp_profile_index(index)
    house_count, attribute_count = sizes[index]
    difficulty = _difficulty_for_size(house_count, attribute_count)
    return {
        "level": index,
        "max_level": len(sizes) - 1,
        "house_count": house_count,
        "attribute_count": attribute_count,
        "size": f"{house_count}*{attribute_count}",
        "difficulty": difficulty,
    }


def _stored_profile_index(skill: Optional[Mapping[str, object]], *, stage: Optional[str] = None) -> Optional[int]:
    profile = (skill or {}).get("curriculum_profile")
    if not isinstance(profile, Mapping):
        return None
    try:
        return _clamp_profile_index(int(profile.get("level")))
    except (TypeError, ValueError):
        try:
            return _profile_index_for_size(int(profile.get("house_count")), int(profile.get("attribute_count")))
        except (TypeError, ValueError):
            return None


def _initial_skill_family_level(skill_id: str) -> int:
    if skill_id in EASY_INITIAL_SKILLS:
        return 0
    if skill_id in HARD_INITIAL_SKILLS:
        return 2
    if skill_id in MEDIUM_INITIAL_SKILLS:
        return 1
    return 1


def _full_mix_profile_index_for_skill(skill: Optional[Mapping[str, object]]) -> int:
    skill_id = str((skill or {}).get("id") or "")
    size = FULL_MIX_INITIAL_PROFILE_SIZES.get(skill_id)
    if size is None:
        if skill_id:
            size = FULL_MIX_PROFILE_SIZES[sum(ord(char) for char in skill_id) % len(FULL_MIX_PROFILE_SIZES)]
        else:
            size = (5, 5)
    return _profile_index_for_size(*size)


def _sample_full_mix_profile(
    generator: random.Random,
    skill: Optional[Mapping[str, object]],
) -> Optional[Dict[str, object]]:
    if os.getenv("LOGICAL_SKILL_SP_CURRICULUM_SAMPLE_FULL_MIX_PROFILES", "1") == "0":
        return None
    if _stored_profile_index(skill) is not None:
        return None

    available_sizes = [
        size
        for size in grid_profile_sizes()
        if size in set(FULL_MIX_PROFILE_SIZES)
    ]
    if not available_sizes:
        return None
    house_count, attribute_count = generator.choice(available_sizes)
    profile = _profile_record(_profile_index_for_size(house_count, attribute_count))
    return profile_storage_record(profile, reason="sampled_full_mix")


def _default_profile_index_for_skill(skill: Optional[Mapping[str, object]], stage: str) -> int:
    stage = _normalize_curriculum_stage(stage)
    if stage == "full-mix":
        return _full_mix_profile_index_for_skill(skill)
    return _stage_base_profile_index(stage)


def _profile_index_after_stats(level: int, skill: Optional[Mapping[str, object]]) -> int:
    if os.getenv("LOGICAL_SKILL_SP_CURRICULUM_AUTO_ADJUST", "1") == "0":
        return _clamp_profile_index(level)

    stats = normalize_skill_stats((skill or {}).get("stats", {}))
    min_attempts = max(1, _env_int("LOGICAL_SKILL_SP_CURRICULUM_MIN_ATTEMPTS", 8))
    if stats["attempts"] < min_attempts:
        return _clamp_profile_index(level)

    bounds = curriculum_bounds()
    avg_p_hat = float(stats.get("avg_p_hat", 0.0))
    if avg_p_hat > bounds["upper"]:
        level += max(1, _env_int("LOGICAL_SKILL_SP_CURRICULUM_STEP_UP", 1))
    elif avg_p_hat < bounds["lower"]:
        level -= max(1, _env_int("LOGICAL_SKILL_SP_CURRICULUM_STEP_DOWN", 1))
    return _clamp_profile_index(level)


def recommended_profile_index(skill: Optional[Mapping[str, object]], *, stage: Optional[str] = None) -> int:
    stage = _normalize_curriculum_stage(stage or logical_curriculum_stage())
    stored_index = _stored_profile_index(skill, stage=stage)
    if stored_index is not None:
        return _clamp_profile_index(stored_index)
    level = _default_profile_index_for_skill(skill, stage)
    return _profile_index_after_stats(level, skill)


def recommended_profile(skill: Optional[Mapping[str, object]], *, stage: Optional[str] = None) -> Dict[str, object]:
    return _profile_record(recommended_profile_index(skill, stage=stage))


def recommended_curriculum_level(skill: Optional[Mapping[str, object]], *, stage: Optional[str] = None) -> str:
    return str(recommended_profile(skill, stage=stage)["difficulty"])


def profile_storage_record(
    profile: Mapping[str, object],
    *,
    inherited_from: Optional[str] = None,
    reason: str = "",
) -> Dict[str, object]:
    record = {
        "level": int(profile["level"]),
        "house_count": int(profile["house_count"]),
        "attribute_count": int(profile["attribute_count"]),
        "size": str(profile["size"]),
        "difficulty": str(profile["difficulty"]),
    }
    if inherited_from:
        record["inherited_from"] = inherited_from
    if reason:
        record["reason"] = reason
    return record


def adjust_skill_curriculum_profile(
    skill: Dict[str, object],
    *,
    stage: Optional[str] = None,
) -> Optional[Dict[str, object]]:
    if os.getenv("LOGICAL_SKILL_SP_CURRICULUM_AUTO_ADJUST", "1") == "0":
        return None
    stats = normalize_skill_stats(skill.get("stats", {}))
    min_attempts = max(1, _env_int("LOGICAL_SKILL_SP_CURRICULUM_MIN_ATTEMPTS", 8))
    if stats["attempts"] < min_attempts:
        return None
    stage = _normalize_curriculum_stage(stage or logical_curriculum_stage())
    previous_level = _stored_profile_index(skill, stage=stage)
    if previous_level is None:
        previous_level = _default_profile_index_for_skill(skill, stage)
    next_level = _profile_index_after_stats(previous_level, skill)
    if next_level == previous_level:
        return None
    profile = _profile_record(next_level)
    bounds = curriculum_bounds()
    status = "too_easy" if stats["avg_p_hat"] > bounds["upper"] else "too_hard"
    record = profile_storage_record(profile, reason=f"auto_adjust:{status}")
    skill["curriculum_profile"] = record
    return record


def inherited_curriculum_profile_for_new_skill(source_skill: Mapping[str, object]) -> Optional[Dict[str, object]]:
    if not source_skill:
        return None
    source_profile = recommended_profile(source_skill)
    level = int(source_profile["level"])
    profile = _profile_record(level)
    inherited_from = str(source_skill.get("id") or "")
    return profile_storage_record(profile, inherited_from=inherited_from, reason="induction_inherited_source")


def skill_curriculum_summary(skill: Mapping[str, object], *, stage: Optional[str] = None) -> Dict[str, object]:
    stats = normalize_skill_stats(skill.get("stats", {}))
    bounds = curriculum_bounds()
    stage = _normalize_curriculum_stage(stage or logical_curriculum_stage())
    profile = recommended_profile(skill, stage=stage)
    level = str(profile["difficulty"])
    avg_p_hat = float(stats.get("avg_p_hat", 0.0))
    if stats["attempts"] <= 0:
        status = "unobserved"
    elif avg_p_hat < bounds["lower"]:
        status = "too_hard"
    elif avg_p_hat > bounds["upper"]:
        status = "too_easy"
    elif bounds["ideal_lower"] <= avg_p_hat <= bounds["ideal_upper"]:
        status = "ideal"
    else:
        status = "acceptable"
    return {
        "stage": stage,
        "recommended_level": level,
        "recommended_profile_level": profile["level"],
        "recommended_size": profile["size"],
        "recommended_house_count": profile["house_count"],
        "recommended_attribute_count": profile["attribute_count"],
        "target_pass_rate": bounds["target"],
        "ideal_band": [bounds["ideal_lower"], bounds["ideal_upper"]],
        "acceptable_band": [bounds["lower"], bounds["upper"]],
        "status": status,
        "attempts": stats["attempts"],
        "avg_pass_rate": avg_p_hat,
        "too_easy": stats["too_easy"],
        "too_hard": stats["too_hard"],
    }


def _sampling_multiplier(skill: Mapping[str, object], stage: str) -> float:
    stage = _normalize_curriculum_stage(stage)
    if stage in ("full-mix", "full"):
        return 1.0
    family_level = _initial_skill_family_level(str(skill.get("id") or ""))
    if stage == "easy":
        return (3.0, 0.65, 0.2)[family_level]
    return (1.35, 1.0, 0.65)[family_level]


def logical_skill_sampling_weights(
    skills: Sequence[Mapping[str, object]],
    *,
    current_iteration: int,
    tau: float = 1.0,
    use_quality: bool = True,
    use_exploration: bool = True,
    use_decay: bool = False,
    stage: Optional[str] = None,
) -> List[float]:
    stage = _normalize_curriculum_stage(stage or logical_curriculum_stage())
    base_weights = sampling_weights(
        skills,
        current_iteration=current_iteration,
        tau=tau,
        use_quality=use_quality,
        use_exploration=use_exploration,
        use_decay=use_decay,
    )
    return [
        max(0.001, float(weight) * _sampling_multiplier(skill, stage))
        for skill, weight in zip(skills, base_weights)
    ]


def sample_logical_skill(
    skills: Sequence[Dict[str, object]],
    *,
    current_iteration: int,
    tau: float = 1.0,
    rng: Optional[random.Random] = None,
    use_quality: bool = True,
    use_exploration: bool = True,
    use_decay: bool = False,
    stage: Optional[str] = None,
) -> Dict[str, object]:
    if not skills:
        raise ValueError("Cannot sample from an empty logical skill library")
    generator = rng or random
    stage = _normalize_curriculum_stage(stage or logical_curriculum_stage())
    weights = logical_skill_sampling_weights(
        skills,
        current_iteration=current_iteration,
        tau=tau,
        use_quality=use_quality,
        use_exploration=use_exploration,
        use_decay=use_decay,
        stage=stage,
    )
    selected = dict(generator.choices(list(skills), weights=weights, k=1)[0])
    if stage == "full-mix":
        sampled_profile = _sample_full_mix_profile(generator, selected)
        if sampled_profile is not None:
            selected["curriculum_profile"] = sampled_profile
    return selected


def blueprint_profile(skill: Optional[Mapping[str, object]], *, stage: Optional[str] = None) -> Dict[str, object]:
    profile = recommended_profile(skill, stage=stage)
    house_count = int(profile["house_count"])
    attribute_count = int(profile["attribute_count"])
    difficulty = str(profile["difficulty"])
    if difficulty == "easy":
        guidance = "Keep anchors clear and clue chains short."
    elif difficulty == "hard":
        guidance = (
            "Use interacting relations and sparse anchors so the compiler builds a high-size, "
            "well-formed puzzle rather than a direct lookup grid."
        )
    else:
        guidance = "Use several interacting deduction steps without making the puzzle needlessly verbose."
    return {
        **profile,
        "instruction": (
            f"Use exactly {house_count} houses and exactly {attribute_count} attribute columns. "
            f"This is curriculum profile level {profile['level']}/{profile['max_level']} "
            f"for size {profile['size']}. {guidance}"
        ),
    }


def blueprint_template(skill_id: str, profile: Mapping[str, object]) -> str:
    house_count = int(profile["house_count"])
    attribute_count = int(profile["attribute_count"])
    attributes = []
    for attr_index in range(1, attribute_count + 1):
        if attr_index == 1:
            name = '"Name"'
            values = ", ".join(f'"<person_name_{value_index}>"' for value_index in range(1, house_count + 1))
        else:
            name = f'"<common_attribute_{attr_index}>"'
            values = ", ".join(
                f'"<value_{attr_index}{chr(96 + value_index)}>"'
                for value_index in range(1, house_count + 1)
            )
        attributes.append(f'    {{"name": {name}, "values": [{values}]}}')
    return (
        "<blueprint>\n"
        "{\n"
        f'  "skill_id": "{skill_id}",\n'
        '  "task_family": "zebra_grid",\n'
        f'  "house_count": {house_count},\n'
        '  "theme": "<theme>",\n'
        '  "attributes": [\n'
        + ",\n".join(attributes)
        + "\n"
        "  ],\n"
        f'  "difficulty": "{profile["difficulty"]}"\n'
        "}\n"
        "</blueprint>"
    )


def apply_compiler_curriculum(
    compiler_spec: Dict[str, object],
    blueprint: Mapping[str, object],
) -> Dict[str, object]:
    spec = dict(compiler_spec)
    if os.getenv("LOGICAL_SKILL_SP_CURRICULUM_COMPILER_ENABLED", "1") == "0":
        return spec
    difficulty = str(blueprint.get("difficulty") or "medium").strip().lower()
    if difficulty == "easy":
        spec["prune"] = os.getenv("LOGICAL_SKILL_SP_EASY_PRUNE", "0") == "1"
    try:
        house_count = int(blueprint.get("house_count"))
        attribute_count = len(blueprint.get("attributes") or [])
    except (TypeError, ValueError):
        house_count = 0
        attribute_count = 0
    if house_count * attribute_count >= _env_int("LOGICAL_SKILL_SP_HIGH_GRID_PRUNE_AREA", 25):
        spec["prune"] = True
        spec["ensure_relation_diversity"] = True
    return spec


def _iter_dynamic_records(path: str) -> Iterable[Dict[str, object]]:
    if not path or not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                yield item


def records_from_dynamic_stats(path: str) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    for item in _iter_dynamic_records(path) or []:
        skill_id = str(item.get("skill_id") or "").strip()
        if not skill_id:
            continue
        try:
            pass_rate = float(item.get("pass_rate"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(pass_rate):
            continue
        pass_rate = max(0.0, min(1.0, pass_rate))
        records.append(
            {
                "skill_id": skill_id,
                "p_hat": pass_rate,
                "score": pass_rate,
                "consistency": int(pass_rate > 0.0),
            }
        )
    return records


def update_logical_skill_stats_from_dynamic_file(
    path: str,
    *,
    skill_library_path: Optional[str] = None,
    iteration: Optional[int] = None,
) -> Dict[str, Dict[str, int]]:
    from .skills import update_logical_skill_stats_from_records

    records = records_from_dynamic_stats(path)
    if not records:
        return {}
    bounds = curriculum_bounds()
    return update_logical_skill_stats_from_records(
        records,
        path=skill_library_path,
        iteration=iteration,
        min_score=bounds["lower"],
        max_score=bounds["upper"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Update logical skill curriculum statistics.")
    parser.add_argument("--dynamic_stats", required=True)
    parser.add_argument("--skill_library_path", default=None)
    parser.add_argument("--iteration", type=int, default=None)
    args = parser.parse_args()
    summary = update_logical_skill_stats_from_dynamic_file(
        args.dynamic_stats,
        skill_library_path=args.skill_library_path,
        iteration=args.iteration,
    )
    total = sum(item.get("attempts", 0) for item in summary.values())
    print(
        "LOGICAL_DYNAMIC_SKILL_STATS_UPDATED="
        + json.dumps({"groups": total, "skills": summary}, ensure_ascii=False, sort_keys=True)
    )


if __name__ == "__main__":
    main()
