import json
import os
import random
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from skill_library.library import (
    _locked_skill_library,
    _write_json_atomic,
    find_duplicate_skill,
    normalize_skill_stats,
    sample_skill,
)
from skill_library.package_library import (
    load_generation_skill_library,
    load_package_library,
    materialize_package_library,
    package_library_available,
    package_root_for_library,
    package_skill_record,
    sync_package_library,
)

from .compiler_resources import (
    document_compiler_resource,
    load_compiler_spec,
    normalize_compiler_spec,
    write_compiler_spec,
)
from .curriculum import (
    adjust_skill_curriculum_profile,
    sample_logical_skill as sample_logical_skill_from_records,
)


DEFAULT_INITIAL_SKILLS = Path(__file__).with_name("initial_skills.json")
INITIAL_PACKAGES_PATH = Path(__file__).resolve().parent / "packages"


def default_logical_skill_library_path(storage_path: Optional[str] = None) -> str:
    base = storage_path or os.getenv("STORAGE_PATH")
    if base:
        return os.path.join(base, "logical_skill_library", "skills.json")
    return str(DEFAULT_INITIAL_SKILLS)


def _initial_skills() -> List[Dict[str, object]]:
    with open(DEFAULT_INITIAL_SKILLS, "r", encoding="utf-8") as f:
        records = json.load(f)
    for record in records:
        record["compiler_spec"] = load_compiler_spec(
            record["id"],
            package_root=str(INITIAL_PACKAGES_PATH),
        )
    return records


def _read_logical_skill_records(library_path: str) -> List[Dict[str, object]]:
    try:
        with open(library_path, "r", encoding="utf-8") as f:
            records = json.load(f)
        if not isinstance(records, list):
            raise ValueError(f"Logical skill library must be a JSON list: {library_path}")
        records = [dict(record) for record in records if isinstance(record, dict)]
    except (OSError, json.JSONDecodeError, ValueError):
        package_root = package_root_for_library(
            library_path,
            env_name="LOGICAL_SKILL_SP_PACKAGE_LIBRARY_PATH",
        )
        if not package_library_available(package_root):
            raise
        records = [
            package_skill_record(skill)
            for skill in load_package_library(package_root, load_level="full")
        ]
        from skill_library.library import _write_json_atomic

        _write_json_atomic(library_path, records)
    package_root = package_root_for_library(
        library_path,
        env_name="LOGICAL_SKILL_SP_PACKAGE_LIBRARY_PATH",
    )
    for record in records:
        embedded_compiler = record.pop("compiler_spec", None)
        try:
            record["compiler_spec"] = load_compiler_spec(
                record.get("id"),
                package_root=package_root,
            )
        except (FileNotFoundError, TypeError, ValueError):
            if isinstance(embedded_compiler, dict):
                try:
                    record["compiler_spec"] = normalize_compiler_spec(embedded_compiler)
                except (TypeError, ValueError):
                    pass
    return records


def _without_compiler_specs(skills: List[Dict[str, object]]) -> List[Dict[str, object]]:
    records = []
    for skill in skills:
        record = dict(skill)
        record.pop("compiler_spec", None)
        records.append(record)
    return records


def _save_logical_skill_library_unlocked(
    skills: List[Dict[str, object]],
    library_path: str,
) -> None:
    compiler_specs = {}
    for skill in skills:
        skill_id = str(skill.get("id") or "").strip()
        if not skill_id:
            raise ValueError("Logical skill record is missing id")
        compiler_spec = skill.get("compiler_spec")
        if not isinstance(compiler_spec, dict):
            raise ValueError(f"Logical skill is missing compiler resource: {skill_id}")
        compiler_specs[skill_id] = normalize_compiler_spec(compiler_spec)

    records = _without_compiler_specs(skills)
    package_root = package_root_for_library(
        library_path,
        env_name="LOGICAL_SKILL_SP_PACKAGE_LIBRARY_PATH",
    )
    # A package becomes discoverable when SKILL.md exists, so persist its
    # compiler first and publish the JSON index only after all package files.
    for skill_id, compiler_spec in compiler_specs.items():
        write_compiler_spec(
            skill_id,
            compiler_spec,
            package_root=package_root,
        )
    materialize_package_library(records, package_root=package_root, overwrite=True)
    for skill_id in compiler_specs:
        document_compiler_resource(skill_id, package_root=package_root)
    _write_json_atomic(library_path, records)


def save_logical_skill_library(
    skills: List[Dict[str, object]],
    library_path: str,
) -> None:
    with _locked_skill_library(library_path):
        _save_logical_skill_library_unlocked(skills, library_path)


def _refresh_initial_skills(library_path: str) -> None:
    records = _read_logical_skill_records(library_path)
    initial_skills = _initial_skills()
    initial_by_id = {str(skill["id"]): skill for skill in initial_skills}
    present_ids = {str(record.get("id") or "") for record in records}
    refresh_existing = os.getenv("LOGICAL_SKILL_SP_REFRESH_INITIAL_SKILLS", "0") == "1"
    changed = False
    if refresh_existing:
        for index, record in enumerate(records):
            replacement = initial_by_id.get(str(record.get("id") or ""))
            if replacement is None or int(record.get("added_iteration", -1)) != 0:
                continue
            refreshed = dict(replacement)
            refreshed["stats"] = normalize_skill_stats(record.get("stats", {}))
            if refreshed != record:
                records[index] = refreshed
                changed = True
    for skill in initial_skills:
        if str(skill["id"]) in present_ids:
            continue
        records.append(dict(skill))
        changed = True
    if changed:
        from skill_library.library import _write_json_atomic

        _write_json_atomic(library_path, _without_compiler_specs(records))


def _sync_missing_initial_package_files(package_root: str) -> None:
    target_root = Path(package_root)
    target_root.mkdir(parents=True, exist_ok=True)
    for source_dir in sorted(INITIAL_PACKAGES_PATH.iterdir()):
        if not source_dir.is_dir() or not (source_dir / "SKILL.md").is_file():
            continue
        target_dir = target_root / source_dir.name
        target_dir.mkdir(parents=True, exist_ok=True)
        for source_file in sorted(source_dir.iterdir()):
            if not source_file.is_file():
                continue
            target_file = target_dir / source_file.name
            if target_file.exists():
                continue
            tmp_file = target_dir / f".{source_file.name}.{os.getpid()}.tmp"
            try:
                shutil.copy2(source_file, tmp_file)
                os.replace(tmp_file, target_file)
            finally:
                try:
                    if tmp_file.exists():
                        tmp_file.unlink()
                except OSError:
                    pass


def ensure_logical_skill_library(path: Optional[str] = None) -> str:
    library_path = path or os.getenv("LOGICAL_SKILL_SP_LIBRARY_PATH") or default_logical_skill_library_path()
    if os.path.abspath(library_path) == os.path.abspath(str(DEFAULT_INITIAL_SKILLS)):
        return library_path

    os.makedirs(os.path.dirname(os.path.abspath(library_path)), exist_ok=True)
    with _locked_skill_library(library_path):
        library_exists = os.path.exists(library_path)
        if library_exists:
            _refresh_initial_skills(library_path)
        else:
            _write_json_atomic(library_path, _without_compiler_specs(_initial_skills()))

        if INITIAL_PACKAGES_PATH.exists():
            package_root = package_root_for_library(
                library_path,
                env_name="LOGICAL_SKILL_SP_PACKAGE_LIBRARY_PATH",
            )
            if (
                not library_exists
                or os.getenv("LOGICAL_SKILL_SP_REFRESH_INITIAL_SKILLS", "0") == "1"
            ):
                sync_package_library(str(INITIAL_PACKAGES_PATH), package_root, preserve_stats=True)
            else:
                _sync_missing_initial_package_files(package_root)
    return library_path


def load_logical_skill_library(
    path: Optional[str] = None,
    *,
    package_root: Optional[str] = None,
    create: bool = True,
) -> List[Dict[str, object]]:
    library_path = path or os.getenv("LOGICAL_SKILL_SP_LIBRARY_PATH") or default_logical_skill_library_path()
    if create:
        library_path = ensure_logical_skill_library(library_path)
    return load_generation_skill_library(
        library_path,
        package_root=package_root,
        package_root_env="LOGICAL_SKILL_SP_PACKAGE_LIBRARY_PATH",
        use_packages_env="LOGICAL_SKILL_SP_USE_PACKAGES",
    )


def load_logical_skill_records(
    path: Optional[str] = None,
    *,
    create: bool = True,
) -> List[Dict[str, object]]:
    library_path = path or os.getenv("LOGICAL_SKILL_SP_LIBRARY_PATH") or default_logical_skill_library_path()
    if create:
        library_path = ensure_logical_skill_library(library_path)
    return _read_logical_skill_records(library_path)


def sample_logical_skill(
    path: Optional[str] = None,
    *,
    current_iteration: int = 0,
    tau: float = 1.0,
    rng: Optional[random.Random] = None,
) -> Dict[str, object]:
    return sample_logical_skill_from_records(
        load_logical_skill_library(path),
        current_iteration=current_iteration,
        tau=tau,
        rng=rng,
        use_quality=os.getenv("SKILL_SP_USE_QUALITY", "1") != "0",
        use_exploration=os.getenv("SKILL_SP_USE_EXPLORATION", "1") != "0",
        use_decay=os.getenv("SKILL_SP_USE_DECAY", "0") == "1",
    )


def append_logical_skill_if_new(
    *,
    name: str,
    description: str,
    reference: str,
    example: str,
    added_iteration: int,
    path: Optional[str] = None,
    threshold: float = 0.33,
    compiler_spec: Optional[Dict[str, object]] = None,
    extra_fields: Optional[Dict[str, object]] = None,
) -> Tuple[bool, Dict[str, object], float]:
    normalized_compiler_spec = normalize_compiler_spec(compiler_spec or {})
    library_path = ensure_logical_skill_library(path)
    with _locked_skill_library(library_path):
        skills = load_logical_skill_records(library_path, create=False)
        duplicate, score = find_duplicate_skill(name, description, skills, threshold=threshold)
        if duplicate is not None:
            return False, dict(duplicate), score

        max_index = 0
        for skill in skills:
            match = re.fullmatch(r"skill_(\d+)", str(skill.get("id") or ""))
            if match:
                max_index = max(max_index, int(match.group(1)))
        skill = {
            "id": f"skill_{max_index + 1:03d}",
            "name": name.strip(),
            "description": description.strip(),
            "reference": reference.strip(),
            "example": example.strip(),
            "added_iteration": int(added_iteration),
            "compiler_spec": normalized_compiler_spec,
            "stats": normalize_skill_stats({}),
        }
        for key, value in (extra_fields or {}).items():
            if key not in skill and value not in ("", None):
                skill[key] = value
        skills.append(skill)
        _save_logical_skill_library_unlocked(skills, library_path)
        return True, skill, score


def update_logical_skill_stats_from_records(
    records: List[Dict[str, object]],
    *,
    path: Optional[str] = None,
    iteration: Optional[int] = None,
    min_score: float = 0.25,
    max_score: float = 0.75,
) -> Dict[str, Dict[str, int]]:
    library_path = ensure_logical_skill_library(path)
    with _locked_skill_library(library_path):
        skills = load_logical_skill_records(library_path, create=False)
        by_id = {str(skill["id"]): skill for skill in skills}
        summary: Dict[str, Dict[str, object]] = {}
        touched_skill_ids = set()
        for record in records:
            skill = by_id.get(str(record.get("skill_id") or ""))
            if skill is None:
                continue
            try:
                p_hat = float(record.get("p_hat", record.get("score", 0.0)))
            except (TypeError, ValueError):
                continue
            consistency = bool(record.get("consistency", False))
            boundary = min_score <= p_hat <= max_score
            stats = normalize_skill_stats(skill.get("stats", {}))
            previous_attempts = stats["attempts"]
            stats["attempts"] = previous_attempts + 1
            stats["avg_p_hat"] = ((stats["avg_p_hat"] * previous_attempts) + p_hat) / stats["attempts"]
            stats["consistent"] += int(consistency)
            stats["boundary"] += int(boundary)
            stats["verified"] += int(consistency and boundary)
            stats["too_easy"] += int(p_hat > max_score)
            stats["too_hard"] += int(p_hat < min_score)
            stats["inconsistent"] += int(not consistency)
            if iteration is not None:
                stats["last_updated_iteration"] = int(iteration)
            skill["stats"] = stats
            touched_skill_ids.add(str(skill["id"]))
            item = summary.setdefault(str(skill["id"]), {"attempts": 0, "verified": 0, "consistent": 0, "boundary": 0})
            item["attempts"] += 1
            item["verified"] += int(consistency and boundary)
            item["consistent"] += int(consistency)
            item["boundary"] += int(boundary)

        for skill_id in sorted(touched_skill_ids):
            profile = adjust_skill_curriculum_profile(by_id[skill_id])
            if profile is not None:
                item = summary.setdefault(skill_id, {"attempts": 0, "verified": 0, "consistent": 0, "boundary": 0})
                item["curriculum_profile_level"] = int(profile["level"])
                item["curriculum_profile_size"] = str(profile["size"])

        _save_logical_skill_library_unlocked(skills, library_path)
        return summary
