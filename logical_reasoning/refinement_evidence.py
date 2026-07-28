import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence


EVIDENCE_VERSION = 1
DEFAULT_MAX_STRING_CHARS = 6000

SAMPLE_KEYS = (
    "task_family",
    "prompt",
    "solution",
    "constraints",
    "size",
    "skill_id",
    "blueprint",
    "compiler_spec_version",
)
SIGNAL_KEYS = (
    "score",
    "score_mean",
    "score_std",
    "cell_accuracy",
    "full_puzzle_rate",
    "parsed_rate",
    "total_samples",
    "sample_scores",
    "sample_cell_accuracies",
    "sample_full_puzzle_scores",
    "majority_solution",
    "majority_count",
    "unique_majority",
    "format_valid",
    "schema_valid",
    "uniqueness_valid",
    "constraints_valid",
    "puzzle_unique",
    "contract_valid",
    "contract_errors",
    "logical_generation_mode",
    "logical_generation_reason",
    "logical_repair_applied",
    "logical_repair_reason",
    "logical_blueprint_signature",
)
METADATA_KEYS = (
    "skill_id",
    "skill_name",
    "skill_description",
    "skill_example",
    "skill_reference",
    "skill_example_notes",
    "skill_added_iteration",
    "skill_source",
    "skill_disclosure_policy",
    "skill_disclosure_level",
    "source_skill_id",
    "source_skill_name",
    "source_skill_description",
    "source_skill_added_iteration",
    "data_source",
)


def _max_string_chars() -> int:
    try:
        return max(
            0,
            int(os.getenv("LOGICAL_SKILL_SP_REFINEMENT_EVIDENCE_MAX_STRING_CHARS", str(DEFAULT_MAX_STRING_CHARS))),
        )
    except ValueError:
        return DEFAULT_MAX_STRING_CHARS


def _jsonable(value: object) -> object:
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except (TypeError, ValueError):
        return str(value)


def _truncate_value(value: object, max_string_chars: int) -> object:
    if isinstance(value, str):
        if max_string_chars > 0 and len(value) > max_string_chars:
            return value[:max_string_chars] + f"...<truncated {len(value) - max_string_chars} chars>"
        return value
    if isinstance(value, list):
        return [_truncate_value(item, max_string_chars) for item in value]
    if isinstance(value, dict):
        return {str(key): _truncate_value(item, max_string_chars) for key, item in value.items()}
    return _jsonable(value)


def _selected(mapping: Mapping[str, object], keys: Sequence[str], *, max_string_chars: int) -> Dict[str, object]:
    output: Dict[str, object] = {}
    for key in keys:
        if key in mapping and mapping[key] not in ("", None):
            output[key] = _truncate_value(mapping[key], max_string_chars)
    return output


def record_key(record: Mapping[str, object]) -> str:
    payload = json.dumps(
        {
            "skill_id": record.get("skill_id"),
            "prompt": record.get("prompt"),
            "constraints": record.get("constraints"),
            "solution": record.get("solution"),
        },
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_logical_refinement_evidence_record(
    record: Mapping[str, object],
    *,
    stage: str,
    evidence_type: str,
    filter_reason: str,
    iteration: Optional[int] = None,
    extra_signals: Optional[Mapping[str, object]] = None,
) -> Optional[Dict[str, object]]:
    skill_id = str(record.get("skill_id") or "").strip()
    if not skill_id:
        return None

    max_string_chars = _max_string_chars()
    sample = _selected(record, SAMPLE_KEYS, max_string_chars=max_string_chars)
    signals = _selected(record, SIGNAL_KEYS, max_string_chars=max_string_chars)
    if extra_signals:
        signals.update(
            {
                key: _truncate_value(value, max_string_chars)
                for key, value in extra_signals.items()
                if value not in ("", None)
            }
        )

    evidence: Dict[str, object] = {
        "evidence_version": EVIDENCE_VERSION,
        "stage": str(stage),
        "evidence_type": str(evidence_type),
        "filter_reason": str(filter_reason),
        "skill_id": skill_id,
        "record_key": record_key(record),
        "sample": sample,
        "signals": signals,
    }
    if iteration is not None:
        evidence["iteration"] = int(iteration)

    metadata = _selected(record, METADATA_KEYS, max_string_chars=max_string_chars)
    if metadata:
        evidence["metadata"] = metadata
        for key in ("skill_name", "skill_description"):
            if key in metadata:
                evidence[key] = metadata[key]
    return evidence


def compact_refinement_evidence_record(record: Mapping[str, object]) -> Optional[Dict[str, object]]:
    if not isinstance(record, Mapping):
        return None
    if isinstance(record.get("sample"), dict) and "record" not in record:
        source = dict(record.get("sample") or {})
        source.update(record.get("metadata") or {})
        for key in METADATA_KEYS:
            if key in record and key not in source:
                source[key] = record[key]
        source["skill_id"] = record.get("skill_id") or source.get("skill_id")
        return build_logical_refinement_evidence_record(
            source,
            stage=str(record.get("stage") or "logical_solver_upload"),
            evidence_type=str(record.get("evidence_type") or ""),
            filter_reason=str(record.get("filter_reason") or ""),
            iteration=record.get("iteration") if isinstance(record.get("iteration"), int) else None,
            extra_signals=record.get("signals") if isinstance(record.get("signals"), Mapping) else None,
        )

    source = record.get("record") if isinstance(record.get("record"), Mapping) else record
    if not isinstance(source, Mapping):
        return None
    return build_logical_refinement_evidence_record(
        source,
        stage=str(record.get("stage") or "logical_solver_upload"),
        evidence_type=str(record.get("evidence_type") or ""),
        filter_reason=str(record.get("filter_reason") or ""),
        iteration=record.get("iteration") if isinstance(record.get("iteration"), int) else None,
        extra_signals=record.get("signals") if isinstance(record.get("signals"), Mapping) else None,
    )


@contextmanager
def _evidence_append_lock(path: str):
    lock_root = os.getenv("SKILL_SP_LOCAL_LOCK_DIR", "").strip()
    if not lock_root:
        lock_root = os.path.join(tempfile.gettempdir(), "skill_skill_sp_refinement_locks")
    os.makedirs(lock_root, exist_ok=True)
    normalized_path = os.path.abspath(os.path.expanduser(path))
    digest = hashlib.sha256(normalized_path.encode("utf-8")).hexdigest()[:16]
    lock_path = os.path.join(lock_root, f"{os.path.basename(normalized_path)}.{digest}.lock")
    lock_file = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()


def append_refinement_evidence(path: str, records: Iterable[Optional[Mapping[str, object]]]) -> int:
    if not path:
        return 0
    items = [compact_refinement_evidence_record(record) for record in records if record]
    items = [item for item in items if item]
    if not items:
        return 0

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in items)
    with _evidence_append_lock(path):
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
    return len(items)


def load_refinement_evidence(paths: Sequence[str] | str) -> List[Dict[str, object]]:
    if isinstance(paths, str):
        paths = [paths]
    records: List[Dict[str, object]] = []
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        if not str(path).endswith(".jsonl"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, list):
                for item in payload:
                    compact = compact_refinement_evidence_record(item) if isinstance(item, dict) else None
                    if compact and compact.get("skill_id"):
                        records.append(compact)
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                compact = compact_refinement_evidence_record(item) if isinstance(item, dict) else None
                if compact and compact.get("skill_id"):
                    records.append(compact)
    return records
