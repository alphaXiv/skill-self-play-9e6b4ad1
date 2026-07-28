import argparse
import json
import os
import shutil
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

Record = Dict[str, object]


def _build_dataset(records: Sequence[Record]):
    from datasets import Dataset

    if records:
        return Dataset.from_list(list(records))
    return Dataset.from_dict({"system": [], "user": [], "answer": [], "score": []})


def _load_json_records(path: str) -> List[Record]:
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list at {path}")
    return [record for record in records if isinstance(record, dict)]


def _record_key(record: Record) -> str:
    system = str(record.get("system") or "").strip()
    user = str(record.get("user") or record.get("question") or record.get("problem") or "").strip()
    return f"{system}\n\n{user}".strip()


def _load_removed_problem_keys(path: str) -> set[str]:
    removed = set()
    if not path or not os.path.exists(path):
        return removed
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = str(item.get("problem_key") or "").strip() or _record_key(item)
            if key:
                removed.add(key)
            raw_user = str(item.get("user") or item.get("problem") or item.get("question") or "").strip()
            if raw_user:
                removed.add(raw_user)
    return removed


def _to_float(value: object) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _signal_score(record: Record, signal_key: str = "") -> float:
    if signal_key:
        value = _to_float(record.get(signal_key))
    else:
        value = _to_float(record.get("p_hat", record.get("score")))
    if value is None:
        return -1.0
    return max(0.0, 1.0 - 2.0 * abs(value - 0.5))


def _prepare_records(
    records: Iterable[Record],
    source: str,
    removed_problem_keys: set[str],
    signal_key: str = "",
) -> List[Record]:
    prepared = []
    seen = set()
    for record in records:
        key = _record_key(record)
        if key and key in removed_problem_keys:
            continue
        if key and key in seen:
            continue
        seen.add(key)

        item = dict(record)
        item["data_source"] = source
        item["signal_score"] = _signal_score(item, signal_key=signal_key)
        prepared.append(item)

    prepared.sort(key=lambda item: (-float(item.get("signal_score", -1.0)), _record_key(item)))
    return prepared


def _target_counts(target_size: int, skill_ratio: float, explore_ratio: float) -> Tuple[int, int]:
    if target_size <= 0:
        return 0, 0
    ratio_sum = skill_ratio + explore_ratio
    if ratio_sum <= 0:
        raise ValueError("skill_ratio + explore_ratio must be positive")
    skill_target = int(round(target_size * skill_ratio / ratio_sum))
    skill_target = max(0, min(target_size, skill_target))
    return skill_target, target_size - skill_target


def _add_unique(records: Sequence[Record], output: List[Record], seen: set[str], limit: int) -> None:
    for record in records:
        if len(output) >= limit:
            return
        key = _record_key(record)
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        output.append(record)


def _select_records(
    skill_records: Sequence[Record],
    explore_records: Sequence[Record],
    target_size: int,
    skill_ratio: float,
    explore_ratio: float,
) -> Tuple[List[Record], List[Record]]:
    if target_size <= 0:
        selected_skill: List[Record] = []
        selected_explore: List[Record] = []
        seen = set()
        _add_unique(skill_records, selected_skill, seen, len(skill_records))
        _add_unique(explore_records, selected_explore, seen, len(explore_records))
        return selected_skill, selected_explore

    skill_target, explore_target = _target_counts(target_size, skill_ratio, explore_ratio)
    selected_skill: List[Record] = []
    selected_explore: List[Record] = []
    seen = set()

    _add_unique(skill_records, selected_skill, seen, skill_target)
    _add_unique(explore_records, selected_explore, seen, explore_target)

    selected_count = len(selected_skill) + len(selected_explore)
    if selected_count >= target_size:
        return selected_skill, selected_explore

    remaining = []
    selected_keys = {_record_key(record) for record in selected_skill + selected_explore if _record_key(record)}
    for record in list(skill_records) + list(explore_records):
        key = _record_key(record)
        if key and key in selected_keys:
            continue
        remaining.append(record)
    remaining.sort(key=lambda item: (-float(item.get("signal_score", -1.0)), _record_key(item)))

    for record in remaining:
        if len(selected_skill) + len(selected_explore) >= target_size:
            break
        key = _record_key(record)
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        if record.get("data_source") == "skill":
            selected_skill.append(record)
        else:
            selected_explore.append(record)

    return selected_skill, selected_explore


def _interleave(skill_records: Sequence[Record], explore_records: Sequence[Record]) -> List[Record]:
    skill_records = list(skill_records)
    explore_records = list(explore_records)
    total_skill = len(skill_records)
    total_explore = len(explore_records)
    if total_skill == 0:
        return explore_records
    if total_explore == 0:
        return skill_records

    output = []
    skill_index = 0
    explore_index = 0
    total = total_skill + total_explore

    while skill_index < total_skill or explore_index < total_explore:
        if skill_index >= total_skill:
            output.append(explore_records[explore_index])
            explore_index += 1
            continue
        if explore_index >= total_explore:
            output.append(skill_records[skill_index])
            skill_index += 1
            continue

        expected_skill_after_next = (len(output) + 1) * total_skill / total
        if skill_index < expected_skill_after_next:
            output.append(skill_records[skill_index])
            skill_index += 1
        else:
            output.append(explore_records[explore_index])
            explore_index += 1

    return output


def _rate(count: int, total: int) -> float:
    return float(count) / float(total) if total else 0.0


def _write_json(records: Sequence[Record], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(list(records), f, indent=2, ensure_ascii=False)
        f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a high-signal mixed skill/explore solver pool.")
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--skill_pool", type=str, required=True)
    parser.add_argument("--explore_pool", type=str, required=True)
    parser.add_argument("--output_pool", type=str, required=True)
    parser.add_argument("--filtered_output", type=str, default="")
    parser.add_argument("--removed_problem_output", type=str, default="")
    parser.add_argument("--target_size", type=int, default=0)
    parser.add_argument("--skill_ratio", type=float, default=0.5)
    parser.add_argument("--explore_ratio", type=float, default=0.5)
    parser.add_argument(
        "--signal_key",
        type=str,
        default="",
        help="Optional record field used to rank medium-difficulty samples. Defaults to p_hat, then score.",
    )
    args = parser.parse_args()

    storage_path = os.getenv("STORAGE_PATH")
    if not storage_path:
        raise RuntimeError("STORAGE_PATH must be set before building the mixed solver pool.")
    if args.skill_ratio < 0 or args.explore_ratio < 0 or args.skill_ratio + args.explore_ratio <= 0:
        raise ValueError("--skill_ratio and --explore_ratio must be non-negative and sum to a positive value.")

    removed_problem_keys = _load_removed_problem_keys(args.removed_problem_output)
    skill_records = _prepare_records(
        _load_json_records(args.skill_pool),
        "skill",
        removed_problem_keys,
        signal_key=args.signal_key,
    )
    explore_records = _prepare_records(
        _load_json_records(args.explore_pool),
        "explore",
        removed_problem_keys,
        signal_key=args.signal_key,
    )
    selected_skill, selected_explore = _select_records(
        skill_records,
        explore_records,
        target_size=args.target_size,
        skill_ratio=args.skill_ratio,
        explore_ratio=args.explore_ratio,
    )
    mixed_records = _interleave(selected_skill, selected_explore)

    if args.target_size > 0 and len(mixed_records) > args.target_size:
        mixed_records = mixed_records[: args.target_size]

    if not mixed_records:
        raise RuntimeError(
            "No mixed solver training samples are available. "
            "Check skill/explore pool paths and filtering thresholds."
        )

    _write_json(mixed_records, args.output_pool)
    if args.filtered_output:
        _write_json(mixed_records, args.filtered_output)

    from datasets import DatasetDict

    local_dataset_path = os.path.join(storage_path, "datasets", args.dataset_name)
    os.makedirs(os.path.dirname(local_dataset_path), exist_ok=True)
    dataset = DatasetDict({"train": _build_dataset(mixed_records)})
    if os.path.exists(local_dataset_path):
        shutil.rmtree(local_dataset_path)
    dataset.save_to_disk(local_dataset_path)

    skill_count = sum(1 for record in mixed_records if record.get("data_source") == "skill")
    explore_count = sum(1 for record in mixed_records if record.get("data_source") == "explore")
    signal_values = [float(record.get("signal_score", -1.0)) for record in mixed_records]
    print(f"MIXED_SAMPLE_COUNT={len(mixed_records)}")
    print(f"MIXED_SKILL_SAMPLE_COUNT={skill_count}")
    print(f"MIXED_EXPLORE_SAMPLE_COUNT={explore_count}")
    print(f"MIXED_SKILL_SAMPLE_RATE={_rate(skill_count, len(mixed_records))}")
    print(f"MIXED_EXPLORE_SAMPLE_RATE={_rate(explore_count, len(mixed_records))}")
    print(f"MIXED_SIGNAL_SCORE_MEAN={sum(signal_values) / len(signal_values):.6f}")
    print(f"MIXED_REMOVED_PROBLEM_TOTAL={len(removed_problem_keys)}")
    if args.target_size > 0:
        target_skill_count, target_explore_count = _target_counts(
            args.target_size,
            args.skill_ratio,
            args.explore_ratio,
        )
        print(f"MIXED_TARGET_SKILL_SAMPLE_COUNT={target_skill_count}")
        print(f"MIXED_TARGET_EXPLORE_SAMPLE_COUNT={target_explore_count}")
        print(f"MIXED_SKILL_TARGET_DEFICIT={max(0, target_skill_count - skill_count)}")
        print(f"MIXED_EXPLORE_TARGET_DEFICIT={max(0, target_explore_count - explore_count)}")
        if skill_count != target_skill_count or explore_count != target_explore_count:
            print(
                "Warning: mixed solver pool source ratio differs from requested ratio: "
                f"skill {skill_count}/{target_skill_count}, explore {explore_count}/{target_explore_count}. "
                "One source had insufficient accepted records and the other source backfilled the target size.",
                file=sys.stderr,
            )
    if args.target_size > 0 and len(mixed_records) < args.target_size:
        print(
            f"Warning: only built {len(mixed_records)}/{args.target_size} mixed samples; "
            "one or both source pools may need more accepted data.",
            file=sys.stderr,
        )
    print(f"Saving mixed solver pool to {args.output_pool}")
    print(f"Saving mixed local dataset to {local_dataset_path}")


if __name__ == "__main__":
    main()
