import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .parsing import normalize_zebra_sample, sample_to_record
from .prompts import build_solver_prompt


DEFAULT_DATASET = "allenai/ZebraLogicBench"
DEFAULT_PRIVATE_DATASET = "allenai/ZebraLogicBench-private"
DEFAULT_CONFIG = "grid_mode"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL_DATASET = REPO_ROOT / "benchmarks" / "ZebraLogicBench-private" / DEFAULT_CONFIG


def _read_json_records(path: Path) -> Iterable[Dict[str, object]]:
    if path.suffix.lower() == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
        return
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, list):
        yield from payload
    elif isinstance(payload, dict) and isinstance(payload.get("data"), list):
        yield from payload["data"]
    else:
        raise ValueError(f"Unsupported ZebraLogic JSON payload in {path}")


def _load_local(path: str, split: str) -> Iterable[Dict[str, object]]:
    from datasets import DatasetDict, load_from_disk

    source = Path(path)
    if source.is_file():
        yield from _read_json_records(source)
        return
    if (source / "dataset_dict.json").exists() or (source / "state.json").exists():
        dataset = load_from_disk(str(source))
        if isinstance(dataset, DatasetDict):
            dataset = dataset[split]
        yield from dataset
        return
    files = sorted(source.glob(f"{split}*.json*")) or sorted(source.glob("*.json*"))
    if not files:
        raise ValueError(f"No ZebraLogic JSON files or saved dataset found under {source}")
    for file_path in files:
        yield from _read_json_records(file_path)


def _load_source(
    dataset_path: Optional[str],
    *,
    split: str,
    dataset_env: str = "LOGICAL_SKILL_SP_ZEBRA_DATASET",
    default_dataset: str = DEFAULT_DATASET,
) -> Iterable[Dict[str, object]]:
    path = dataset_path
    if path:
        yield from _load_local(path, split)
        return

    from datasets import load_dataset

    dataset_name = os.getenv(dataset_env, default_dataset)
    config = os.getenv("LOGICAL_SKILL_SP_ZEBRA_CONFIG", DEFAULT_CONFIG)
    yield from load_dataset(dataset_name, config, split=split)


def _bundled_dataset_path(split: str) -> Optional[str]:
    if split != "test":
        return None
    if os.getenv("LOGICAL_SKILL_SP_ZEBRA_DATASET") or os.getenv("LOGICAL_SKILL_SP_ZEBRA_CONFIG"):
        return None
    if DEFAULT_LOCAL_DATASET.exists():
        return str(DEFAULT_LOCAL_DATASET)
    return None


def _solution_is_masked(solution: Dict[str, Dict[str, str]]) -> bool:
    values = [value.strip() for cells in solution.values() for value in cells.values()]
    return bool(values) and all(value in {"___", "..."} for value in values)


def normalize_benchmark_item(
    item: Dict[str, object],
    *,
    reference_solution: Optional[object] = None,
    require_answer: bool = True,
) -> Dict[str, object]:
    raw = dict(item)
    raw["prompt"] = str(item.get("puzzle") or item.get("prompt") or "")
    schema_solution = normalize_zebra_sample(raw)
    if schema_solution is None:
        raise ValueError(f"Invalid ZebraLogic benchmark item: {item!r}")

    solution = normalize_zebra_sample(
        {
            "prompt": raw["prompt"],
            "solution": reference_solution if reference_solution is not None else item.get("solution"),
        }
    )
    if solution is None:
        raise ValueError(f"Invalid ZebraLogic reference solution for item {item.get('id')!r}")
    if require_answer and _solution_is_masked(solution["solution"]):
        raise ValueError(
            f"ZebraLogic item {item.get('id')!r} has only a masked public solution. "
            "Provide the private answer dataset."
        )

    raw["solution"] = solution["solution"]
    sample = normalize_zebra_sample(raw)
    if sample is None:
        raise ValueError(f"Invalid ZebraLogic benchmark item: {item!r}")
    sample["puzzle"] = raw["prompt"]
    sample["prompt"] = build_solver_prompt(str(raw["prompt"]), schema_solution["solution"])
    return sample


def load_zebra_samples(
    dataset_path: Optional[str] = None,
    *,
    private_dataset_path: Optional[str] = None,
    split: str = "test",
    require_answers: bool = True,
) -> List[Dict[str, object]]:
    public_path = dataset_path or os.getenv("LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH") or _bundled_dataset_path(split)
    public_items = [dict(item) for item in _load_source(public_path, split=split)]
    public_solutions = {
        str(item.get("id")): normalize_zebra_sample(
            {
                "prompt": str(item.get("puzzle") or item.get("prompt") or ""),
                "solution": item.get("solution"),
            }
        )
        for item in public_items
    }
    masked_ids = {
        item_id
        for item_id, sample in public_solutions.items()
        if sample is not None and _solution_is_masked(sample["solution"])
    }

    private_by_id: Dict[str, object] = {}
    if require_answers and masked_ids:
        private_path = private_dataset_path or os.getenv("LOGICAL_SKILL_SP_ZEBRA_PRIVATE_DATASET_PATH")
        try:
            private_items = _load_source(
                private_path,
                split=split,
                dataset_env="LOGICAL_SKILL_SP_ZEBRA_PRIVATE_DATASET",
                default_dataset=DEFAULT_PRIVATE_DATASET,
            )
            private_by_id = {
                str(item.get("id")): item.get("solution")
                for item in private_items
                if item.get("id") is not None
            }
        except Exception as exc:
            raise RuntimeError(
                "ZebraLogic benchmark scoring requires real answers from "
                f"{DEFAULT_PRIVATE_DATASET}. Accept its Hugging Face access conditions and authenticate, "
                "or set LOGICAL_SKILL_SP_ZEBRA_PRIVATE_DATASET_PATH to a local copy."
            ) from exc

    samples = []
    for item in public_items:
        item_id = str(item.get("id"))
        reference = private_by_id.get(item_id)
        if require_answers and item_id in masked_ids and reference is None:
            raise RuntimeError(f"Missing private ZebraLogic solution for puzzle {item_id}.")
        samples.append(
            normalize_benchmark_item(
                item,
                reference_solution=reference,
                require_answer=require_answers,
            )
        )
    return samples


def load_zebra_records(
    dataset_path: Optional[str] = None,
    *,
    private_dataset_path: Optional[str] = None,
    split: str = "test",
    require_answers: bool = True,
) -> List[Dict[str, object]]:
    return [
        sample_to_record(sample)
        for sample in load_zebra_samples(
            dataset_path,
            private_dataset_path=private_dataset_path,
            split=split,
            require_answers=require_answers,
        )
    ]
