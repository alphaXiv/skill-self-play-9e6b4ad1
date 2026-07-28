import glob
import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tool_call.contracts import check_task_sample_contract


def load_list(path: str) -> list[dict[str, Any]]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []


def classify(path: str) -> str:
    name = os.path.basename(path)
    if "_skill_supplement_" in name:
        return "skill"
    if "_explore_supplement_" in name:
        return "explore"
    return "other"


def summarize_generation(root: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pattern = os.path.join(root, "generated_question", "*_supplement_*_[0-7].json")
    for path in glob.glob(pattern):
        if path.endswith("_results.json"):
            continue
        grouped[classify(path)].extend(load_list(path))

    output: dict[str, Any] = {}
    for stream, rows in sorted(grouped.items()):
        parsed = [row for row in rows if float(row.get("score", -1)) >= 0]
        contracts = [check_task_sample_contract(row) for row in parsed]
        valid = [row for row in contracts if float(row["contract_valid"]) >= 1]
        output[stream] = {
            "proposed": len(rows),
            "structurally_parsed": len(parsed),
            "structural_yield": len(parsed) / len(rows) if rows else None,
            "contract_valid": len(valid),
            "contract_yield": len(valid) / len(rows) if rows else None,
            "contract_yield_given_parse": len(valid) / len(parsed) if parsed else None,
            "contract_errors": dict(
                Counter(error for result in contracts for error in result.get("contract_errors", []))
            ),
        }
    return output


def summarize_probes(root: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pattern = os.path.join(root, "generated_question", "*_supplement_*_[0-7]_results.json")
    for path in glob.glob(pattern):
        grouped[classify(path)].extend(load_list(path))

    output: dict[str, Any] = {}
    for stream, rows in sorted(grouped.items()):
        p_hats = [float(row["p_hat"]) for row in rows if row.get("p_hat") is not None]
        frontier = [value for value in p_hats if 0.25 <= value <= 0.75]
        consistent = [row for row in rows if bool(row.get("consistency"))]
        unique = [row for row in rows if bool(row.get("unique_majority"))]
        output[stream] = {
            "evaluated": len(rows),
            "mean_solver_success": statistics.fmean(p_hats) if p_hats else None,
            "frontier_count": len(frontier),
            "frontier_yield": len(frontier) / len(rows) if rows else None,
            "consistent_count": len(consistent),
            "consistent_yield": len(consistent) / len(rows) if rows else None,
            "unique_majority_count": len(unique),
            "unique_majority_yield": len(unique) / len(rows) if rows else None,
        }
    return output


def summarize_pools(root: str) -> dict[str, Any]:
    paths = {
        "skill": os.path.join(root, "generated_question", "skill_solver_skill_pool.json"),
        "explore": os.path.join(root, "generated_question", "skill_solver_explore_pool.json"),
        "mixed": os.path.join(root, "generated_question", "skill_solver_training_pool.json"),
    }
    output = {}
    for name, path in paths.items():
        rows = load_list(path)
        p_hats = [float(row["p_hat"]) for row in rows if row.get("p_hat") is not None]
        output[name] = {
            "accepted": len(rows),
            "mean_solver_success": statistics.fmean(p_hats) if p_hats else None,
            "frontier_accepted": sum(0.25 <= value <= 0.75 for value in p_hats),
        }
    return output


def summarize_evaluation(root: str) -> dict[str, Any]:
    output: dict[str, Any] = {}
    pattern = os.path.join(root, "evaluation", "*", "accuracy_*.json")
    for path in glob.glob(pattern):
        try:
            item = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        model = str(item.get("model", Path(path).parent.name))
        dataset = str(item.get("dataset", Path(path).stem.removeprefix("accuracy_")))
        output.setdefault(model, {})[dataset] = item
    return output


def main() -> None:
    root = os.environ["STORAGE_PATH"]
    config = json.loads(Path("repro/config.json").read_text(encoding="utf-8"))
    summary = {
        "arm": config["arm"],
        "protocol": config,
        "generation": summarize_generation(root),
        "probes": summarize_probes(root),
        "accepted_pools": summarize_pools(root),
        "held_out_evaluation": summarize_evaluation(root),
    }
    print("REPRO_RESULT_JSON=" + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
