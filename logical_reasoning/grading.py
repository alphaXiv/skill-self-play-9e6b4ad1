import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional

from .contracts import validate_solution_contract
from .parsing import normalize_zebra_sample, parse_zebra_response


@dataclass
class ZebraPredictionStats:
    score: float
    score_mean: float
    score_std: float
    cell_accuracy: float
    full_puzzle_rate: float
    parsed_rate: float
    total_samples: int
    sample_scores: List[float]
    sample_cell_accuracies: List[float]
    sample_full_puzzle_scores: List[float]
    parsed_predictions: List[object]
    majority_solution: object
    majority_count: int
    unique_majority: bool


def _normalized_text(value: object) -> str:
    return " ".join(str(value or "").split()).casefold()


def _reference_lookup(solution: Dict[str, Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    return {
        _normalized_text(house): {
            _normalized_text(column): _normalized_text(value)
            for column, value in cells.items()
        }
        for house, cells in solution.items()
    }


def _candidate_lookup(solution: Dict[str, Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    return _reference_lookup(solution)


def score_zebra_response(response: str, ground_truth: object) -> Dict[str, float]:
    sample = normalize_zebra_sample(ground_truth)
    if sample is None:
        return {
            "overall": 0.0,
            "cell": 0.0,
            "full_puzzle": 0.0,
            "structure": 0.0,
            "format": 0.0,
            "grader_error": 1.0,
        }

    prediction = parse_zebra_response(response)
    if prediction is None:
        return {
            "overall": 0.0,
            "cell": 0.0,
            "full_puzzle": 0.0,
            "structure": 0.0,
            "format": 0.0,
            "grader_error": 0.0,
        }

    reference = _reference_lookup(sample["solution"])
    candidate = _candidate_lookup(prediction["solution"])
    total_cells = sum(len(cells) for cells in reference.values())
    correct_cells = 0
    for house, cells in reference.items():
        candidate_cells = candidate.get(house, {})
        for column, expected in cells.items():
            if candidate_cells.get(column) == expected:
                correct_cells += 1

    cell_accuracy = correct_cells / total_cells if total_cells else 0.0
    contract = validate_solution_contract(prediction["solution"])
    same_schema = (
        set(candidate) == set(reference)
        and all(set(candidate.get(house, {})) == set(columns) for house, columns in reference.items())
    )
    structure_score = 1.0 if contract["contract_valid"] and same_schema else 0.0
    full_puzzle = 1.0 if structure_score and correct_cells == total_cells else 0.0
    overall = 0.1 * structure_score + 0.9 * full_puzzle
    return {
        "overall": overall,
        "cell": cell_accuracy,
        "full_puzzle": full_puzzle,
        "structure": structure_score,
        "format": 1.0,
        "grader_error": 0.0,
    }


def parse_ground_truth(value: object) -> Dict[str, object]:
    sample = normalize_zebra_sample(value)
    if sample is None:
        raise ValueError(f"Invalid ZebraLogic ground truth: {value!r}")
    return sample


def _solution_key(prediction: Optional[Dict[str, object]]) -> str:
    if prediction is None:
        return ""
    return json.dumps(prediction["solution"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def summarize_zebra_predictions(raw_outputs: List[str], ground_truth: object) -> ZebraPredictionStats:
    sample = parse_ground_truth(ground_truth)
    score_parts = [score_zebra_response(output, sample) for output in raw_outputs]
    predictions = [parse_zebra_response(output) for output in raw_outputs]
    scores = [parts["overall"] for parts in score_parts]
    cell_scores = [parts["cell"] for parts in score_parts]
    full_scores = [parts["full_puzzle"] for parts in score_parts]
    total = len(raw_outputs)
    mean = sum(scores) / total if total else 0.0
    variance = sum((score - mean) ** 2 for score in scores) / total if total else 0.0

    counts = Counter(key for key in (_solution_key(item) for item in predictions) if key)
    if counts:
        majority_key, majority_count = counts.most_common(1)[0]
        majority_solution: object = json.loads(majority_key)
        unique_majority = sum(1 for count in counts.values() if count == majority_count) == 1
    else:
        majority_solution = ""
        majority_count = 0
        unique_majority = False

    return ZebraPredictionStats(
        score=mean,
        score_mean=mean,
        score_std=math.sqrt(variance),
        cell_accuracy=sum(cell_scores) / total if total else 0.0,
        full_puzzle_rate=sum(full_scores) / total if total else 0.0,
        parsed_rate=sum(1 for item in predictions if item is not None) / total if total else 0.0,
        total_samples=total,
        sample_scores=scores,
        sample_cell_accuracies=cell_scores,
        sample_full_puzzle_scores=full_scores,
        parsed_predictions=predictions,
        majority_solution=majority_solution,
        majority_count=majority_count,
        unique_majority=unique_majority,
    )
