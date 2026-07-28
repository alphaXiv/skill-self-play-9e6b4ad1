from typing import Dict, List

from logical_reasoning.grading import score_zebra_response


def compute_score(
    predicts: List[str],
    ground_truths: List[object],
) -> List[Dict[str, float]]:
    scores = []
    for predict, ground_truth in zip(predicts, ground_truths):
        try:
            scores.append(score_zebra_response(predict, ground_truth))
        except Exception:
            scores.append(
                {
                    "overall": 0.0,
                    "cell": 0.0,
                    "full_puzzle": 0.0,
                    "structure": 0.0,
                    "format": 0.0,
                    "grader_error": 1.0,
                }
            )
    return scores
