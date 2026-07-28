"""Logical-reasoning task support.

The first supported task family is ZebraLogic's grid constraint puzzles.
"""

from .grading import score_zebra_response
from .parsing import normalize_zebra_sample, parse_zebra_response, sample_to_record

__all__ = [
    "normalize_zebra_sample",
    "parse_zebra_response",
    "sample_to_record",
    "score_zebra_response",
]
